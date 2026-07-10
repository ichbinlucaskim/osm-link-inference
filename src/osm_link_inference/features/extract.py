"""PHASE 3 — feature extraction (ADR-0015 strategy, ADR-0016 leakage discipline).

Torch-free: features are pure computation (numpy + networkx). The dense numeric
matrices are a derived cache; per ADR-0007 (torch>=2.6 parked for pre-PHASE-4) this
PHASE emits a TORCH-FREE `.npz` now, and the PyG-ready `.pt` conversion happens at
PHASE 4 after the torch upgrade. JSON (the features.schema payload) is the source of
truth; the `.npz` is derived and gitignored.

Leakage firewalls (ADR-0016 — the PHASE-3 correctness properties):

- **Structural features are computed on the MESSAGE GRAPH ONLY.** degree, betweenness
  (approximate, k-pivot — ADR-0015) and the pairwise features (on-graph distance,
  stretch, truncated Katz — ADR-0022) are all derived from the message-edge subgraph,
  never from supervision/test edges. A structural feature computed over target edges
  would encode the answer; `add_candidate` asserts each candidate edge is absent from mg.
- **Transforms are fit on TRAIN rows only** and applied to val/test; the fitted
  mean/std are persisted in the `.npz`.
- **Provenance filter (ADR-0006):** an OSM attribute is used as a feature only where
  `observed:true`; an unobserved (to-be-inferred) value is masked to 0 and its
  `observed` flag records the absence — the future target never leaks in as a feature.
- **No raw coordinates (ADR-0004):** absolute lon/lat are excluded; only the relative
  metric endpoint distance is used.

Three matrices (ADR-0015 axes / the encoder-decoder split of link prediction):

- ``node_features``  [n_nodes x 2]           : degree, betweenness (message graph).
- ``edge_features``  [n_message_edges x 19]   : highway one-hot(12) + length_m +
  (lanes|maxspeed|oneway) value+observed flag — the encoder's message-edge attributes.
- ``pair_features``  [n_candidates x 4]       : endpoint_distance_m, on_graph_distance_m,
  stretch (= on_graph/straight-line), katz_trunc — for supervision positives + sampled
  negatives (decoder inputs). Local stretch is the missing-road signal (ADR-0022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from osm_link_inference.contracts import validate
from osm_link_inference.split.spatial_split import Arr, project_coords

FeaturesPayload = dict[str, Any]

FEATURES_SCHEMA_VERSION = "1.0.0"
EXCLUDED = ["raw_lon", "raw_lat"]  # ADR-0004: absolute coordinates never a feature
_ROLES = ("train", "val", "test")

NODE_FEATURE_NAMES = ["degree", "betweenness"]
# ADR-0022: local stretch (on-graph/straight-line) + truncated Katz replace the dead
# CN/AA as the primary pair signal; raw Euclidean distance is kept but demoted.
PAIR_FEATURE_NAMES = ["endpoint_distance_m", "on_graph_distance_m", "stretch", "katz_trunc"]


@dataclass
class FeaturesResult:
    """Extracted features: the schema payload plus the derived numeric matrices."""

    payload: FeaturesPayload
    node_features: Arr
    edge_features: Arr
    pair_features: Arr
    pair_index: Arr  # [n_candidates, 2] node indices (iu, iv)
    pair_label: Arr  # [n_candidates] 1=positive (real supervision edge), 0=negative
    node_ids: list[Any]
    message_edge_ids: list[Any]
    edge_feature_names: list[str]
    # Pre-standardization matrices (for auditing the leakage firewalls, ADR-0016).
    node_features_raw: Arr
    edge_features_raw: Arr
    pair_features_raw: Arr
    pair_train_mask: Arr  # [n_candidates] True where the candidate is a train row
    # Persisted fitted transforms (fit on train rows only, ADR-0016).
    scaler: dict[str, Arr] = field(default_factory=dict)


def _standardize(mat: Arr, cols: list[int], train_mask: Arr) -> tuple[Arr, Arr, Arr]:
    """Zero-mean/unit-var standardize `cols`, fitting mean/std on train rows ONLY.

    Returns (transformed_matrix, means, stds) for the fitted columns (ADR-0016).
    """
    out = mat.astype(np.float64, copy=True)
    means = np.zeros(len(cols), dtype=np.float64)
    stds = np.ones(len(cols), dtype=np.float64)
    for i, c in enumerate(cols):
        train_col = mat[train_mask, c]
        m = float(train_col.mean()) if train_col.size else 0.0
        sd = float(train_col.std()) if train_col.size else 1.0
        sd = sd if sd > 0 else 1.0
        out[:, c] = (mat[:, c] - m) / sd
        means[i] = m
        stds[i] = sd
    return out, means, stds


def _on_graph_distances(
    mg: nx.Graph, src_to_rows: dict[Any, list[tuple[int, Any]]], cutoff: float
) -> dict[int, float]:
    """Bounded on-graph shortest-path distance per candidate row (ADR-0022).

    ONE bounded Dijkstra per unique source (reused across all that source's candidates),
    capped at `cutoff` weighted metres so each search only touches a local ball — never
    an O(N^2) all-pairs search. A target not reached within the cutoff (beyond the radius,
    or the held-out edge was a bridge whose removal disconnects the pair) is capped at
    `cutoff` — itself a strong "missing bridge" signal.
    """
    out: dict[int, float] = {}
    for src, items in src_to_rows.items():
        dist = nx.single_source_dijkstra_path_length(mg, src, cutoff=cutoff, weight="length_m")
        for row, tgt in items:
            out[row] = float(dist.get(tgt, cutoff))
    return out


def _cn_l3(adj: Any, u: Any, v: Any) -> tuple[int, int]:
    """Common neighbours (length-2 walks) and (A^3)_uv (length-3 walks) on mg (ADR-0022).

    For a non-adjacent pair, L3 = sum_{a in N(u)} |N(a) ∩ N(v)| is exactly the number of
    length-3 paths u-a-b-v — the first Katz term that survives CN=0 on a planar graph.
    """
    if u not in adj or v not in adj:
        return 0, 0
    nv = adj[v].keys()
    cn = len(adj[u].keys() & nv)
    l3 = sum(len(adj[a].keys() & nv) for a in adj[u])
    return cn, l3


def _katz_trunc(cn: int, l3: int, beta: float, max_len: int) -> float:
    """Truncated Katz: beta^2*CN + beta^3*L3 — the CN=0-surviving path heuristic (ADR-0022)."""
    val = 0.0
    if max_len >= 2:
        val += beta**2 * cn
    if max_len >= 3:
        val += beta**3 * l3
    return val


def _role_of_node(emap: dict[Any, dict[str, Any]], splits: dict[str, list[Any]]) -> dict[Any, str]:
    """Map each split node to its role via the edges it is an endpoint of."""
    role_of: dict[Any, str] = {}
    for role in _ROLES:
        for eid in splits[role]:
            e = emap[eid]
            role_of[e["u"]] = role
            role_of[e["v"]] = role
    return role_of


def extract_features(
    graph_payload: dict[str, Any],
    split_payload: dict[str, Any],
    config: dict[str, Any],
    *,
    do_validate: bool = True,
) -> FeaturesResult:
    """Extract PHASE 3 features from a graph + its [2a/2b/2c] split (ADR-0015/0016)."""
    nodes = graph_payload["nodes"]
    node_ids = [n["id"] for n in nodes]
    index_of = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(nodes)

    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    ba = split_payload["block_assignment"]
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)

    emap = {e["id"]: e for e in graph_payload["edges"]}
    splits = split_payload["splits"]
    message_edge_ids = list(split_payload["message_edges"])

    # ---- Structural features on the MESSAGE GRAPH ONLY (ADR-0016 firewall) ----
    mg = nx.Graph()
    mg.add_nodes_from(node_ids)
    # Weighted (length_m) message edges: the on-graph shortest path for stretch (ADR-0022)
    # is a weighted Dijkstra; the adjacency also drives CN / length-3 Katz (unweighted).
    mg.add_edges_from(
        (emap[eid]["u"], emap[eid]["v"], {"length_m": float(emap[eid]["length_m"])})
        for eid in message_edge_ids
    )

    deg = dict(mg.degree())
    k = min(int(config["betweenness_k"]), n_nodes)
    btw = nx.betweenness_centrality(mg, k=k, seed=int(config["seed"]), normalized=True)
    node_raw = np.zeros((n_nodes, 2), dtype=np.float64)
    for nid, i in index_of.items():
        node_raw[i, 0] = deg.get(nid, 0)
        node_raw[i, 1] = btw.get(nid, 0.0)

    # ---- Attribute features for the message edges (ADR-0015 axis 2) ----
    hw_classes: list[str] = list(config["highway_classes"])
    hw_index = {c: i for i, c in enumerate(hw_classes)}
    n_hw = len(hw_classes)
    edge_feature_names = (
        [f"highway_{c}" for c in hw_classes]
        + ["length_m", "lanes", "lanes_observed", "maxspeed", "maxspeed_observed",
           "oneway", "oneway_observed"]
    )
    edge_raw = np.zeros((len(message_edge_ids), len(edge_feature_names)), dtype=np.float64)
    for r, eid in enumerate(message_edge_ids):
        e = emap[eid]
        edge_raw[r, hw_index[e["highway"]]] = 1.0
        col = n_hw
        edge_raw[r, col] = float(e["length_m"])
        col += 1
        for attr in ("lanes", "maxspeed", "oneway"):
            a = e[attr]
            observed = bool(a["observed"])
            # Provenance filter (ADR-0006): use the value only when observed; else 0.
            val = float(a["value"]) if (observed and a["value"] is not None) else 0.0
            edge_raw[r, col] = val
            edge_raw[r, col + 1] = 1.0 if observed else 0.0
            col += 2

    # ---- Candidate-pair structural features (message graph only, ADR-0022) ----
    adj = mg.adj
    beta = float(config.get("katz_beta", 0.1))
    katz_max_len = int(config.get("katz_max_len", 3))
    cutoff = float(config.get("stretch_cutoff_m", 750.0))
    min_euc = float(config.get("min_euclidean_m", 1.0))

    role_of = _role_of_node(emap, splits)
    val_set, test_set = set(splits["val"]), set(splits["test"])

    pairs: list[tuple[int, int]] = []
    labels: list[int] = []
    roles: list[str] = []
    euclid: list[float] = []
    katz: list[float] = []
    src_to_rows: dict[Any, list[tuple[int, Any]]] = {}

    def add_candidate(u: Any, v: Any, label: int, role: str) -> None:
        if mg.has_edge(u, v):  # firewall (ADR-0016/0020): candidate edge must be absent
            raise ValueError(f"leakage: candidate ({u},{v}) is a message edge — stretch invalid")
        cn, l3 = _cn_l3(adj, u, v)
        row = len(pairs)
        pairs.append((index_of[u], index_of[v]))
        labels.append(label)
        roles.append(role)
        euclid.append(float(np.hypot(*(coords[index_of[u]] - coords[index_of[v]]))))
        katz.append(_katz_trunc(cn, l3, beta, katz_max_len))
        src_to_rows.setdefault(u, []).append((row, v))

    for eid in split_payload["supervision_edges"]:
        e = emap[eid]
        role = "val" if eid in val_set else "test" if eid in test_set else "train"
        add_candidate(e["u"], e["v"], 1, role)
    for neg in split_payload["negatives"]:
        add_candidate(neg["u"], neg["v"], 0, role_of.get(neg["u"], "train"))

    # One bounded Dijkstra per unique source (reused across its candidates), ADR-0022.
    on_graph = _on_graph_distances(mg, src_to_rows, cutoff)
    pair_raw_rows = [
        (euclid[r], on_graph[r], on_graph[r] / max(euclid[r], min_euc), katz[r])
        for r in range(len(pairs))
    ]

    pair_raw = np.array(pair_raw_rows, dtype=np.float64).reshape(-1, len(PAIR_FEATURE_NAMES))
    pair_index = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    pair_label = np.array(labels, dtype=np.int64)
    role_arr = np.array(roles)

    # ---- Fit-on-train transforms (ADR-0016), applied to all rows ----
    train_edge_ids = set(splits["train"])
    node_train_mask = np.zeros(n_nodes, dtype=bool)
    for eid in splits["train"]:
        e = emap[eid]
        node_train_mask[index_of[e["u"]]] = True
        node_train_mask[index_of[e["v"]]] = True
    # Every message edge is a train-region edge (ADR-0010), so the edge matrix is
    # inherently train-only; the mask is all-True and documents that invariant.
    edge_train_mask = np.array([eid in train_edge_ids for eid in message_edge_ids], dtype=bool)
    pair_train_mask = role_arr == "train"

    node_feat, node_mean, node_std = _standardize(node_raw, [0, 1], node_train_mask)
    # Standardize continuous edge cols only: length_m, lanes value, maxspeed value.
    cont_edge = [n_hw, n_hw + 1, n_hw + 3]
    edge_feat, edge_mean, edge_std = _standardize(edge_raw, cont_edge, edge_train_mask)
    pair_cols = list(range(len(PAIR_FEATURE_NAMES)))
    pair_feat, pair_mean, pair_std = _standardize(pair_raw, pair_cols, pair_train_mask)

    scaler = {
        "node_cols": np.array([0, 1]), "node_mean": node_mean, "node_std": node_std,
        "edge_cols": np.array(cont_edge), "edge_mean": edge_mean, "edge_std": edge_std,
        "pair_cols": np.array(pair_cols), "pair_mean": pair_mean, "pair_std": pair_std,
    }

    region = str(graph_payload.get("region", ""))
    snapshot = str(graph_payload.get("snapshot_date", ""))
    stem = f"artifacts/features_{region}_{snapshot}"
    payload: FeaturesPayload = {
        "schema_version": FEATURES_SCHEMA_VERSION,
        "region": region,
        "snapshot_date": snapshot,
        "fit_on": "train_only",
        "structural_source": "message_graph",
        "derives_from_split": {
            "strategy": str(split_payload["strategy"]),
            "snapshot_date": snapshot,
        },
        "structural_features": (
            [{"name": n, "scope": "node"} for n in NODE_FEATURE_NAMES]
            + [{"name": n, "scope": "pair"} for n in PAIR_FEATURE_NAMES]
        ),
        "attribute_features": [
            {"name": "highway_onehot", "observed_only": False},
            {"name": "length_m", "observed_only": False},
            {"name": "lanes", "observed_only": True},
            {"name": "lanes_observed", "observed_only": False},
            {"name": "maxspeed", "observed_only": True},
            {"name": "maxspeed_observed", "observed_only": False},
            {"name": "oneway", "observed_only": True},
            {"name": "oneway_observed", "observed_only": False},
        ],
        "excluded": list(EXCLUDED),
        "node_feature_matrix": _shape(n_nodes, node_feat.shape[1], f"{stem}.node.npz"),
        "edge_feature_matrix": _shape(
            len(message_edge_ids), edge_feat.shape[1], f"{stem}.edge.npz"
        ),
        "pair_feature_matrix": _shape(
            pair_feat.shape[0], pair_feat.shape[1], f"{stem}.pair.npz"
        ),
    }
    if do_validate:
        validate(payload, "features")

    return FeaturesResult(
        payload=payload,
        node_features=node_feat.astype(np.float32),
        edge_features=edge_feat.astype(np.float32),
        pair_features=pair_feat.astype(np.float32),
        pair_index=pair_index,
        pair_label=pair_label,
        node_ids=node_ids,
        message_edge_ids=message_edge_ids,
        edge_feature_names=edge_feature_names,
        node_features_raw=node_raw,
        edge_features_raw=edge_raw,
        pair_features_raw=pair_raw,
        pair_train_mask=pair_train_mask,
        scaler=scaler,
    )


def _shape(n_rows: int, n_cols: int, cache_ref: str) -> dict[str, Any]:
    """A matrix_shape sub-payload (shape only; the dense data lives in the cache)."""
    return {
        "n_rows": int(n_rows), "n_cols": int(n_cols), "dtype": "float32", "cache_ref": cache_ref,
    }
