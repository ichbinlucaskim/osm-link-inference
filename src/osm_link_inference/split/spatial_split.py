"""PHASE 2a — spatial holdout split (ADR-0009), torch-free.

Partitions a city graph's nodes into spatially disjoint blocks via k-means on
projected node coordinates (ADR-0009 coordinate-space blocking, blockCV
`cv_cluster`), assigns whole blocks to train/val/test roles, and applies a
buffered cross-validation policy (blockCV `cv_buffer`): edges crossing roles or
within the buffer distance of a differently-roled node are dropped so train and
test are spatially separated. Pure geometry + numpy — no torch, no ML.

Emits a split.schema-valid payload with strategy/block_assignment/buffer/splits
populated; message_edges/supervision_edges/negatives are left empty for [2b]/[2c].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from osm_link_inference.contracts import validate

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_CONFIG_PATH = REPO_ROOT / "conf" / "split.yaml"

SplitPayload = dict[str, Any]
Arr = npt.NDArray[Any]
SPLIT_SCHEMA_VERSION = "1.0.0"
_ROLES = ("train", "val", "test")
_ROLE_BIT = {"train": 1, "val": 2, "test": 4}


def load_split_config(path: Path = SPLIT_CONFIG_PATH) -> dict[str, Any]:
    """Load conf/split.yaml."""
    with path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Split config did not parse to a mapping: {path}")
    return cfg


def project_coords(lons: Arr, lat0: float, lons0: float, lats: Arr) -> Arr:
    """Equirectangular projection of lon/lat to local metres about (lat0, lon0)."""
    cos_lat0 = math.cos(math.radians(lat0))
    x = (lons - lons0) * cos_lat0 * 111_320.0
    y = (lats - lat0) * 110_540.0
    return np.column_stack([x, y])


def kmeans(
    coords: Arr, k: int, seed: int, max_iter: int = 100
) -> tuple[Arr, Arr]:
    """Deterministic Lloyd's k-means. Returns (labels, centroids)."""
    rng = np.random.RandomState(seed)
    n = len(coords)
    k = min(k, n)
    centroids = coords[rng.choice(n, size=k, replace=False)].astype(float)
    labels = np.full(n, -1, dtype=int)
    for _ in range(max_iter):
        dist = np.empty((n, k))
        for j in range(k):
            dist[:, j] = ((coords - centroids[j]) ** 2).sum(axis=1)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = coords[labels == j]
            if len(members):
                centroids[j] = members.mean(axis=0)
    return labels, centroids


def assign_blocks_to_roles(
    block_edge_counts: dict[int, int], fracs: dict[str, float]
) -> dict[int, str]:
    """Greedily assign whole blocks to roles to approximate target edge fractions."""
    total = sum(block_edge_counts.values()) or 1
    targets = {role: fracs[role] * total for role in _ROLES}
    running = dict.fromkeys(_ROLES, 0.0)
    roles: dict[int, str] = {}
    for block_id, count in sorted(block_edge_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        role = max(_ROLES, key=lambda r: targets[r] - running[r])
        roles[block_id] = role
        running[role] += count
    return roles


def _buffer_nodes(coords: Arr, node_role: Arr, buffer_m: float) -> Arr:
    """Boolean mask of nodes within buffer_m of a differently-roled node.

    Grid hash with cell size = buffer_m: two points within buffer_m differ by at
    most one cell per axis, so a different-role node within buffer_m always lands
    in the 3x3 neighbourhood. Conservative (may quarantine slightly beyond
    buffer_m) but guarantees the separation invariant.
    """
    if buffer_m <= 0:
        return np.zeros(len(coords), dtype=bool)
    cells = np.floor(coords / buffer_m).astype(np.int64)
    cell_mask: dict[tuple[int, int], int] = {}
    for (cx, cy), role in zip(map(tuple, cells), node_role, strict=True):
        cell_mask[(cx, cy)] = cell_mask.get((cx, cy), 0) | _ROLE_BIT[_ROLES[role]]

    quarantined = np.zeros(len(coords), dtype=bool)
    for i, ((cx, cy), role) in enumerate(zip(map(tuple, cells), node_role, strict=True)):
        own_bit = _ROLE_BIT[_ROLES[role]]
        neighbourhood = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbourhood |= cell_mask.get((cx + dx, cy + dy), 0)
        if neighbourhood & ~own_bit:
            quarantined[i] = True
    return quarantined


def spatial_holdout(graph_payload: dict[str, Any], config: dict[str, Any]) -> SplitPayload:
    """Build a split.schema-valid spatial-holdout split ([2a] portion)."""
    nodes = graph_payload["nodes"]
    edges = graph_payload["edges"]
    node_ids = [n["id"] for n in nodes]
    index_of = {nid: i for i, nid in enumerate(node_ids)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    lat0, lon0 = float(lats.mean()), float(lons.mean())
    coords = project_coords(lons, lat0, lon0, lats)

    n_blocks = int(config["n_blocks"])
    seed = int(config["seed"])
    labels, centroids = kmeans(coords, n_blocks, seed)
    k = int(labels.max()) + 1

    # Internal-edge count per block (both endpoints in the same block).
    # Edges with an endpoint missing from the node set (a PHASE 1b referential
    # gap) are unplaceable and skipped here and below.
    block_edge_counts = dict.fromkeys(range(k), 0)
    for e in edges:
        iu, iv = index_of.get(e["u"]), index_of.get(e["v"])
        if iu is None or iv is None:
            continue
        if labels[iu] == labels[iv]:
            block_edge_counts[int(labels[iu])] += 1

    fracs = {
        "train": float(config["train_frac"]),
        "val": float(config["val_frac"]),
        "test": float(config["test_frac"]),
    }
    block_role = assign_blocks_to_roles(block_edge_counts, fracs)
    node_role = np.array([_ROLES.index(block_role[int(b)]) for b in labels], dtype=int)

    buffer_m = float(config["buffer_distance_m"])
    buffered = _buffer_nodes(coords, node_role, buffer_m)

    splits: dict[str, list[Any]] = {"train": [], "val": [], "test": []}
    n_boundary_dropped = 0
    for e in edges:
        iu, iv = index_of.get(e["u"]), index_of.get(e["v"])
        if iu is None or iv is None:
            continue  # unmapped endpoint (PHASE 1b referential gap); not placeable
        if buffered[iu] or buffered[iv] or node_role[iu] != node_role[iv]:
            n_boundary_dropped += 1
            continue
        splits[_ROLES[node_role[iu]]].append(e["id"])

    block_node_counts = dict.fromkeys(range(k), 0)
    for b in labels:
        block_node_counts[int(b)] += 1
    blocks = [
        {
            "block_id": b,
            "role": block_role[b],
            "centroid_x_m": round(float(centroids[b][0]), 2),
            "centroid_y_m": round(float(centroids[b][1]), 2),
            "n_nodes": int(block_node_counts[b]),
            "n_internal_edges": int(block_edge_counts[b]),
        }
        for b in range(k)
    ]

    payload: SplitPayload = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "region": str(graph_payload.get("region", "")),
        "snapshot_date": str(graph_payload.get("snapshot_date", "")),
        "strategy": "spatial_holdout",
        "block_assignment": {
            "basis": str(config["block_basis"]),
            "n_blocks": k,
            "seed": seed,
            "projection": "equirectangular_m about (lat0, lon0)",
            "lat0": lat0,
            "lon0": lon0,
            "blocks": blocks,
        },
        "buffer": {
            "distance_m": buffer_m,
            "units": "m",
            "n_boundary_edges_dropped": n_boundary_dropped,
            "n_buffer_nodes": int(buffered.sum()),
        },
        "splits": splits,
        "message_edges": [],
        "supervision_edges": [],
        "negatives": [],
        "neg_ratio": float(config["neg_ratio"]),
        "hard_negative_share": float(config["hard_negative_share"]),
    }
    validate(payload, "split")
    return payload


def count_cross_role_within_buffer(
    coords_a: Arr, coords_b: Arr, buffer_m: float
) -> int:
    """Count points in A that have a point in B within buffer_m (exact, grid-hashed).

    Test helper proving the firewall: with the buffer applied, surviving train and
    test node sets must have zero such violations.
    """
    if buffer_m <= 0 or len(coords_a) == 0 or len(coords_b) == 0:
        return 0
    grid: dict[tuple[int, int], list[int]] = {}
    cells_b = np.floor(coords_b / buffer_m).astype(np.int64)
    for j, (cx, cy) in enumerate(map(tuple, cells_b)):
        grid.setdefault((cx, cy), []).append(j)

    cells_a = np.floor(coords_a / buffer_m).astype(np.int64)
    buf_sq = buffer_m * buffer_m
    violations = 0
    for i, (cx, cy) in enumerate(map(tuple, cells_a)):
        found = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((cx + dx, cy + dy), ()):
                    if ((coords_a[i] - coords_b[j]) ** 2).sum() < buf_sq:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        violations += found
    return violations
