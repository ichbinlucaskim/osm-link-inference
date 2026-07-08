"""PHASE 2c — negative sampling (ADR-0011), torch-free.

Samples non-edge (negative) examples to pair against the supervision (positive)
edges for link prediction. This is combinatorial sampling over node pairs, not
learning, so it is implemented with seeded NumPy/Python — no torch (the
`torch >= 2.6` upgrade stays parked for pre-PHASE-4, ADR-0007). PyG's
`negative_sampling` / `structured_negative_sampling` are the semantic basis cited
in ADR-0011; we do not call them.

Rules (ADR-0011 composed with ADR-0009/0010):

- Positives are the supervision edges; negatives are drawn per split region.
- Spatial confinement (the leakage rule): a negative's endpoints are both drawn
  from the SAME role region (endpoints of that role's edges, which are all
  non-buffer, same-role nodes). A pair never spans train<->test or crosses the
  buffer — that would reintroduce the leakage [2a] prevents.
- Easy negatives: random non-adjacent node pairs within the region.
- Hard negatives: "spatially proximate but unconnected" pairs — endpoints within
  `hard_negative_radius_m` (projected metres) with no real edge between them. We
  take the nearest unconnected neighbours, forcing the model past
  "far apart => no edge".
- Every negative is a true non-edge (not a real edge), not a self-loop, and
  de-duplicated. All sampling uses the shared config `seed` (reproducible).

`block_id` records the block of endpoint `u` (nearest-centroid), for auditability.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from osm_link_inference.contracts import validate
from osm_link_inference.split.spatial_split import Arr, project_coords

SplitPayload = dict[str, Any]
_ROLES = ("train", "val", "test")
_MAX_EASY_BATCHES = 100


def _sample_easy(
    nodes_arr: Arr,
    n: int,
    rng: np.random.RandomState,
    real_edges: set[tuple[int, int]],
    seen: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Random non-adjacent node-index pairs within a region."""
    out: list[tuple[int, int]] = []
    if n <= 0 or len(nodes_arr) < 2:
        return out
    for _ in range(_MAX_EASY_BATCHES):
        if len(out) >= n:
            break
        k = (n - len(out)) * 3
        ua = nodes_arr[rng.randint(0, len(nodes_arr), k)]
        va = nodes_arr[rng.randint(0, len(nodes_arr), k)]
        for a, b in zip(ua, va, strict=True):
            if len(out) >= n:
                break
            iu, iv = int(a), int(b)
            if iu == iv:
                continue
            pair = (iu, iv) if iu < iv else (iv, iu)
            if pair in real_edges or pair in seen:
                continue
            seen.add(pair)
            out.append((iu, iv))
    return out


def _sample_hard(
    nodes_arr: Arr,
    coords: Arr,
    radius: float,
    n: int,
    rng: np.random.RandomState,
    real_edges: set[tuple[int, int]],
    seen: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Nearest unconnected node pairs within `radius` (spatially-hard negatives)."""
    out: list[tuple[int, int]] = []
    if n <= 0 or len(nodes_arr) < 2:
        return out

    grid: dict[tuple[int, int], list[int]] = {}
    for idx in nodes_arr:
        i = int(idx)
        cx, cy = int(coords[i][0] // radius), int(coords[i][1] // radius)
        grid.setdefault((cx, cy), []).append(i)

    per_cap = max(2, 1 + n // len(nodes_arr))
    r2 = radius * radius
    for anchor in rng.permutation(nodes_arr):
        if len(out) >= n:
            break
        iu = int(anchor)
        cx, cy = int(coords[iu][0] // radius), int(coords[iu][1] // radius)
        cands: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cands.extend(grid.get((cx + dx, cy + dy), ()))
        scored = [
            (float(((coords[iu] - coords[iv]) ** 2).sum()), iv)
            for iv in cands
            if iv != iu and float(((coords[iu] - coords[iv]) ** 2).sum()) <= r2
        ]
        scored.sort()
        taken = 0
        for _, iv in scored:
            if len(out) >= n or taken >= per_cap:
                break
            pair = (iu, iv) if iu < iv else (iv, iu)
            if pair in real_edges or pair in seen:
                continue
            seen.add(pair)
            out.append((iu, iv))
            taken += 1
    return out


def sample_negatives(
    split_payload: SplitPayload,
    graph_payload: dict[str, Any],
    config: dict[str, Any],
    *,
    do_validate: bool = True,
) -> SplitPayload:
    """Populate negatives[] on a [2a]+[2b] split payload (ADR-0011).

    do_validate runs the (heavy) split.schema validation on the emitted payload;
    pass False to skip it on hot test paths that assert properties directly.
    """
    ba = split_payload["block_assignment"]
    nodes = graph_payload["nodes"]
    node_ids = [n["id"] for n in nodes]
    index_of = {nid: i for i, nid in enumerate(node_ids)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)

    centroids = np.array(
        [[b["centroid_x_m"], b["centroid_y_m"]] for b in ba["blocks"]], dtype=float
    )
    block_ids = np.array([b["block_id"] for b in ba["blocks"]], dtype=int)

    def block_of(i: int) -> int:
        return int(block_ids[int(((centroids - coords[i]) ** 2).sum(axis=1).argmin())])

    emap = {e["id"]: e for e in graph_payload["edges"]}
    real_edges: set[tuple[int, int]] = set()
    for e in graph_payload["edges"]:
        iu, iv = index_of[e["u"]], index_of[e["v"]]
        real_edges.add((iu, iv) if iu < iv else (iv, iu))

    splits = split_payload["splits"]
    train_set = set(splits["train"])
    n_train_sup = sum(1 for eid in split_payload["supervision_edges"] if eid in train_set)
    n_positives = {"val": len(splits["val"]), "test": len(splits["test"]), "train": n_train_sup}

    region_idx: dict[str, Arr] = {}
    for role in _ROLES:
        s: set[int] = set()
        for eid in splits[role]:
            e = emap[eid]
            s.add(index_of[e["u"]])
            s.add(index_of[e["v"]])
        region_idx[role] = np.array(sorted(s), dtype=int)

    ratio = float(config["neg_ratio"])
    hard_share = float(config["hard_negative_share"])
    radius = float(config["hard_negative_radius_m"])
    rng = np.random.RandomState(int(config["seed"]))

    negatives: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for role in _ROLES:
        n_pos = n_positives[role]
        nodes_arr = region_idx[role]
        if n_pos == 0 or len(nodes_arr) < 2:
            continue
        n_neg = int(round(ratio * n_pos))
        n_hard = int(round(hard_share * n_neg))
        n_easy = n_neg - n_hard
        for iu, iv in _sample_easy(nodes_arr, n_easy, rng, real_edges, seen):
            negatives.append(
                {"u": node_ids[iu], "v": node_ids[iv], "hard": False, "block_id": block_of(iu)}
            )
        for iu, iv in _sample_hard(nodes_arr, coords, radius, n_hard, rng, real_edges, seen):
            negatives.append(
                {"u": node_ids[iu], "v": node_ids[iv], "hard": True, "block_id": block_of(iu)}
            )

    out: SplitPayload = dict(split_payload)
    out["negatives"] = negatives
    out["neg_ratio"] = ratio
    out["hard_negative_share"] = hard_share
    if do_validate:
        validate(out, "split")
    return out
