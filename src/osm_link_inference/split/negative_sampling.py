"""PHASE 2c — negative sampling (ADR-0011, amended by ADR-0021), torch-free.

Samples non-edge (negative) examples to pair against the supervision (positive)
edges for link prediction. This is combinatorial sampling over node pairs, not
learning, so it is implemented with seeded NumPy/Python — no torch (the
`torch >= 2.6` upgrade stays parked for pre-PHASE-4, ADR-0007). PyG's
`negative_sampling` / `structured_negative_sampling` are the semantic basis cited
in ADR-0011; we do not call them.

Two modes (`neg_mode` in conf/split.yaml):

- ``distance_matched`` (ADR-0021, PRIMARY) — negatives match the positive endpoint
  Euclidean-distance histogram (bin width ``distance_match_bin_m``), so distance
  stops being free signal. The PHASE-4 diagnosis showed model ``val_AUC`` equals
  ``endpoint_distance_m``-alone AUC under random negatives; matching neutralizes it.
- ``random`` (ADR-0011) — the confined easy+hard sampler, kept for comparison.

Guarantees preserved in BOTH modes (ADR-0009/0011/0020):

- Spatial confinement (the leakage rule): a negative's endpoints are both drawn
  from the SAME role region (endpoints of that role's edges, which are all
  non-buffer, same-role nodes). A pair never spans train<->test or crosses the
  buffer — that would reintroduce the leakage [2a] prevents.
- Every negative is a true non-edge (not a real edge, so also never a message edge —
  the ADR-0020 node-pair firewall), not a self-loop, and de-duplicated. All sampling
  uses the shared config `seed` (reproducible).

random-mode specifics:
- Easy negatives: random non-adjacent node pairs within the region.
- Hard negatives: "spatially proximate but unconnected" pairs — endpoints within
  `hard_negative_radius_m` (projected metres) with no real edge between them.

`block_id` records the block of endpoint `u` (nearest-centroid), for auditability.
In distance_matched mode the `hard` flag records spatial proximity (endpoint
distance <= `hard_negative_radius_m`) for audit only (ADR-0021).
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


def _build_grid(nodes_arr: Arr, coords: Arr, cell: float) -> dict[tuple[int, int], list[int]]:
    """Spatial hash of region node indices into `cell`-metre grid buckets."""
    grid: dict[tuple[int, int], list[int]] = {}
    for idx in nodes_arr:
        i = int(idx)
        grid.setdefault((int(coords[i][0] // cell), int(coords[i][1] // cell)), []).append(i)
    return grid


def _fill_band(
    grid: dict[tuple[int, int], list[int]],
    coords: Arr,
    cell: float,
    lo: float,
    hi: float,
    ring: int,
    target: int,
    per_cap: int,
    order: Arr,
    rng: np.random.RandomState,
    real_edges: set[tuple[int, int]],
    seen: set[tuple[int, int]],
    r2_hard: float,
    out: list[tuple[int, int, bool]],
) -> int:
    """Sample up to `target` non-edge pairs with endpoint distance in [lo, hi).

    Grid cell = bin width, so all partners closer than `hi` (= (ring)*cell) live
    within Chebyshev `ring` cells of an anchor (|Δx| < hi ⇒ cell index differs by
    ≤ ring) — the 3x3-neighbourhood trick generalized to the band. Multiple passes
    (rising nothing-new guard) spread draws across anchors; stops on target or when a
    full pass adds nothing (the band is exhausted — recorded as a shortfall upstream).
    """
    lo2, hi2 = lo * lo, hi * hi
    offs = [(dx, dy) for dx in range(-ring, ring + 1) for dy in range(-ring, ring + 1)]
    got = 0
    for _ in range(3):  # bounded passes; short bands are edge-dense and under-fill
        progress = 0
        for a in order:
            if got >= target:
                break
            iu = int(a)
            cx, cy = int(coords[iu][0] // cell), int(coords[iu][1] // cell)
            cands: list[int] = []
            for dx, dy in offs:
                cands.extend(grid.get((cx + dx, cy + dy), ()))
            if not cands:
                continue
            taken = 0
            for iv in rng.permutation(np.asarray(cands, dtype=int)):
                if got >= target or taken >= per_cap:
                    break
                jv = int(iv)
                if jv == iu:
                    continue
                d2 = float(((coords[iu] - coords[jv]) ** 2).sum())
                if d2 < lo2 or d2 >= hi2:
                    continue
                pair = (iu, jv) if iu < jv else (jv, iu)
                if pair in real_edges or pair in seen:
                    continue
                seen.add(pair)
                out.append((iu, jv, d2 <= r2_hard))
                got += 1
                taken += 1
                progress += 1
        if got >= target or progress == 0:
            break
    return got


def _sample_distance_matched(
    nodes_arr: Arr,
    coords: Arr,
    pos_distances: Arr,
    ratio: float,
    bin_width: float,
    radius: float,
    rng: np.random.RandomState,
    real_edges: set[tuple[int, int]],
    seen: set[tuple[int, int]],
) -> tuple[list[tuple[int, int, bool]], dict[int, tuple[int, int]]]:
    """Draw negatives matching the positive endpoint-distance histogram (ADR-0021).

    Returns (negatives as (iu, iv, hard), per-bin shortfalls {bin: (got, target)}).
    """
    out: list[tuple[int, int, bool]] = []
    shortfalls: dict[int, tuple[int, int]] = {}
    if len(pos_distances) == 0 or len(nodes_arr) < 2 or bin_width <= 0:
        return out, shortfalls

    grid = _build_grid(nodes_arr, coords, bin_width)
    n_bins = int(float(pos_distances.max()) // bin_width) + 1
    counts, _ = np.histogram(pos_distances, bins=np.arange(n_bins + 1) * bin_width)
    r2_hard = radius * radius
    order = rng.permutation(nodes_arr)
    for b in range(n_bins):
        target = int(round(ratio * int(counts[b])))
        if target <= 0:
            continue
        per_cap = max(2, 1 + 3 * target // max(len(nodes_arr), 1))
        got = _fill_band(
            grid, coords, bin_width, b * bin_width, (b + 1) * bin_width, b + 1,
            target, per_cap, order, rng, real_edges, seen, r2_hard, out,
        )
        if got < target:
            shortfalls[b] = (got, target)
    return out, shortfalls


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
    train_set, val_set, test_set = set(splits["train"]), set(splits["val"]), set(splits["test"])

    # ADR-0023: positives per region are that region's SUPERVISION (held-out) edges.
    # val/test are no longer 100% supervision — part of each is now observed message
    # edges — so negatives are matched to the held-out targets, not all region edges.
    role_pos_edges: dict[str, list[Any]] = {"train": [], "val": [], "test": []}
    for eid in split_payload["supervision_edges"]:
        if eid in val_set:
            role_pos_edges["val"].append(eid)
        elif eid in test_set:
            role_pos_edges["test"].append(eid)
        elif eid in train_set:
            role_pos_edges["train"].append(eid)
    n_positives = {role: len(role_pos_edges[role]) for role in _ROLES}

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
    mode = str(config.get("neg_mode", "random"))
    rng = np.random.RandomState(int(config["seed"]))

    def _edge_dist(eid: Any) -> float:
        e = emap[eid]
        return float(np.hypot(*(coords[index_of[e["u"]]] - coords[index_of[e["v"]]])))

    def _emit(iu: int, iv: int, hard: bool) -> None:
        negatives.append(
            {"u": node_ids[iu], "v": node_ids[iv], "hard": hard, "block_id": block_of(iu)}
        )

    negatives: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for role in _ROLES:
        n_pos = n_positives[role]
        nodes_arr = region_idx[role]
        if n_pos == 0 or len(nodes_arr) < 2:
            continue
        if mode == "distance_matched":
            pos_d = np.array([_edge_dist(eid) for eid in role_pos_edges[role]], dtype=float)
            bin_width = float(config["distance_match_bin_m"])
            sampled, _shortfalls = _sample_distance_matched(
                nodes_arr, coords, pos_d, ratio, bin_width, radius, rng, real_edges, seen
            )
            for iu, iv, hard in sampled:
                _emit(iu, iv, hard)
        else:  # random (ADR-0011): confined easy + spatially-hard
            n_neg = int(round(ratio * n_pos))
            n_hard = int(round(hard_share * n_neg))
            for iu, iv in _sample_easy(nodes_arr, n_neg - n_hard, rng, real_edges, seen):
                _emit(iu, iv, False)
            for iu, iv in _sample_hard(nodes_arr, coords, radius, n_hard, rng, real_edges, seen):
                _emit(iu, iv, True)

    out: SplitPayload = dict(split_payload)
    out["negatives"] = negatives
    out["neg_ratio"] = ratio
    out["hard_negative_share"] = hard_share
    if do_validate:
        validate(out, "split")
    return out
