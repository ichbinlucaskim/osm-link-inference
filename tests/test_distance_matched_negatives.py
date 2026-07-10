"""PHASE 2c distance-matched negatives (ADR-0021) — small synthetic, torch-free.

Builds a tiny synthetic city so the sampler runs in milliseconds (no real artifacts),
and asserts the core ADR-0021 property — the negative endpoint-distance distribution
matches the positives', so distance no longer separates the classes — plus that every
ADR-0011/0020 guarantee still holds. A `random`-mode contrast shows distance DOES
separate under the old sampler, so the property is real, not vacuous.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from osm_link_inference.eval.metrics import auc
from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import project_coords

LAT0, LON0 = 51.0, -114.0


def _synth_city(
    n: int = 300, seed: int = 0
) -> tuple[dict[str, Any], dict[str, Any], NDArray[np.float64]]:
    """A one-region synthetic city: half the short (<=200 m) node pairs are edges,

    leaving the other half as short non-edges the matched sampler can draw from.
    """
    rng = np.random.RandomState(seed)
    lats = LAT0 + rng.uniform(-0.01, 0.01, n)
    lons = LON0 + rng.uniform(-0.014, 0.014, n)
    coords = project_coords(lons, LAT0, LON0, lats)
    short: list[tuple[int, int]] = []
    for i in range(n):
        d2 = ((coords[i] - coords) ** 2).sum(1)
        short.extend((i, int(j)) for j in np.where((d2 > 1) & (d2 <= 200**2))[0] if i < j)
    rng.shuffle(short)
    pos = short[: len(short) // 2]
    nodes = [{"id": i, "lon": float(lons[i]), "lat": float(lats[i])} for i in range(n)]
    edges = [{"id": f"e{k}", "u": u, "v": v} for k, (u, v) in enumerate(pos)]
    eids = [e["id"] for e in edges]
    graph = {"nodes": nodes, "edges": edges}
    split = {
        "block_assignment": {
            "lat0": LAT0, "lon0": LON0,
            "blocks": [{"block_id": 0, "role": "val", "centroid_x_m": 0.0, "centroid_y_m": 0.0}],
        },
        "splits": {"train": [], "val": eids, "test": []},
        "supervision_edges": eids, "message_edges": [], "negatives": [],
    }
    return graph, split, coords


def _cfg(mode: str, seed: int = 42) -> dict[str, Any]:
    return {
        "neg_mode": mode, "neg_ratio": 1.0, "distance_match_bin_m": 20,
        "hard_negative_share": 0.5, "hard_negative_radius_m": 500, "seed": seed,
    }


def _distances(coords: NDArray[np.float64], pairs: list[tuple[Any, Any]]) -> NDArray[np.float64]:
    return np.array([float(np.hypot(*(coords[u] - coords[v]))) for u, v in pairs])


def test_matched_distribution_overlaps_positives() -> None:
    """The negative distance distribution matches the positives' — distance AUC ~ 0.5."""
    graph, split, coords = _synth_city()
    out = sample_negatives(split, graph, _cfg("distance_matched"), do_validate=False)
    pos_d = _distances(coords, [(e["u"], e["v"]) for e in graph["edges"]])
    neg_d = _distances(coords, [(n["u"], n["v"]) for n in out["negatives"]])
    # medians overlap within a bin, and no far-distance negatives leak in.
    assert abs(np.median(neg_d) - np.median(pos_d)) < 20.0
    assert neg_d.max() <= pos_d.max() + 20.0
    # the point: distance can no longer separate positives from negatives.
    labels = np.concatenate([np.ones(len(pos_d)), np.zeros(len(neg_d))])
    scores = -np.concatenate([pos_d, neg_d])  # shorter distance -> higher score
    assert abs(auc(scores, labels) - 0.5) < 0.1


def test_random_mode_distance_separates() -> None:
    """Contrast: the ADR-0011 random sampler leaves distance strongly separating."""
    graph, split, coords = _synth_city()
    out = sample_negatives(split, graph, _cfg("random"), do_validate=False)
    pos_d = _distances(coords, [(e["u"], e["v"]) for e in graph["edges"]])
    neg_d = _distances(coords, [(n["u"], n["v"]) for n in out["negatives"]])
    labels = np.concatenate([np.ones(len(pos_d)), np.zeros(len(neg_d))])
    scores = -np.concatenate([pos_d, neg_d])
    assert auc(scores, labels) > 0.6  # distance still carries the signal


def test_matched_guarantees_preserved() -> None:
    """Non-edge, no self-loop, de-duplicated, in-region (ADR-0011/0020 hold in matched)."""
    graph, split, coords = _synth_city()
    out = sample_negatives(split, graph, _cfg("distance_matched"), do_validate=False)
    real = {(min(e["u"], e["v"]), max(e["u"], e["v"])) for e in graph["edges"]}
    region = {n for e in graph["edges"] for n in (e["u"], e["v"])}
    seen: set[tuple[Any, Any]] = set()
    assert out["negatives"]
    for neg in out["negatives"]:
        assert neg["u"] != neg["v"], "self-loop"
        pair = (min(neg["u"], neg["v"]), max(neg["u"], neg["v"]))
        assert pair not in real, "sampled a real edge (would leak into message passing)"
        assert pair not in seen, "duplicate negative"
        assert neg["u"] in region and neg["v"] in region, "endpoint outside the role region"
        seen.add(pair)


def test_matched_reproducible() -> None:
    """Seeded matched sampling is byte-identical across runs (ADR-0021)."""
    graph, split, _ = _synth_city()
    a = sample_negatives(split, graph, _cfg("distance_matched"), do_validate=False)
    b = sample_negatives(split, graph, _cfg("distance_matched"), do_validate=False)
    assert a["negatives"] == b["negatives"]
    # a different seed changes the draw (sampling is actually stochastic, not fixed).
    c = sample_negatives(split, graph, _cfg("distance_matched", seed=7), do_validate=False)
    assert c["negatives"] != a["negatives"]
