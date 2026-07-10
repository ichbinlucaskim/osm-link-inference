"""PHASE 3 stretch + path pair features (ADR-0022) — small synthetic, torch-free.

Unit-checks the on-graph-distance / stretch / truncated-Katz maths on tiny graphs
with a KNOWN detour, and an end-to-end extract_features run on a 4-node "square with a
missing side" that validates against features.schema. No real-city data (fast).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pytest

from osm_link_inference.contracts import validate
from osm_link_inference.features import extract_features
from osm_link_inference.features.extract import (
    PAIR_FEATURE_NAMES,
    _cn_l3,
    _katz_trunc,
    _on_graph_distances,
)


def _square() -> nx.Graph:
    """A-B-C-D path (each edge 10 m); the A-D side is MISSING (the hole)."""
    g = nx.Graph()
    for u, v in [("A", "B"), ("B", "C"), ("C", "D")]:
        g.add_edge(u, v, length_m=10.0)
    return g


def test_on_graph_distance_bounded_and_reused() -> None:
    """Weighted shortest path on the message graph; one Dijkstra reused per source."""
    g = _square()
    out = _on_graph_distances(g, {"A": [(0, "D"), (1, "C")]}, cutoff=750.0)
    assert out[0] == 30.0  # A-B-C-D detour
    assert out[1] == 20.0  # A-B-C
    # unreachable within cutoff -> capped (a "missing bridge" signal, not a crash).
    g.add_node("Z")
    assert _on_graph_distances(g, {"Z": [(0, "A")]}, cutoff=750.0)[0] == 750.0


def test_katz_survives_zero_common_neighbors() -> None:
    """CN=0 pair still has a nonzero length-3 Katz term (the point of ADR-0022)."""
    adj = _square().adj
    cn_ad, l3_ad = _cn_l3(adj, "A", "D")
    assert (cn_ad, l3_ad) == (0, 1)  # no common neighbor, one length-3 path A-B-C-D
    assert _katz_trunc(cn_ad, l3_ad, 0.1, 3) == pytest.approx(0.1**3)  # beta^3 * 1
    cn_ac, l3_ac = _cn_l3(adj, "A", "C")
    assert (cn_ac, l3_ac) == (1, 0)  # share B; no length-3 walk
    assert _katz_trunc(cn_ac, l3_ac, 0.1, 3) == pytest.approx(0.1**2)  # beta^2 * 1


def _tiny_city() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A-B-C-D square (message path) with A-D held out as the positive candidate."""
    def node(nid: str, dlat: float, dlon: float) -> dict[str, Any]:
        return {"id": nid, "lat": 51.0 + dlat, "lon": -114.0 + dlon}

    # A and D ~10 m apart (north); B,C offset west so the path detours around.
    nodes = [node("A", 0, 0), node("B", 0, -2e-4), node("C", 8.98e-5, -2e-4),
             node("D", 8.98e-5, 0)]

    def edge(eid: str, u: str, v: str) -> dict[str, Any]:
        obs = {"value": 1.0, "observed": True}
        return {"id": eid, "u": u, "v": v, "highway": "residential", "length_m": 10.0,
                "lanes": obs, "maxspeed": obs, "oneway": obs}

    edges = [edge("AB", "A", "B"), edge("BC", "B", "C"), edge("CD", "C", "D"),
             edge("AD", "A", "D")]  # AD is the held-out (missing-side) positive
    graph = {"region": "tiny", "snapshot_date": "2026-06-29", "nodes": nodes, "edges": edges}
    split = {
        "strategy": "spatial_holdout",
        "block_assignment": {"lat0": 51.0, "lon0": -114.0},
        "splits": {"train": ["AB", "BC", "CD", "AD"], "val": [], "test": []},
        "message_edges": ["AB", "BC", "CD"],
        "supervision_edges": ["AD"],
        "negatives": [{"u": "A", "v": "C", "hard": True, "block_id": 0}],
    }
    config = {
        "betweenness_k": 4, "seed": 42, "highway_classes": ["residential"],
        "katz_beta": 0.1, "katz_max_len": 3, "stretch_cutoff_m": 750.0, "min_euclidean_m": 1.0,
    }
    return graph, split, config


def test_extract_pair_features_end_to_end() -> None:
    """4 pair features; the held-out A-D positive shows the detour (on-graph 30, stretch~3)."""
    graph, split, config = _tiny_city()
    r = extract_features(graph, split, config, do_validate=True)
    validate(r.payload, "features")
    assert PAIR_FEATURE_NAMES == ["endpoint_distance_m", "on_graph_distance_m", "stretch",
                                  "katz_trunc"]
    assert r.pair_features_raw.shape[1] == 4
    pos = int(np.where(r.pair_label == 1)[0][0])  # the A-D positive row
    euclid, on_graph, stretch, katz = r.pair_features_raw[pos]
    assert on_graph == 30.0                       # A-B-C-D on the message graph
    assert 8.0 < euclid < 12.0                    # A,D ~10 m straight-line
    assert stretch == pytest.approx(on_graph / euclid)
    assert stretch > 2.5                          # a real detour -> likely missing link
    assert katz == pytest.approx(0.1**3)          # CN=0, one length-3 path


def test_firewall_rejects_candidate_in_message_graph() -> None:
    """A candidate that is also a message edge would leak (stretch ~1) — must raise."""
    graph, split, config = _tiny_city()
    split["supervision_edges"] = ["AB"]  # AB is a message edge -> firewall violation
    with pytest.raises(ValueError, match="leakage"):
        extract_features(graph, split, config, do_validate=False)


def test_pair_features_reproducible() -> None:
    """Deterministic: a twice-run yields identical pair features (seeded)."""
    graph, split, config = _tiny_city()
    a = extract_features(graph, split, config, do_validate=False)
    b = extract_features(graph, split, config, do_validate=False)
    assert np.array_equal(a.pair_features, b.pair_features)
