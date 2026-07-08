"""Tests for PHASE 2b message/supervision split (the link-prediction leakage guard)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osm_link_inference.split.message_supervision import message_supervision_split
from osm_link_inference.split.spatial_split import (
    Arr,
    count_cross_role_within_buffer,
    load_split_config,
    project_coords,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SNAPSHOT = "2026-06-29"
CITIES = ("Calgary", "Edmonton")


def _paths(city: str) -> tuple[Path, Path]:
    c = city.lower()
    return (
        ARTIFACTS_DIR / f"graph_{c}_{SNAPSHOT}.json",
        ARTIFACTS_DIR / f"split_{c}_{SNAPSHOT}.json",
    )


pytestmark = pytest.mark.skipif(
    not all(p.exists() for city in CITIES for p in _paths(city)),
    reason="PHASE 1b/2a artifacts not built; run build_graph.py, run_split.py",
)


def _load_2a_split(city: str) -> dict[str, Any]:
    """Load the split artifact as its true [2a]-stage input.

    The saved artifact is the final pipeline state (2a+2b+2c). [2b] consumes the
    [2a] output, so we strip the downstream 2b/2c fields — which also keeps the
    schema validation fast (no 100k+ negatives to re-validate here).
    """
    _, split_path = _paths(city)
    split: dict[str, Any] = json.loads(split_path.read_text())
    split["message_edges"] = []
    split["supervision_edges"] = []
    split["negatives"] = []
    return split


def _graph(city: str) -> dict[str, Any]:
    graph_path, _ = _paths(city)
    g: dict[str, Any] = json.loads(graph_path.read_text())
    return g


def _npair(emap: dict[Any, dict[str, Any]], eid: Any) -> tuple[Any, Any]:
    e = emap[eid]
    return (min(e["u"], e["v"]), max(e["u"], e["v"]))


def test_split_has_no_ml_dependency(import_is_torch_free) -> None:  # type: ignore[no-untyped-def]
    """The message/supervision split is set partitioning, not ML — no torch import."""
    assert import_is_torch_free("osm_link_inference.split.message_supervision")


@pytest.mark.parametrize("city", CITIES)
def test_message_supervision_disjoint(city: str) -> None:
    """ADR-0010/0020 invariant: message ∩ supervision = ∅ at edge-id AND node-pair level."""
    split = _load_2a_split(city)
    graph = _graph(city)
    config = load_split_config()
    # message_supervision_split validates against split.schema internally (the
    # producing boundary — validate-once, ADR-0014); a successful return is the
    # schema-validity assertion.
    out = message_supervision_split(split, graph, config)

    message = set(out["message_edges"])
    supervision = set(out["supervision_edges"])
    assert message
    assert supervision
    assert message.isdisjoint(supervision), f"{city}: message ∩ supervision (edge id) != ∅"

    # Node-pair firewall (ADR-0020): no message node-pair coincides with a supervision
    # node-pair — the strengthened invariant parallel edges could otherwise violate.
    emap = {e["id"]: e for e in graph["edges"]}
    msg_pairs = {_npair(emap, eid) for eid in out["message_edges"]}
    sup_pairs = {_npair(emap, eid) for eid in out["supervision_edges"]}
    assert msg_pairs.isdisjoint(sup_pairs), f"{city}: message ∩ supervision (node pair) != ∅"

    # [2c] not done yet.
    assert out["negatives"] == []

    # Composition: message ⊆ train region; val+test ⊆ supervision.
    s = out["splits"]
    assert message.issubset(set(s["train"]))
    assert set(s["val"]).issubset(supervision)
    assert set(s["test"]).issubset(supervision)


@pytest.mark.parametrize("city", CITIES)
def test_spatial_firewall_preserved(city: str) -> None:
    """2b preserves 2a's firewall: no cross-role supervision edge within buffer of a
    message edge (val/test targets stay >= buffer from the train message graph)."""
    graph = _graph(city)
    split = _load_2a_split(city)
    config = load_split_config()
    out = message_supervision_split(split, graph, config)

    nodes = graph["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    coords = project_coords(lons, float(lats.mean()), float(lons.mean()), lats)
    emap = {e["id"]: e for e in graph["edges"]}

    def endpoints(edge_ids: list[Any]) -> Arr:
        ids: set[int] = set()
        for eid in edge_ids:
            e = emap[eid]
            ids.add(idx[e["u"]])
            ids.add(idx[e["v"]])
        return np.array(sorted(ids))

    # Cross-role supervision = val + test (train-supervision is same-role as message
    # and is intentionally co-located for transductive training).
    cross_role_supervision = out["splits"]["val"] + out["splits"]["test"]
    msg_pts = coords[endpoints(out["message_edges"])]
    sup_pts = coords[endpoints(cross_role_supervision)]
    violations = count_cross_role_within_buffer(msg_pts, sup_pts, config["buffer_distance_m"])
    assert violations == 0, f"{city}: {violations} message/supervision endpoints within buffer"


def _synthetic_parallel() -> tuple[dict[str, Any], dict[str, Any]]:
    """A tiny [2a] split + graph where node-pair (1,2) has TWO parallel edges."""
    graph = {
        "edges": [
            {"id": "e1", "u": 1, "v": 2},
            {"id": "e2", "u": 1, "v": 2},  # parallel to e1 (same node-pair)
            {"id": "e3", "u": 2, "v": 3},
            {"id": "e4", "u": 3, "v": 4},
        ]
    }
    split: dict[str, Any] = {
        "schema_version": "1.0.0",
        "region": "synthetic",
        "snapshot_date": "2026-06-29",
        "strategy": "spatial_holdout",
        "block_assignment": {
            "basis": "kmeans_coords", "n_blocks": 1, "seed": 42,
            "projection": "equirectangular_m about (lat0, lon0)", "lat0": 0.0, "lon0": 0.0,
            "blocks": [{
                "block_id": 0, "role": "train", "centroid_x_m": 0.0, "centroid_y_m": 0.0,
                "n_nodes": 4, "n_internal_edges": 4,
            }],
        },
        "buffer": {"distance_m": 200, "units": "m", "n_boundary_edges_dropped": 0,
                   "n_buffer_nodes": 0},
        "splits": {"train": ["e1", "e2", "e3", "e4"], "val": [], "test": []},
        "message_edges": [], "supervision_edges": [], "negatives": [],
        "neg_ratio": 1.0, "hard_negative_share": 0.5,
    }
    return split, graph


def test_parallel_edges_never_straddle() -> None:
    """ADR-0020 fix: parallel edges on one node-pair land in the SAME split bucket,
    so no candidate node-pair coincides with a message-edge node-pair."""
    split, graph = _synthetic_parallel()
    config = load_split_config()
    out = message_supervision_split(split, graph, config)
    emap = {e["id"]: e for e in graph["edges"]}
    msg_pairs = {_npair(emap, eid) for eid in out["message_edges"]}
    sup_pairs = {_npair(emap, eid) for eid in out["supervision_edges"]}
    assert msg_pairs.isdisjoint(sup_pairs), "node-pair leakage: message ∩ supervision != ∅"

    message, supervision = set(out["message_edges"]), set(out["supervision_edges"])
    assert {"e1", "e2"} <= message or {"e1", "e2"} <= supervision, (
        "parallel edges e1/e2 straddled message and supervision"
    )
