"""Tests for PHASE 2b message/supervision split (the link-prediction leakage guard)."""

from __future__ import annotations

import json
import sys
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


def test_split_has_no_ml_dependency() -> None:
    """The message/supervision split is set partitioning, not ML — no torch/model."""
    import osm_link_inference.split.message_supervision  # noqa: F401

    assert "torch" not in sys.modules
    assert "osm_link_inference.model" not in sys.modules
    assert "osm_link_inference.training" not in sys.modules


@pytest.mark.parametrize("city", CITIES)
def test_message_supervision_disjoint(city: str) -> None:
    """Core ADR-0010 invariant: message_edges ∩ supervision_edges = ∅."""
    split = _load_2a_split(city)
    config = load_split_config()
    # message_supervision_split validates against split.schema internally (the
    # producing boundary — validate-once, ADR-0014); a successful return is the
    # schema-validity assertion.
    out = message_supervision_split(split, config)

    message = set(out["message_edges"])
    supervision = set(out["supervision_edges"])
    assert message
    assert supervision
    assert message.isdisjoint(supervision), f"{city}: message ∩ supervision != ∅"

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
    graph_path, _ = _paths(city)
    graph = json.loads(graph_path.read_text())
    split = _load_2a_split(city)
    config = load_split_config()
    out = message_supervision_split(split, config)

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
