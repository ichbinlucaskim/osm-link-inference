"""Tests for PHASE 2a spatial holdout split (the leakage firewall)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osm_link_inference.contracts import ContractError, validate
from osm_link_inference.split.spatial_split import (
    Arr,
    count_cross_role_within_buffer,
    load_split_config,
    project_coords,
    spatial_holdout,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EXAMPLES_DIR = REPO_ROOT / "schemas" / "examples"
SNAPSHOT = "2026-06-29"
CITY_PAYLOADS = {
    "Calgary": ARTIFACTS_DIR / f"graph_calgary_{SNAPSHOT}.json",
    "Edmonton": ARTIFACTS_DIR / f"graph_edmonton_{SNAPSHOT}.json",
}


def test_split_examples() -> None:
    """The valid example passes split.schema; the strategy='random' one is rejected."""
    valid = json.loads((EXAMPLES_DIR / "split.valid.json").read_text())
    validate(valid, "split")
    invalid = json.loads((EXAMPLES_DIR / "split.invalid.json").read_text())
    with pytest.raises(ContractError):
        validate(invalid, "split")


def test_strategy_random_is_rejected() -> None:
    """strategy must be the const 'spatial_holdout' (ADR-0009 — never random)."""
    payload = json.loads((EXAMPLES_DIR / "split.valid.json").read_text())
    payload["strategy"] = "random"
    with pytest.raises(ContractError):
        validate(payload, "split")


def test_split_has_no_ml_dependency() -> None:
    """The spatial split is geometry, not ML: no torch / model / training import."""
    import osm_link_inference.split.spatial_split  # noqa: F401

    assert "torch" not in sys.modules
    assert "osm_link_inference.model" not in sys.modules
    assert "osm_link_inference.training" not in sys.modules


@pytest.mark.skipif(
    not all(p.exists() for p in CITY_PAYLOADS.values()),
    reason="PHASE 1b city payloads not built; run scripts/build_graph.py",
)
@pytest.mark.parametrize("city", ["Calgary", "Edmonton"])
def test_no_unmapped_edges_after_integrity_fix(city: str) -> None:
    """ADR-0012: the gate-passed graph has zero dangling endpoints, so 2a sees none."""
    graph = json.loads(CITY_PAYLOADS[city].read_text())
    node_ids = {n["id"] for n in graph["nodes"]}
    unmapped = sum(1 for e in graph["edges"] if e["u"] not in node_ids or e["v"] not in node_ids)
    assert unmapped == 0


@pytest.mark.skipif(
    not all(p.exists() for p in CITY_PAYLOADS.values()),
    reason="PHASE 1b city payloads not built; run scripts/build_graph.py",
)
@pytest.mark.parametrize("city", ["Calgary", "Edmonton"])
def test_real_city_spatial_holdout(city: str) -> None:
    """Real city produces a valid split, hits target proportions, and is leak-free."""
    graph = json.loads(CITY_PAYLOADS[city].read_text())
    config = load_split_config()
    # spatial_holdout validates against split.schema internally (the producing
    # boundary — validate-once, ADR-0014); it raises ContractError on an invalid
    # payload, so a successful return is the schema-validity assertion.
    split = spatial_holdout(graph, config)

    # 2b/2c not implemented yet — those fields stay empty.
    assert split["message_edges"] == []
    assert split["supervision_edges"] == []
    assert split["negatives"] == []

    s = split["splits"]
    total = len(s["train"]) + len(s["val"]) + len(s["test"])
    assert total > 0
    for role, target in (("train", config["train_frac"]), ("val", config["val_frac"]),
                         ("test", config["test_frac"])):
        assert abs(len(s[role]) / total - target) < 0.06, (role, len(s[role]) / total)

    # Firewall: no surviving train edge endpoint within the buffer of a test endpoint.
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

    train_pts = coords[endpoints(s["train"])]
    test_pts = coords[endpoints(s["test"])]
    violations = count_cross_role_within_buffer(train_pts, test_pts, config["buffer_distance_m"])
    assert violations == 0, f"{city}: {violations} train/test endpoints within buffer"
