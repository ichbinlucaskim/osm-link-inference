"""Tests for PHASE 2c negative sampling (ADR-0011): validity, confinement, repro."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import load_split_config, project_coords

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
    reason="PHASE 1b/2a/2b artifacts not built",
)


def _load(city: str) -> tuple[dict[str, Any], dict[str, Any]]:
    graph_path, split_path = _paths(city)
    return json.loads(graph_path.read_text()), json.loads(split_path.read_text())


def _real_edges(graph: dict[str, Any]) -> set[tuple[Any, Any]]:
    return {(min(e["u"], e["v"]), max(e["u"], e["v"])) for e in graph["edges"]}


def _role_of_node(graph: dict[str, Any], split: dict[str, Any]) -> dict[Any, str]:
    emap = {e["id"]: e for e in graph["edges"]}
    role_of: dict[Any, str] = {}
    for role in ("train", "val", "test"):
        for eid in split["splits"][role]:
            e = emap[eid]
            role_of[e["u"]] = role
            role_of[e["v"]] = role
    return role_of


def test_split_has_no_ml_dependency() -> None:
    """Negative sampling is combinatorial, not ML — no torch/model/training import."""
    import osm_link_inference.split.negative_sampling  # noqa: F401

    assert "torch" not in sys.modules
    assert "osm_link_inference.model" not in sys.modules
    assert "osm_link_inference.training" not in sys.modules


@pytest.mark.parametrize("city", CITIES)
def test_negatives_validity(city: str) -> None:
    """Every negative is a true non-edge, no self-loops, no duplicates; ~neg_ratio."""
    graph, split = _load(city)
    config = load_split_config()
    out = sample_negatives(split, graph, config, do_validate=False)
    neg = out["negatives"]
    assert neg

    real = _real_edges(graph)
    seen: set[tuple[Any, Any]] = set()
    for n in neg:
        assert n["u"] != n["v"], "self-loop"
        pair = (min(n["u"], n["v"]), max(n["u"], n["v"]))
        assert pair not in real, "sampled a real edge as negative"
        assert pair not in seen, "duplicate negative"
        seen.add(pair)

    realized = len(neg) / len(out["supervision_edges"])
    assert abs(realized - config["neg_ratio"]) < 0.05, realized


@pytest.mark.parametrize("city", CITIES)
def test_spatial_confinement(city: str) -> None:
    """Leakage guard: no negative spans differently-roled regions (ADR-0009/0011)."""
    graph, split = _load(city)
    config = load_split_config()
    out = sample_negatives(split, graph, config, do_validate=False)
    role_of = _role_of_node(graph, split)
    cross = sum(1 for n in out["negatives"] if role_of.get(n["u"]) != role_of.get(n["v"]))
    assert cross == 0, f"{city}: {cross} negatives cross role regions"


@pytest.mark.parametrize("city", CITIES)
def test_hard_negatives_are_proximate_and_unconnected(city: str) -> None:
    """Hard negatives: within radius AND unconnected; easy negatives are non-adjacent."""
    graph, split = _load(city)
    config = load_split_config()
    out = sample_negatives(split, graph, config, do_validate=False)

    nodes = graph["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    ba = out["block_assignment"]
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)
    real = _real_edges(graph)
    r2 = float(config["hard_negative_radius_m"]) ** 2

    for n in out["negatives"]:
        pair = (min(n["u"], n["v"]), max(n["u"], n["v"]))
        assert pair not in real  # all negatives non-adjacent
        if n["hard"]:
            d2 = float(((coords[idx[n["u"]]] - coords[idx[n["v"]]]) ** 2).sum())
            assert d2 <= r2, "hard negative beyond radius"


def test_reproducibility_calgary() -> None:
    """Twice-run produces byte-identical negatives (seed works)."""
    graph, split = _load("Calgary")
    config = load_split_config()
    a = sample_negatives(split, graph, config, do_validate=False)
    b = sample_negatives(split, graph, config, do_validate=False)
    assert a["negatives"] == b["negatives"]


def test_output_validates_against_schema() -> None:
    """The emitted split (with negatives) validates against split.schema.

    sample_negatives validates internally at the producing boundary (do_validate
    defaults True — validate-once, ADR-0014); it raises ContractError on an invalid
    payload, so a successful return is the schema-validity assertion.
    """
    graph, split = _load("Calgary")
    config = load_split_config()
    out = sample_negatives(split, graph, config)
    assert out["negatives"]
