"""Tests for PHASE 2c negative sampling (ADR-0011): validity, confinement, repro.

City data is built once via the session-scoped fixtures in conftest.py
(`real_graph`, `split_input`, `sampled_split`) — the ~240k-node sampler runs once
per city instead of once per test. Fixture values are consumed read-only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osm_link_inference.contracts import validate
from osm_link_inference.eval.metrics import auc
from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import project_coords

CITIES = ("Calgary", "Edmonton")
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
SNAPSHOT = "2026-06-29"

# Matches conftest.GraphFactory; the session fixtures are injected by name.
GraphFactory = Callable[[str], dict[str, Any]]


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


def test_split_has_no_ml_dependency(import_is_torch_free) -> None:  # type: ignore[no-untyped-def]
    """Negative sampling is combinatorial, not ML — importing it must not pull in torch."""
    assert import_is_torch_free("osm_link_inference.split.negative_sampling")


@pytest.mark.parametrize("city", CITIES)
def test_negatives_validity(
    city: str, real_graph: GraphFactory, sampled_split: GraphFactory,
    split_config: dict[str, Any],
) -> None:
    """Every negative is a true non-edge, no self-loops, no duplicates; ~neg_ratio."""
    graph = real_graph(city)
    out = sampled_split(city)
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

    ratio = split_config["neg_ratio"]
    realized = len(neg) / len(out["supervision_edges"])
    if split_config.get("neg_mode", "random") == "distance_matched":
        # Matched mode may under-fill the shortest (edge-dense) distance bins where
        # few non-edges exist — realized sits at/below ratio, not above (ADR-0021).
        assert 0.8 * ratio <= realized <= ratio + 0.05, realized
    else:
        assert abs(realized - ratio) < 0.05, realized


@pytest.mark.parametrize("city", CITIES)
def test_spatial_confinement(
    city: str, real_graph: GraphFactory, sampled_split: GraphFactory
) -> None:
    """Leakage guard: no negative spans differently-roled regions (ADR-0009/0011)."""
    graph = real_graph(city)
    out = sampled_split(city)
    role_of = _role_of_node(graph, out)
    cross = sum(1 for n in out["negatives"] if role_of.get(n["u"]) != role_of.get(n["v"]))
    assert cross == 0, f"{city}: {cross} negatives cross role regions"


@pytest.mark.parametrize("city", CITIES)
def test_hard_negatives_are_proximate_and_unconnected(
    city: str, real_graph: GraphFactory, sampled_split: GraphFactory,
    split_config: dict[str, Any],
) -> None:
    """Hard negatives: within radius AND unconnected; easy negatives are non-adjacent."""
    graph = real_graph(city)
    out = sampled_split(city)

    nodes = graph["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    ba = out["block_assignment"]
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)
    real = _real_edges(graph)
    r2 = float(split_config["hard_negative_radius_m"]) ** 2

    for n in out["negatives"]:
        pair = (min(n["u"], n["v"]), max(n["u"], n["v"]))
        assert pair not in real  # all negatives non-adjacent
        if n["hard"]:
            d2 = float(((coords[idx[n["u"]]] - coords[idx[n["v"]]]) ** 2).sum())
            assert d2 <= r2, "hard negative beyond radius"


def test_negatives_reproducible(
    real_graph: GraphFactory, split_input: GraphFactory, sampled_split: GraphFactory,
    split_config: dict[str, Any],
) -> None:
    """Seed determinism: a fresh sample is byte-identical to the shared fixture.

    This both proves reproducibility AND that the once-sampled shared fixture is
    faithful to a fresh sampling run (no fixture-caching artefact).
    """
    fresh = sample_negatives(
        split_input("Calgary"), real_graph("Calgary"), split_config, do_validate=False
    )
    assert fresh["negatives"] == sampled_split("Calgary")["negatives"]


@pytest.mark.parametrize("city", CITIES)
def test_distance_matched_removes_distance_signal(
    city: str, real_graph: GraphFactory, sampled_split: GraphFactory,
    split_config: dict[str, Any],
) -> None:
    """ADR-0021 at scale: matched negatives overlap positives in endpoint distance, so

    distance-alone AUC collapses from ~0.80 (random negatives) toward 0.5.
    """
    if split_config.get("neg_mode", "random") != "distance_matched":
        pytest.skip("only meaningful in distance_matched mode")
    graph = real_graph(city)
    out = sampled_split(city)
    nodes = graph["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    ba = out["block_assignment"]
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)
    emap = {e["id"]: e for e in graph["edges"]}

    def dist(u: Any, v: Any) -> float:
        return float(np.hypot(*(coords[idx[u]] - coords[idx[v]])))

    pos = np.array([dist(emap[e]["u"], emap[e]["v"]) for e in out["supervision_edges"]])
    neg = np.array([dist(n["u"], n["v"]) for n in out["negatives"]])
    # medians overlap (were ~17 m vs ~288 m under random negatives).
    assert abs(np.median(neg) - np.median(pos)) < 25.0, (np.median(pos), np.median(neg))
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = -np.concatenate([pos, neg])
    assert auc(scores, labels) < 0.65, "distance still separates — matching failed"


def test_output_validates_against_schema(sampled_split: GraphFactory) -> None:
    """The emitted split (with negatives) validates against split.schema.

    The shared fixture is sampled with do_validate=False (fast); this is the single
    authoritative schema validation of the large 2c payload (validate-once, ADR-0014).
    """
    out = sampled_split("Calgary")
    validate(out, "split")
    assert out["negatives"]
