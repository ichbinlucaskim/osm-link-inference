"""PHASE 3 feature firewall tests (ADR-0015 strategy, ADR-0016 leakage discipline).

The PHASE-3 analogue of the PHASE-2 firewall tests: structural features are computed
on the message graph only, transforms are fit on train only, no unobserved attribute
or raw coordinate leaks in. City features are built once via the session-scoped
`extracted_features` fixture (conftest.py); consumed read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from osm_link_inference.contracts import validate
from osm_link_inference.features import extract_features

# tests/ is not a package; define the tiny helpers locally.
CITIES = ("Calgary", "Edmonton")
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
SNAPSHOT = "2026-06-29"


def _paths(city: str) -> tuple[Path, Path]:
    c = city.lower()
    return (
        ARTIFACTS_DIR / f"graph_{c}_{SNAPSHOT}.json",
        ARTIFACTS_DIR / f"split_{c}_{SNAPSHOT}.json",
    )


pytestmark = pytest.mark.skipif(
    not all(p.exists() for city in CITIES for p in _paths(city)),
    reason="PHASE 1b/2 artifacts not built",
)


def _node_train_mask(graph: dict[str, Any], split: dict[str, Any]) -> NDArray[np.bool_]:
    """Independent recompute: nodes that are endpoints of a train-split edge."""
    index_of = {n["id"]: i for i, n in enumerate(graph["nodes"])}
    emap = {e["id"]: e for e in graph["edges"]}
    mask = np.zeros(len(graph["nodes"]), dtype=bool)
    for eid in split["splits"]["train"]:
        e = emap[eid]
        mask[index_of[e["u"]]] = True
        mask[index_of[e["v"]]] = True
    return mask


def test_features_have_no_ml_dependency() -> None:
    """Feature extraction is numpy/networkx, not ML — no torch/model/training import."""
    import osm_link_inference.features.extract  # noqa: F401

    assert "torch" not in sys.modules
    assert "osm_link_inference.model" not in sys.modules
    assert "osm_link_inference.training" not in sys.modules


@pytest.mark.parametrize("city", CITIES)
def test_features_schema_valid_and_dims(city, extracted_features) -> None:  # type: ignore[no-untyped-def]
    """Both cities emit features.schema-valid features with consistent matrix dims."""
    r = extracted_features(city)
    validate(r.payload, "features")
    assert r.node_features.shape[0] == r.payload["node_feature_matrix"]["n_rows"]
    assert r.edge_features.shape[0] == r.payload["edge_feature_matrix"]["n_rows"]
    assert r.pair_features.shape[0] == r.payload["pair_feature_matrix"]["n_rows"]
    # candidates = supervision positives + negatives
    assert r.pair_label.sum() > 0 and (r.pair_label == 0).sum() > 0


@pytest.mark.parametrize("city", CITIES)
def test_structural_source_is_message_graph(  # type: ignore[no-untyped-def]
    city, real_graph, sampled_split, extracted_features
) -> None:
    """Firewall (ADR-0016): structural features use the message graph, not the full graph.

    Handshake lemma: the sum of node degrees equals 2*|message_edges|. If degree had
    been computed over the full graph (including supervision/test edges) the sum would
    be 2*|all_edges| — strictly larger — so this pins the message-only restriction.
    """
    r = extracted_features(city)
    split = sampled_split(city)
    graph = real_graph(city)
    raw_degree_sum = float(r.node_features_raw[:, 0].sum())
    assert raw_degree_sum == pytest.approx(2 * len(split["message_edges"]))
    assert raw_degree_sum != pytest.approx(2 * len(graph["edges"]))


@pytest.mark.parametrize("city", CITIES)
def test_transforms_fit_on_train_only(city, real_graph, sampled_split, extracted_features) -> None:  # type: ignore[no-untyped-def]
    """Firewall (ADR-0016): scaler statistics come from train rows only.

    The persisted node-degree mean equals the train-only mean; injecting an extreme
    value into a val/test row does NOT change it (whereas a fit-on-all mean would
    move), proving val/test never entered the fit.
    """
    r = extracted_features(city)
    train_mask = _node_train_mask(real_graph(city), sampled_split(city))
    raw = r.node_features_raw[:, 0].copy()

    assert r.scaler["node_mean"][0] == pytest.approx(float(raw[train_mask].mean()))

    val_test_idx = int(np.where(~train_mask)[0][0])
    raw[val_test_idx] = 1e9
    # train mask excludes the injected row -> scaler (train mean) unmoved...
    assert r.scaler["node_mean"][0] == pytest.approx(float(raw[train_mask].mean()))
    # ...but a fit-on-ALL mean would have moved to the injected extreme.
    assert r.scaler["node_mean"][0] != pytest.approx(float(raw.mean()))

    # Applying the persisted transform reproduces the standardized column exactly.
    m, sd = r.scaler["node_mean"][0], r.scaler["node_std"][0]
    np.testing.assert_allclose(
        (r.node_features_raw[:, 0] - m) / sd, r.node_features[:, 0], rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("city", CITIES)
def test_provenance_no_unobserved_value_leaks(city, extracted_features) -> None:  # type: ignore[no-untyped-def]
    """Firewall (ADR-0006): an attribute value is a feature only where observed:true.

    Wherever an `<attr>_observed` flag is 0, the raw `<attr>` value column must be 0
    (masked) — the to-be-inferred value never enters the feature matrix.
    """
    r = extracted_features(city)
    names = r.edge_feature_names
    raw = r.edge_features_raw
    for attr in ("lanes", "maxspeed", "oneway"):
        vcol = names.index(attr)
        ocol = names.index(f"{attr}_observed")
        unobserved = raw[:, ocol] == 0.0
        assert np.all(raw[unobserved, vcol] == 0.0), f"{city}: unobserved {attr} value leaked"


@pytest.mark.parametrize("city", CITIES)
def test_no_raw_coordinates(city, extracted_features) -> None:  # type: ignore[no-untyped-def]
    """Firewall (ADR-0004): raw absolute coordinates are excluded and never a feature."""
    r = extracted_features(city)
    assert "raw_lon" in r.payload["excluded"] and "raw_lat" in r.payload["excluded"]
    all_names = (
        [f["name"] for f in r.payload["structural_features"]]
        + [f["name"] for f in r.payload["attribute_features"]]
        + r.edge_feature_names
    )
    for banned in ("raw_lon", "raw_lat", "lon", "lat"):
        assert banned not in all_names
    # node matrix is exactly [degree, betweenness] — no coordinate columns.
    assert r.node_features.shape[1] == 2


def test_features_reproducible(  # type: ignore[no-untyped-def]
    real_graph, sampled_split, extracted_features, features_config
) -> None:
    """Determinism: a fresh extraction is identical to the shared fixture (seeded)."""
    fresh = extract_features(
        real_graph("Calgary"), sampled_split("Calgary"), features_config, do_validate=False
    )
    ref = extracted_features("Calgary")
    assert np.array_equal(fresh.node_features, ref.node_features)
    assert np.array_equal(fresh.edge_features, ref.edge_features)
    assert np.array_equal(fresh.pair_features, ref.pair_features)
