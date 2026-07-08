"""Contract tests for features.schema.json (ADR-0015 strategy, ADR-0016 leakage).

Schema shape only — PHASE 3 feature extraction is not implemented yet. These lock
the leakage invariants the schema encodes: fit-on-train-only, message-graph-only
structural features, and no raw absolute coordinates (ADR-0004).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from osm_link_inference.contracts import ContractError, validate

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "schemas" / "examples"


def _load(name: str) -> dict[str, Any]:
    with (EXAMPLES_DIR / name).open(encoding="utf-8") as fh:
        payload: dict[str, Any] = json.load(fh)
    return payload


def test_valid_example_passes() -> None:
    """The hand-built valid feature set satisfies the schema."""
    validate(_load("features.valid.json"), "features")


def test_invalid_example_raises() -> None:
    """The hand-built invalid feature set (fit_on:'all') is rejected."""
    with pytest.raises(ContractError):
        validate(_load("features.invalid.json"), "features")


def test_fit_on_all_is_rejected() -> None:
    """fit_on must be the const 'train_only' (ADR-0016 — never fit on all data)."""
    payload = _load("features.valid.json")
    payload["fit_on"] = "all"
    with pytest.raises(ContractError):
        validate(payload, "features")


def test_full_graph_structural_source_is_rejected() -> None:
    """structural_source must be 'message_graph' (ADR-0016 — never full graph)."""
    payload = _load("features.valid.json")
    payload["structural_source"] = "full_graph"
    with pytest.raises(ContractError):
        validate(payload, "features")


def test_raw_coordinate_feature_is_rejected() -> None:
    """A raw absolute-coordinate feature violates ADR-0004 (no position memorization)."""
    payload = _load("features.valid.json")
    payload["structural_features"].append({"name": "raw_lat", "scope": "node"})
    with pytest.raises(ContractError):
        validate(payload, "features")


def test_excluded_must_list_raw_coordinates() -> None:
    """excluded MUST record raw_lon and raw_lat (ADR-0004), else the contract fails."""
    payload = _load("features.valid.json")
    payload["excluded"] = ["raw_lon"]
    with pytest.raises(ContractError):
        validate(payload, "features")


def test_validate_does_not_mutate_payload() -> None:
    """Validation is read-only with respect to the payload."""
    payload = _load("features.valid.json")
    before = copy.deepcopy(payload)
    validate(payload, "features")
    assert payload == before
