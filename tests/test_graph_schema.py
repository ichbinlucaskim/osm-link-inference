"""Contract tests for graph.schema.json and the contracts.validate entry point."""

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
    """The hand-built valid graph satisfies the schema."""
    validate(_load("graph.valid.json"), "graph")


def test_invalid_example_raises() -> None:
    """The hand-built invalid graph (service highway + bad provenance) is rejected."""
    with pytest.raises(ContractError):
        validate(_load("graph.invalid.json"), "graph")


def test_service_highway_is_rejected() -> None:
    """A `service` highway class violates the drivable-class enum (ADR-0005)."""
    payload = _load("graph.valid.json")
    payload["edges"][0]["highway"] = "service"
    with pytest.raises(ContractError):
        validate(payload, "graph")


def test_observed_false_requires_null_value() -> None:
    """observed:false with a non-null value violates the leakage invariant (ADR-0006)."""
    payload = _load("graph.valid.json")
    # lanes was observed:true/value:2 — flip provenance but keep the value.
    payload["edges"][0]["lanes"] = {"value": 2, "observed": False}
    with pytest.raises(ContractError):
        validate(payload, "graph")


def test_observed_false_with_null_value_is_ok() -> None:
    """observed:false with value:null is the legitimate 'missing' encoding."""
    payload = _load("graph.valid.json")
    payload["edges"][0]["lanes"] = {"value": None, "observed": False}
    validate(payload, "graph")


def test_unknown_schema_name_raises() -> None:
    """Requesting a schema with no file is a clear ContractError, not a crash."""
    with pytest.raises(ContractError):
        validate(_load("graph.valid.json"), "does_not_exist")


def test_missing_required_edge_field_raises() -> None:
    """length_m is required on every edge."""
    payload = _load("graph.valid.json")
    del payload["edges"][0]["length_m"]
    with pytest.raises(ContractError):
        validate(payload, "graph")


def test_validate_does_not_mutate_payload() -> None:
    """Validation is read-only with respect to the payload."""
    payload = _load("graph.valid.json")
    before = copy.deepcopy(payload)
    validate(payload, "graph")
    assert payload == before
