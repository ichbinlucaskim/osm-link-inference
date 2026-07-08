"""Contract tests for prediction.schema.json (ADR-0019 model-output contract)."""

from __future__ import annotations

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
    validate(_load("prediction.valid.json"), "prediction")


def test_invalid_example_raises() -> None:
    """prob out of [0, 1] is rejected."""
    with pytest.raises(ContractError):
        validate(_load("prediction.invalid.json"), "prediction")


def test_prob_above_one_rejected() -> None:
    payload = _load("prediction.valid.json")
    payload["edge_candidates"][0]["prob"] = 1.2
    with pytest.raises(ContractError):
        validate(payload, "prediction")


def test_missing_required_field_rejected() -> None:
    payload = _load("prediction.valid.json")
    del payload["edge_candidates"]
    with pytest.raises(ContractError):
        validate(payload, "prediction")
