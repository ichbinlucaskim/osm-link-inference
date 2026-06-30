"""Tests for the PHASE 1c deterministic validation gate.

Breakage cases run on a small synthetic passing graph (fast); the two real city
payloads are validated once each to confirm they PASS with default thresholds.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from osm_link_inference.contracts import ContractError, validate
from osm_link_inference.data.validation_gate import load_gate_config, validate_graph

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EXAMPLES_DIR = REPO_ROOT / "schemas" / "examples"
SNAPSHOT = "2026-06-29"
CITY_PAYLOADS = {
    "Calgary": ARTIFACTS_DIR / f"graph_calgary_{SNAPSHOT}.json",
    "Edmonton": ARTIFACTS_DIR / f"graph_edmonton_{SNAPSHOT}.json",
}


def _config() -> dict[str, Any]:
    return load_gate_config()


def _synthetic_pass() -> dict[str, Any]:
    """A small connected 6-cycle drive graph that passes every gate check."""
    n = 6
    nodes = [
        {"id": i, "lon": -114.0 + 0.001 * i, "lat": 51.0 + 0.001 * i, "degree": 2}
        for i in range(n)
    ]
    edges = [
        {
            "id": f"e{i}",
            "u": i,
            "v": (i + 1) % n,
            "highway": "residential",
            "length_m": 100.0,
            "lanes": {"value": 2, "observed": True},
            "maxspeed": {"value": 50, "observed": True},
            "oneway": {"value": False, "observed": True},
            "name": "Test Street",
        }
        for i in range(n)
    ]
    return {
        "schema_version": "1.0.0",
        "region": "alberta",
        "snapshot_date": SNAPSHOT,
        "expected_md5": "14f6bc067b6d4bb0266e16f98b29f746",
        "graph_model": "primal",
        "network_filter": "drive",
        "n_nodes": n,
        "n_edges": n,
        "n_components": 1,
        "n_orphan_nodes": 0,
        "nodes": nodes,
        "edges": edges,
    }


def test_quality_report_examples() -> None:
    """The valid example passes quality_report.schema; the invalid one fails."""
    valid = json.loads((EXAMPLES_DIR / "quality_report.valid.json").read_text())
    validate(valid, "quality_report")
    invalid = json.loads((EXAMPLES_DIR / "quality_report.invalid.json").read_text())
    with pytest.raises(ContractError):
        validate(invalid, "quality_report")


def test_synthetic_base_passes() -> None:
    """The synthetic base PASSes cleanly (so breakage tests isolate one failure)."""
    report = validate_graph(_synthetic_pass(), _config())
    assert report["gate"] == "PASS", report["failures"]
    validate(report, "quality_report")


def test_referential_integrity_failure() -> None:
    """A dangling edge (endpoint not in node set) hard-FAILs referential_integrity."""
    payload = _synthetic_pass()
    payload["edges"][0]["v"] = 999999  # endpoint absent from the node list (ADR-0012)
    report = validate_graph(payload, _config())
    assert report["gate"] == "FAIL"
    assert "referential_integrity" in report["failures"]
    check = next(c for c in report["checks"] if c["name"] == "referential_integrity")
    assert check["actual"] >= 1 and check["passed"] is False


def test_connectivity_failure() -> None:
    """Injecting extra disconnected components FAILs the connectivity check."""
    payload = _synthetic_pass()
    payload["n_components"] = 5
    report = validate_graph(payload, _config())
    assert report["gate"] == "FAIL"
    assert "connectivity_components" in report["failures"]


def test_maxspeed_floor_failure() -> None:
    """Dropping maxspeed coverage below the floor FAILs the coverage check."""
    payload = _synthetic_pass()
    for edge in payload["edges"]:
        edge["maxspeed"] = {"value": None, "observed": False}
    report = validate_graph(payload, _config())
    assert report["gate"] == "FAIL"
    assert "maxspeed_coverage_floor" in report["failures"]


def test_schema_invalid_short_circuits() -> None:
    """A schema-invalid payload hard-FAILs on schema and records no other checks."""
    payload = _synthetic_pass()
    payload["edges"][0]["highway"] = "service"  # not in the drivable enum
    report = validate_graph(payload, _config())
    assert report["gate"] == "FAIL"
    assert report["failures"] == ["schema_valid"]
    assert [c["name"] for c in report["checks"]] == ["schema_valid"]
    validate(report, "quality_report")  # report still valid even on short-circuit


def test_validate_graph_does_not_mutate_payload() -> None:
    """The gate is read-only with respect to its input payload."""
    payload = _synthetic_pass()
    before = copy.deepcopy(payload)
    validate_graph(payload, _config())
    assert payload == before


def test_gate_has_no_ml_dependency() -> None:
    """The gate is deterministic: it pulls in neither torch nor model/training."""
    import osm_link_inference.data.validation_gate  # noqa: F401

    assert "torch" not in sys.modules
    assert "osm_link_inference.model" not in sys.modules
    assert "osm_link_inference.training" not in sys.modules


@pytest.mark.skipif(
    not all(p.exists() for p in CITY_PAYLOADS.values()),
    reason="PHASE 1b city payloads not built; run scripts/build_graph.py",
)
@pytest.mark.parametrize("city", ["Calgary", "Edmonton"])
def test_real_cities_pass(city: str) -> None:
    """Both real city graphs PASS with default thresholds, and the report validates."""
    payload: dict[str, Any] = json.loads(CITY_PAYLOADS[city].read_text(encoding="utf-8"))
    report = validate_graph(payload, _config())
    assert report["gate"] == "PASS", report["failures"]
    assert report["failures"] == []
    validate(report, "quality_report")
