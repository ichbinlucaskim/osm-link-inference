"""Fast unit tests for PHASE 1b pure logic (parsers, provenance, class set).

The full city build is an integration step (osmium + pyrosm, minutes) and is not
run here; these cover the deterministic helpers and guard against schema drift.
"""

from __future__ import annotations

import json
from pathlib import Path

from osm_link_inference.data.build_graph import (
    DRIVE_CLASSES,
    _attr,
    parse_lanes,
    parse_maxspeed,
    parse_oneway,
)

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "graph.schema.json"


def test_drive_classes_match_schema_enum() -> None:
    """DRIVE_CLASSES must equal the graph.schema highway enum (no drift, ADR-0005)."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    enum = set(schema["$defs"]["edge"]["properties"]["highway"]["enum"])
    assert set(DRIVE_CLASSES) == enum
    assert "service" not in DRIVE_CLASSES


def test_parse_lanes() -> None:
    assert parse_lanes("2") == 2
    assert parse_lanes("3;2") == 3
    assert parse_lanes(None) is None
    assert parse_lanes("nan") is None
    assert parse_lanes("0") is None
    assert parse_lanes("oneway") is None


def test_parse_maxspeed_kmh_and_mph() -> None:
    assert parse_maxspeed("50") == 50.0
    assert parse_maxspeed("60 km/h") == 60.0
    assert round(parse_maxspeed("30 mph") or 0.0, 1) == 48.3
    assert parse_maxspeed(None) is None
    assert parse_maxspeed("RU:urban") is None
    assert parse_maxspeed("0") is None


def test_parse_oneway() -> None:
    assert parse_oneway("yes") is True
    assert parse_oneway("-1") is True
    assert parse_oneway("no") is False
    assert parse_oneway(None) is None
    assert parse_oneway("reversible") is None


def test_attr_provenance() -> None:
    """observed iff a value is present (ADR-0006)."""
    assert _attr(2) == {"value": 2, "observed": True}
    assert _attr(None) == {"value": None, "observed": False}
