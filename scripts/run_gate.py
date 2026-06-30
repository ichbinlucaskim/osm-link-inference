#!/usr/bin/env python3
"""PHASE 1c CLI — run the validation gate on built city graph payloads.

Loads each PHASE 1b graph.schema payload from artifacts/, runs the deterministic
gate, prints the full auditable checks (threshold vs actual) and the PASS/FAIL
decision, and always writes the quality_report. On any FAIL it exits non-zero so
the pipeline halts before any downstream phase runs on a bad graph
("FAIL -> stop + emit report").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from osm_link_inference.data.validation_gate import load_gate_config, validate_graph

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")


def print_report(city: str, report: dict[str, Any]) -> None:
    """Print one city's gate decision and full auditable checks."""
    print(f"\n===== {city} — gate {report['gate']} =====")
    print(
        f"  n_nodes={report['n_nodes']:,}  n_edges={report['n_edges']:,}  "
        f"n_components={report['n_components']}  orphans={report['n_orphan_nodes']}  "
        f"mean_degree={report['mean_degree']}"
    )
    cov = report["coverage"]
    print(
        f"  coverage  highway={cov['highway']}%  lanes={cov['lanes']}%  "
        f"maxspeed={cov['maxspeed']}%  oneway={cov['oneway']}%  name={cov['name']}%"
    )
    print("  checks (threshold vs actual):")
    for c in report["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"    [{mark}] {c['name']:<24} threshold={c['threshold']}  actual={c['actual']}")
    if report["failures"]:
        print(f"  failures: {report['failures']}")


def main() -> int:
    """Run the gate for both cities; exit non-zero if any FAILs."""
    config = load_gate_config()
    snapshot = str(config["snapshot_date"])
    any_fail = False

    for city in CITIES:
        payload_path = ARTIFACTS_DIR / f"graph_{city}_{snapshot}.json"
        if not payload_path.exists():
            print(f"{city}: payload not found ({payload_path}); run scripts/build_graph.py first.")
            any_fail = True
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        report = validate_graph(payload, config)

        out = ARTIFACTS_DIR / f"quality_report_{city}_{snapshot}.json"
        out.write_text(json.dumps(report), encoding="utf-8")
        print_report(city, report)
        print(f"  report -> {out}")
        any_fail = any_fail or report["gate"] == "FAIL"

    if any_fail:
        print("\nGate FAILED — pipeline halts before downstream phases.")
        return 1
    print("\nGate PASSED for all cities — PHASE 1 complete; ready for PHASE 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
