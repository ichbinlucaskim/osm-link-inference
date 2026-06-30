"""PHASE 1c — deterministic validation gate over a built primal drive graph.

Consumes a graph.schema-valid payload (PHASE 1b), measures structure, runs a set
of deterministic checks (each recording threshold + actual + passed), and emits a
quality_report.schema-valid report with a PASS/FAIL gate decision.

Deterministic only: this is rules, not ML (ML-boundary design). It imports
nothing from model/training and has zero torch dependency. Thresholds come from
config (conf/gate.yaml), never magic numbers; each default's origin is documented
there and in ADR-0008.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from osm_link_inference.contracts import ContractError, validate

REPO_ROOT = Path(__file__).resolve().parents[3]
GATE_CONFIG_PATH = REPO_ROOT / "conf" / "gate.yaml"
DATA_CONFIG_PATH = REPO_ROOT / "conf" / "data.yaml"

QualityReport = dict[str, Any]

REPORT_SCHEMA_VERSION = "1.0.0"
_COVERAGE_KEYS = ("lanes", "maxspeed", "oneway", "name", "highway")


def load_gate_config(
    gate_path: Path = GATE_CONFIG_PATH, data_path: Path = DATA_CONFIG_PATH
) -> dict[str, Any]:
    """Load gate thresholds (conf/gate.yaml) merged with region/snapshot metadata.

    region/snapshot_date come from conf/data.yaml so the report metadata is always
    valid even when the graph payload itself is malformed.
    """
    with gate_path.open(encoding="utf-8") as fh:
        gate_cfg = yaml.safe_load(fh)
    with data_path.open(encoding="utf-8") as fh:
        data_cfg = yaml.safe_load(fh)
    if not isinstance(gate_cfg, dict) or not isinstance(data_cfg, dict):
        raise SystemExit("Gate or data config did not parse to a mapping.")
    merged = dict(gate_cfg)
    merged["region"] = data_cfg.get("region", "")
    merged["snapshot_date"] = data_cfg.get("snapshot_date", "")
    return merged


def _check(name: str, threshold: float, actual: float, passed: bool) -> dict[str, Any]:
    """One auditable check entry."""
    return {"name": name, "threshold": threshold, "actual": actual, "passed": passed}


def compute_mean_degree(nodes: list[dict[str, Any]]) -> float:
    """Mean of node degrees (raw primal graph)."""
    if not nodes:
        return 0.0
    return round(sum(int(n["degree"]) for n in nodes) / len(nodes), 3)


def count_dangling_edges(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> int:
    """Edges with an endpoint not in the node set (referential integrity, ADR-0012).

    JSON Schema cannot express this cross-reference, so the gate enforces it.
    """
    node_id_set = {n["id"] for n in nodes}
    return sum(1 for e in edges if e["u"] not in node_id_set or e["v"] not in node_id_set)


def compute_coverage(edges: list[dict[str, Any]]) -> dict[str, float]:
    """Per-attribute edge coverage as a percentage (0-100)."""
    n = len(edges)
    if n == 0:
        return {key: 0.0 for key in _COVERAGE_KEYS}
    observed = {
        attr: sum(1 for e in edges if e[attr]["observed"])
        for attr in ("lanes", "maxspeed", "oneway")
    }
    name_hits = sum(1 for e in edges if e.get("name") is not None)
    highway_hits = sum(1 for e in edges if e.get("highway"))
    return {
        "lanes": round(100.0 * observed["lanes"] / n, 1),
        "maxspeed": round(100.0 * observed["maxspeed"] / n, 1),
        "oneway": round(100.0 * observed["oneway"] / n, 1),
        "name": round(100.0 * name_hits / n, 1),
        "highway": round(100.0 * highway_hits / n, 1),
    }


def validate_graph(payload: dict[str, Any], config: dict[str, Any]) -> QualityReport:
    """Run the deterministic gate and return a quality_report.schema-valid report.

    A schema-invalid payload hard-FAILs and short-circuits (it cannot be
    meaningfully measured). Otherwise every check is recorded and the gate PASSes
    only if all checks pass.
    """
    checks: list[dict[str, Any]] = []

    try:
        validate(payload, "graph")
        schema_ok = True
    except ContractError:
        schema_ok = False
    checks.append(_check("schema_valid", 1, 1 if schema_ok else 0, schema_ok))

    if not schema_ok:
        return _assemble_report(config, 0, 0, 0, 0, 0.0, dict.fromkeys(_COVERAGE_KEYS, 0.0), checks)

    nodes = payload.get("nodes") or []
    edges = payload.get("edges") or []
    n_nodes = int(payload.get("n_nodes", len(nodes)))
    n_edges = int(payload.get("n_edges", len(edges)))
    n_components = int(payload.get("n_components", 0))
    n_orphans = int(payload.get("n_orphan_nodes", 0))
    mean_degree = compute_mean_degree(nodes)
    coverage = compute_coverage(edges)

    orphan_fraction = round(n_orphans / n_nodes, 5) if n_nodes else 0.0
    edge_node_ratio = round(n_edges / n_nodes, 3) if n_nodes else 0.0
    n_dangling = count_dangling_edges(nodes, edges)

    checks.append(
        _check("referential_integrity", config["max_dangling_edges"], n_dangling,
               n_dangling <= config["max_dangling_edges"])
    )
    checks.append(
        _check("connectivity_components", config["max_components"], n_components,
               n_components <= config["max_components"])
    )
    checks.append(
        _check("orphan_fraction", config["max_orphan_fraction"], orphan_fraction,
               orphan_fraction <= config["max_orphan_fraction"])
    )
    checks.append(
        _check("highway_coverage", config["min_highway_coverage_pct"], coverage["highway"],
               coverage["highway"] >= config["min_highway_coverage_pct"])
    )
    checks.append(
        _check("lanes_coverage_floor", config["min_lanes_coverage_pct"], coverage["lanes"],
               coverage["lanes"] >= config["min_lanes_coverage_pct"])
    )
    checks.append(
        _check("maxspeed_coverage_floor", config["min_maxspeed_coverage_pct"], coverage["maxspeed"],
               coverage["maxspeed"] >= config["min_maxspeed_coverage_pct"])
    )
    checks.append(
        _check("oneway_coverage_floor", config["min_oneway_coverage_pct"], coverage["oneway"],
               coverage["oneway"] >= config["min_oneway_coverage_pct"])
    )
    checks.append(
        _check("mean_degree_min", config["min_mean_degree"], mean_degree,
               mean_degree >= config["min_mean_degree"])
    )
    checks.append(
        _check("mean_degree_max", config["max_mean_degree"], mean_degree,
               mean_degree <= config["max_mean_degree"])
    )
    checks.append(
        _check("edge_node_ratio_min", config["min_edge_node_ratio"], edge_node_ratio,
               edge_node_ratio >= config["min_edge_node_ratio"])
    )
    checks.append(
        _check("edge_node_ratio_max", config["max_edge_node_ratio"], edge_node_ratio,
               edge_node_ratio <= config["max_edge_node_ratio"])
    )

    return _assemble_report(
        config, n_nodes, n_edges, n_components, n_orphans, mean_degree, coverage, checks
    )


def _assemble_report(
    config: dict[str, Any],
    n_nodes: int,
    n_edges: int,
    n_components: int,
    n_orphans: int,
    mean_degree: float,
    coverage: dict[str, float],
    checks: list[dict[str, Any]],
) -> QualityReport:
    """Build, validate (against quality_report.schema), and return the report."""
    failures = [c["name"] for c in checks if not c["passed"]]
    report: QualityReport = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "region": str(config.get("region", "")),
        "snapshot_date": str(config.get("snapshot_date", "")),
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_components": n_components,
        "n_orphan_nodes": n_orphans,
        "mean_degree": mean_degree,
        "coverage": coverage,
        "checks": checks,
        "gate": "PASS" if not failures else "FAIL",
        "failures": failures,
    }
    validate(report, "quality_report")
    return report
