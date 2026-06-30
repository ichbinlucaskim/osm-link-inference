#!/usr/bin/env python3
"""PHASE 1b CLI — build primal drive graphs for Calgary and Edmonton.

Thin orchestration over osm_link_inference.data.build_graph: builds each city's
graph.schema-valid payload, saves it under gitignored artifacts/, prints freshly
measured drivable-graph metrics, and compares against the old service-included
inventory (read from artifacts/, not hard-coded) to show the service-removal drop.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from osm_link_inference.data.build_graph import CITY_BBOXES, build_for_cities

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "conf" / "data.yaml"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def load_config() -> dict[str, Any]:
    """Load conf/data.yaml."""
    with CONFIG_PATH.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config did not parse to a mapping: {CONFIG_PATH}")
    return cfg


def old_inventory_numbers(city: str, snapshot: str) -> tuple[int | None, float | None]:
    """Read (service-included edge count, simplified mean degree) from the old report.

    Returns (None, None) if the prior inventory report is absent.
    """
    path = ARTIFACTS_DIR / f"data_inventory_{city.lower()}_{snapshot}.txt"
    if not path.exists():
        return None, None
    text = path.read_text(encoding="utf-8")
    edges = re.search(r"drive network : nodes=[\d,]+\s+edges=([\d,]+)", text)
    mean = re.search(r"simplified : min=\d+\s+mean=([\d.]+)", text)
    return (
        int(edges.group(1).replace(",", "")) if edges else None,
        float(mean.group(1)) if mean else None,
    )


def report(city: dict[str, Any], snapshot: str) -> None:
    """Print one city's drivable metrics and the service-removal comparison."""
    m = city["metrics"]
    name = m["name"]
    old_edges, old_simpl_mean = old_inventory_numbers(name, snapshot)

    print(f"\n===== {name} (drive graph, service excluded) =====")
    print(f"  n_nodes={m['n_nodes']:,}  n_edges={m['n_edges']:,}")
    print(f"  referential integrity: dropped {m['n_dangling_dropped']:,} dangling edges (ADR-0012)")
    print(f"  n_components={m['n_components']:,}  n_orphan_nodes={m['n_orphan_nodes']:,}")
    print(f"  mean_degree={m['mean_degree']}  simplified_mean_degree={m['simplified_mean_degree']}")
    cov = m["coverage"]
    print(
        f"  coverage  lanes={cov['lanes']}%  maxspeed={cov['maxspeed']}%  "
        f"oneway={cov['oneway']}%  name={cov['name']}%"
    )
    print(
        "  highway dist: "
        + ", ".join(f"{cls}={n:,}" for cls, n in m["highways"])
    )
    print(f"  dropped (non-drivable) total={m['dropped_total']:,}: {m['dropped']}")

    if old_edges is not None:
        drop_pct = round(100.0 * (old_edges - m["n_edges"]) / old_edges, 1)
        print(
            f"  vs service-included inventory: edges {old_edges:,} -> {m['n_edges']:,} "
            f"({drop_pct}% fewer)"
        )
    if old_simpl_mean is not None:
        print(
            f"  simplified mean degree: {old_simpl_mean} (with service) -> "
            f"{m['simplified_mean_degree']} (drive); literature ~3-4"
        )


def main() -> int:
    """Build both cities, validate, save payloads, and print the comparison report."""
    cfg = load_config()
    snapshot = str(cfg["snapshot_date"])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results = build_for_cities(cfg, CITY_BBOXES)
    for name, city in results.items():
        out = ARTIFACTS_DIR / f"graph_{name.lower()}_{snapshot}.json"
        out.write_text(json.dumps(city["payload"]), encoding="utf-8")
        report(city, snapshot)
        print(f"  graph.schema-valid payload saved -> {out}")

    print("\nDrivable graphs built and schema-valid; new baselines measured above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
