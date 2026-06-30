#!/usr/bin/env python3
"""Per-city data inventory for the drive network (pre-PHASE-1 inspection tool).

City-first by design: we only care about Calgary and Edmonton, so we NEVER build
a province-wide graph (that path exhausts memory and stalls in simplify). For
each city we clip the .osm.pbf to the city bbox FIRST with pyrosm's bounding_box
filter — a cheap spatial pre-filter applied during parse that bounds memory to
the city subset — and only then build the primal drive graph (OSMnx 2.x; see
ADR-0001 / ADR-0004) on that small subset.

Per city it reports node/edge counts, attribute coverage for our inference
targets (highway, lanes, maxspeed, oneway, name), highway-class distribution,
degree statistics (sanity-checked against the ~3-4 mean expected for primal road
networks), and connectivity (component count + orphan nodes) for the future
PHASE 1c validation gate.

Writes a human-readable report per city to artifacts/ (gitignored) and prints a
combined summary. Inspection only — no graph.schema, no PHASE 1 module logic.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import osmnx as ox
import yaml
from pyrosm import OSM

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "conf" / "data.yaml"
RAW_DIR = REPO_ROOT / "data" / "raw"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

NETWORK_TYPE = "driving"
EXTRA_ATTRS = ["lanes", "maxspeed", "oneway", "name", "highway"]
TARGET_ATTRS = ["highway", "lanes", "maxspeed", "oneway", "name"]

# Memory guard: a correctly-clipped single city is well under this. Exceeding it
# means the bbox is wrong (province leaked in) — stop rather than grind.
MAX_NODES = 500_000

# Approximate municipal-extent boxes [west, south, east, north]. Hardcoded and
# approximate; refine later if a city's true boundary matters.
CITY_BBOXES: dict[str, list[float]] = {
    "Calgary": [-114.31, 50.84, -113.86, 51.21],
    "Edmonton": [-113.71, 53.39, -113.30, 53.71],
}


def load_config() -> dict[str, Any]:
    """Load conf/data.yaml."""
    with CONFIG_PATH.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config did not parse to a mapping: {CONFIG_PATH}")
    return cfg


def extract_path(cfg: dict[str, Any]) -> Path:
    """Resolve the already-downloaded dated .osm.pbf path; fail loud if absent."""
    region = str(cfg["region"]).strip()
    snapshot = str(cfg["snapshot_date"]).strip()
    yymmdd = datetime.strptime(snapshot, "%Y-%m-%d").strftime("%y%m%d")
    path = RAW_DIR / f"{region}-{yymmdd}.osm.pbf"
    if not path.exists():
        raise SystemExit(f"Extract not found: {path}. Run scripts/download_data.py first.")
    return path


def clip_city_network(fp: Path, bbox: list[float]) -> tuple[Any, Any, Any]:
    """Clip the pbf to a city bbox and parse the drive network.

    pyrosm's bounding_box applies the spatial filter during parse, so only the
    city subset is materialised — one city at a time, never the province.
    Returns (osm, nodes_gdf, edges_gdf).
    """
    osm = OSM(str(fp), bounding_box=bbox)
    nodes, edges = osm.get_network(
        network_type=NETWORK_TYPE, nodes=True, extra_attributes=EXTRA_ATTRS
    )
    return osm, nodes, edges


def coverage_pct(edges: Any, column: str) -> float:
    """Percent of edges carrying a non-null value for `column`."""
    total = int(len(edges))
    if total == 0 or column not in edges.columns:
        return 0.0
    non_null = int(edges[column].notna().sum())
    return round(100.0 * non_null / total, 1)


def highway_distribution(edges: Any) -> list[tuple[str, int]]:
    """Count of edges per highway class, descending."""
    if "highway" not in edges.columns:
        return []
    counts = edges["highway"].astype(str).value_counts()
    return [(str(cls), int(n)) for cls, n in counts.items()]


def degree_stats(graph: Any) -> tuple[int, float, int]:
    """(min, mean, max) node degree of an undirected graph."""
    degrees = [int(d) for _, d in graph.degree()]
    if not degrees:
        return (0, 0.0, 0)
    return (min(degrees), round(sum(degrees) / len(degrees), 2), max(degrees))


def connectivity(graph: Any) -> tuple[int, int]:
    """(connected component count, isolated/orphan node count) for undirected graph."""
    return int(nx.number_connected_components(graph)), int(nx.number_of_isolates(graph))


def inventory_city(name: str, fp: Path, bbox: list[float]) -> dict[str, Any]:
    """Run the full city-scoped inventory and return its metrics."""
    started = time.time()
    osm, nodes, edges = clip_city_network(fp, bbox)
    node_count = int(len(nodes))
    edge_count = int(len(edges))

    if node_count > MAX_NODES:
        raise SystemExit(
            f"{name}: clipped subset has {node_count:,} nodes (> {MAX_NODES:,}). "
            "The bbox is likely wrong — stopping instead of grinding."
        )

    # Build the OSMnx 2.x-compatible primal graph on the small city subset only,
    # then simplify so degree reflects true intersections (not geometry vertices).
    multi = osm.to_graph(nodes, edges, graph_type="networkx", osmnx_compatible=True)
    simplified = ox.simplify_graph(multi)

    undirected_raw = nx.Graph(multi)
    undirected_simpl = nx.Graph(simplified)
    n_components, n_orphans = connectivity(undirected_raw)

    return {
        "name": name,
        "bbox": bbox,
        "node_count": node_count,
        "edge_count": edge_count,
        "graph_nodes": int(multi.number_of_nodes()),
        "graph_edges": int(multi.number_of_edges()),
        "simplified_nodes": int(simplified.number_of_nodes()),
        "simplified_edges": int(simplified.number_of_edges()),
        "coverage": {attr: coverage_pct(edges, attr) for attr in TARGET_ATTRS},
        "highways": highway_distribution(edges),
        "degree_raw": degree_stats(undirected_raw),
        "degree_simplified": degree_stats(undirected_simpl),
        "components": n_components,
        "orphans": n_orphans,
        "elapsed_s": round(time.time() - started, 1),
    }


def format_report(cfg: dict[str, Any], fp: Path, city: dict[str, Any]) -> str:
    """Build a per-city human-readable report."""
    lines: list[str] = []
    lines.append(f"OSM data inventory — {city['name']} drive network")
    lines.append("© OpenStreetMap contributors, ODbL — https://www.openstreetmap.org/copyright")
    lines.append(f"Snapshot: {cfg['snapshot_date']}  (extract: {fp.name})")
    lines.append(f"Network: {NETWORK_TYPE}   bbox [W,S,E,N]: {city['bbox']}")
    lines.append(f"Inventory time: {city['elapsed_s']}s")
    lines.append("")
    lines.append("== Node / edge counts ==")
    lines.append(f"  drive network : nodes={city['node_count']:,}  edges={city['edge_count']:,}")
    lines.append(
        f"  primal graph  : nodes={city['graph_nodes']:,}  edges={city['graph_edges']:,}"
    )
    lines.append(
        f"  simplified    : nodes={city['simplified_nodes']:,}  "
        f"edges={city['simplified_edges']:,}  (intersections only)"
    )
    lines.append("")
    lines.append("== Attribute coverage on edges (% non-null — inference targets) ==")
    for attr in TARGET_ATTRS:
        lines.append(f"  {attr:<9}: {city['coverage'][attr]:5.1f}%")
    lines.append("")
    lines.append("== highway class distribution ==")
    for cls, n in city["highways"]:
        lines.append(f"  {cls:<24}: {n:,}")
    lines.append("")
    lines.append("== Degree distribution (primal) ==")
    r_min, r_mean, r_max = city["degree_raw"]
    s_min, s_mean, s_max = city["degree_simplified"]
    lines.append(f"  raw        : min={r_min}  mean={r_mean}  max={r_max}")
    lines.append(f"  simplified : min={s_min}  mean={s_mean}  max={s_max}")
    lines.append("  (simplified mean ~3-4 expected for primal road networks)")
    lines.append("")
    lines.append("== Connectivity (PHASE 1c gate inputs) ==")
    lines.append(f"  connected components    : {city['components']:,}")
    lines.append(f"  isolated (orphan) nodes : {city['orphans']:,}")
    return "\n".join(lines)


def print_summary(cities: list[dict[str, Any]]) -> None:
    """Print a concise combined two-city summary to stdout."""
    print("\n========== COMBINED INVENTORY SUMMARY ==========")
    for city in cities:
        cov = city["coverage"]
        s_min, s_mean, s_max = city["degree_simplified"]
        print(
            f"\n{city['name']}  ({city['elapsed_s']}s)\n"
            f"  nodes={city['node_count']:,}  edges={city['edge_count']:,}  "
            f"(simplified: {city['simplified_nodes']:,} nodes / "
            f"{city['simplified_edges']:,} edges)\n"
            f"  coverage  highway={cov['highway']}%  lanes={cov['lanes']}%  "
            f"maxspeed={cov['maxspeed']}%  oneway={cov['oneway']}%  name={cov['name']}%\n"
            f"  degree (simplified)  min={s_min}  mean={s_mean}  max={s_max}\n"
            f"  components={city['components']:,}  orphans={city['orphans']:,}\n"
            f"  top highway classes: "
            + ", ".join(f"{cls}={n:,}" for cls, n in city["highways"][:5])
        )


def main() -> int:
    """Run the city-first inventory for Calgary and Edmonton."""
    cfg = load_config()
    fp = extract_path(cfg)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for name, bbox in CITY_BBOXES.items():
        print(f"[{name}] clipping pbf to bbox {bbox} and building drive graph...")
        city = inventory_city(name, fp, bbox)
        report = format_report(cfg, fp, city)
        out = ARTIFACTS_DIR / f"data_inventory_{name.lower()}_{cfg['snapshot_date']}.txt"
        out.write_text(report + "\n", encoding="utf-8")
        print(f"[{name}] done in {city['elapsed_s']}s -> {out}")
        results.append(city)

    print_summary(results)
    print("\nReady to design graph.schema from observed structure.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
