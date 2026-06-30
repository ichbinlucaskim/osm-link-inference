"""PHASE 1b — ingest pinned .osm.pbf -> primal drive graph -> graph.schema payload.

Pipeline per city:
  1. osmium pre-clip the province extract to the city bbox ONCE (cached under
     gitignored data/interim/), per the perf lesson in docs/pipeline.md — avoids
     re-parsing the whole province per city.
  2. Parse the small clipped extract with pyrosm and build the OSMnx 2.x-compatible
     primal graph (ADR-0001, ADR-0004).
  3. Apply the drive filter: keep only the graph.schema drivable highway classes,
     dropping `service` and anything else outside the enum, logging the drops
     (ADR-0005).
  4. Map to a graph.schema-valid payload (provenance flags per ADR-0006) and
     validate it against the contract.

This is [1b] only — no [1c] validation gate (FAIL logic / quality report) here.
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
import osmnx as ox
from pyrosm import OSM

from osm_link_inference.contracts import validate

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw"
INTERIM_DIR = REPO_ROOT / "data" / "interim"

# Drivable through-road classes (ADR-0005); must stay a subset of the
# graph.schema highway enum. `service` and non-drivable classes are excluded.
DRIVE_CLASSES: frozenset[str] = frozenset(
    {
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "unclassified",
        "residential",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
        "tertiary_link",
    }
)

# Approximate municipal-extent boxes [west, south, east, north]. Refine later.
CITY_BBOXES: dict[str, list[float]] = {
    "Calgary": [-114.31, 50.84, -113.86, 51.21],
    "Edmonton": [-113.71, 53.39, -113.30, 53.71],
}

# Sane upper bound for a single city's drive graph; exceeding it means the bbox
# is wrong (province leaked in) — stop rather than grind.
MAX_NODES = 1_000_000

SCHEMA_VERSION = "1.0.0"


def province_extract_path(cfg: dict[str, Any]) -> Path:
    """Resolve the already-downloaded dated province .osm.pbf."""
    region = str(cfg["region"]).strip()
    snapshot = str(cfg["snapshot_date"]).strip()
    yymmdd = datetime.strptime(snapshot, "%Y-%m-%d").strftime("%y%m%d")
    path = RAW_DIR / f"{region}-{yymmdd}.osm.pbf"
    if not path.exists():
        raise FileNotFoundError(f"Province extract not found: {path}. Run download_data.py first.")
    return path


def osmium_clip(province: Path, bbox: list[float], out: Path) -> Path:
    """Clip the province extract to a bbox with `osmium extract`. Idempotent."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    west, south, east, north = bbox
    cmd = [
        "osmium",
        "extract",
        "-b",
        f"{west},{south},{east},{north}",
        "-o",
        str(out),
        str(province),
    ]
    subprocess.run(cmd, check=True)
    return out


def parse_lanes(raw: Any) -> int | None:
    """Parse an OSM lanes tag to a positive int, or None if absent/unparseable."""
    if raw is None:
        return None
    token = str(raw).strip().split(";")[0].strip()
    if not token or token.lower() == "nan":
        return None
    try:
        value = int(float(token))
    except ValueError:
        return None
    return value if value >= 1 else None


def parse_maxspeed(raw: Any) -> float | None:
    """Parse an OSM maxspeed tag to km/h (handles mph), or None if unusable."""
    if raw is None:
        return None
    token = str(raw).strip().lower().split(";")[0].strip()
    if not token or token == "nan":
        return None
    factor = 1.0
    if "mph" in token:
        factor = 1.60934
        token = token.replace("mph", "").strip()
    else:
        token = token.replace("km/h", "").replace("kmh", "").strip()
    digits = ""
    for ch in token:
        if ch.isdigit() or ch == ".":
            digits += ch
        else:
            break
    if not digits:
        return None
    try:
        value = float(digits) * factor
    except ValueError:
        return None
    return value if value > 0 else None


def parse_oneway(raw: Any) -> bool | None:
    """Parse an OSM oneway tag to a bool, or None if absent/ambiguous."""
    if raw is None:
        return None
    token = str(raw).strip().lower()
    if token in {"yes", "true", "1", "-1"}:
        return True
    if token in {"no", "false", "0"}:
        return False
    return None


def _attr(value: Any) -> dict[str, Any]:
    """Provenance object: observed iff a usable value was parsed (ADR-0006)."""
    return {"value": value, "observed": value is not None}


def filter_to_drive(edges: Any) -> tuple[Any, dict[str, int]]:
    """Keep only drivable-class edges; return (filtered_edges, dropped_counts)."""
    highways = edges["highway"].astype(str)
    keep_mask = highways.isin(DRIVE_CLASSES)
    dropped = highways[~keep_mask].value_counts()
    dropped_counts = {str(cls): int(n) for cls, n in dropped.items()}
    return edges[keep_mask].copy(), dropped_counts


def build_city_graph(
    province: Path, name: str, bbox: list[float], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Build the primal drive graph for one city and return payload + metrics."""
    clipped = osmium_clip(province, bbox, INTERIM_DIR / f"{name.lower()}.osm.pbf")

    osm = OSM(str(clipped))
    nodes, edges = osm.get_network(
        network_type="driving",
        nodes=True,
        extra_attributes=["lanes", "maxspeed", "oneway", "name", "highway"],
    )
    drive_edges, dropped_counts = filter_to_drive(edges)

    multi = osm.to_graph(nodes, drive_edges, graph_type="networkx", osmnx_compatible=True)
    undirected = nx.Graph(multi)
    n_nodes = int(undirected.number_of_nodes())
    if n_nodes > MAX_NODES:
        raise SystemExit(
            f"{name}: drive graph has {n_nodes:,} nodes (> {MAX_NODES:,}); bbox likely wrong."
        )

    payload_nodes = [
        {
            "id": int(node_id),
            "lon": float(data["x"]),
            "lat": float(data["y"]),
            "degree": int(undirected.degree(node_id)),
        }
        for node_id, data in multi.nodes(data=True)
    ]

    # Referential-integrity guarantee (ADR-0012): drop edges whose endpoints are
    # not in the node set (osmium boundary clip leaves dangling endpoints). The
    # node set from the graph is authoritative; dropping keeps a clean interior.
    node_id_set = {n["id"] for n in payload_nodes}

    payload_edges: list[dict[str, Any]] = []
    coverage_hits = {"lanes": 0, "maxspeed": 0, "oneway": 0, "name": 0}
    highway_counts: dict[str, int] = {}
    n_dangling_dropped = 0
    for row in drive_edges.itertuples(index=False):
        length = float(row.length)
        if length <= 0:
            continue
        u, v = int(row.u), int(row.v)
        if u not in node_id_set or v not in node_id_set:
            n_dangling_dropped += 1
            continue
        highway = str(row.highway)
        lanes = parse_lanes(getattr(row, "lanes", None))
        maxspeed = parse_maxspeed(getattr(row, "maxspeed", None))
        oneway = parse_oneway(getattr(row, "oneway", None))
        raw_name = getattr(row, "name", None)
        name_val = None if raw_name is None or str(raw_name).lower() == "nan" else str(raw_name)

        highway_counts[highway] = highway_counts.get(highway, 0) + 1
        coverage_hits["lanes"] += lanes is not None
        coverage_hits["maxspeed"] += maxspeed is not None
        coverage_hits["oneway"] += oneway is not None
        coverage_hits["name"] += name_val is not None

        payload_edges.append(
            {
                "id": f"{int(row.id)}-{u}-{v}",
                "u": u,
                "v": v,
                "highway": highway,
                "length_m": length,
                "lanes": _attr(lanes),
                "maxspeed": _attr(maxspeed),
                "oneway": _attr(oneway),
                "name": name_val,
            }
        )

    n_edges = len(payload_edges)
    n_components = int(nx.number_connected_components(undirected))
    n_orphans = int(nx.number_of_isolates(undirected))

    payload = {
        "schema_version": SCHEMA_VERSION,
        "region": str(cfg["region"]),
        "snapshot_date": str(cfg["snapshot_date"]),
        "expected_md5": str(cfg["expected_md5"]),
        "graph_model": "primal",
        "network_filter": str(cfg.get("network_filter", "drive")),
        "n_nodes": len(payload_nodes),
        "n_edges": n_edges,
        "n_components": n_components,
        "n_orphan_nodes": n_orphans,
        "nodes": payload_nodes,
        "edges": payload_edges,
    }

    degrees = [int(d) for _, d in undirected.degree()]
    mean_degree = round(sum(degrees) / len(degrees), 2) if degrees else 0.0
    simplified = ox.simplify_graph(multi)
    s_degrees = [int(d) for _, d in nx.Graph(simplified).degree()]
    simplified_mean = round(sum(s_degrees) / len(s_degrees), 2) if s_degrees else 0.0

    coverage_pct = {
        attr: round(100.0 * hits / n_edges, 1) if n_edges else 0.0
        for attr, hits in coverage_hits.items()
    }
    metrics = {
        "name": name,
        "n_nodes": payload["n_nodes"],
        "n_edges": n_edges,
        "n_components": n_components,
        "n_orphan_nodes": n_orphans,
        "mean_degree": mean_degree,
        "simplified_mean_degree": simplified_mean,
        "coverage": coverage_pct,
        "highways": sorted(highway_counts.items(), key=lambda kv: kv[1], reverse=True),
        "dropped": dropped_counts,
        "dropped_total": sum(dropped_counts.values()),
        "n_dangling_dropped": n_dangling_dropped,
        "clipped_file": str(clipped),
    }

    validate(payload, "graph")
    return {"payload": payload, "metrics": metrics}


def build_for_cities(cfg: dict[str, Any], cities: dict[str, list[float]]) -> dict[str, Any]:
    """Build drive graphs for the given cities. Returns {city: {payload, metrics}}."""
    province = province_extract_path(cfg)
    return {name: build_city_graph(province, name, bbox, cfg) for name, bbox in cities.items()}
