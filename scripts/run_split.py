#!/usr/bin/env python3
"""PHASE 2a CLI — build spatial-holdout splits for Calgary and Edmonton.

Loads each PHASE 1 graph.schema payload, runs the [2a] spatial holdout, saves the
split.schema-valid payload under gitignored artifacts/, and reports split sizes,
buffer drops, and the PHASE 1b referential-gap (unmapped) edge count.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from osm_link_inference.split.spatial_split import load_split_config, spatial_holdout

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Build and save splits for both cities, printing a size/drop report."""
    config = load_split_config()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for city in CITIES:
        graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
        if not graph_path.exists():
            print(f"{city}: graph payload not found ({graph_path}); run build_graph.py first.")
            return 1
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        split = spatial_holdout(graph, config)

        node_ids = {n["id"] for n in graph["nodes"]}
        unmapped = sum(
            1 for e in graph["edges"] if e["u"] not in node_ids or e["v"] not in node_ids
        )
        s = split["splits"]
        total = len(s["train"]) + len(s["val"]) + len(s["test"])
        out = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
        out.write_text(json.dumps(split), encoding="utf-8")

        print(f"\n===== {city} spatial holdout =====")
        print(
            f"  train={len(s['train']):,}  val={len(s['val']):,}  test={len(s['test']):,}  "
            f"(placed={total:,})"
        )
        print(
            f"  proportions  train={len(s['train']) / total:.3f}  "
            f"val={len(s['val']) / total:.3f}  test={len(s['test']) / total:.3f}"
        )
        buf = split["buffer"]
        print(
            f"  buffer dropped (cross-role/buffer)={buf['n_boundary_edges_dropped']:,}  "
            f"buffer_nodes={buf['n_buffer_nodes']:,}  unmapped(1b gap)={unmapped:,}"
        )
        print(f"  split.schema-valid payload -> {out}")

    print("\nPHASE 2a complete: spatial-holdout splits built and schema-valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
