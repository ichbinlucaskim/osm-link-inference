#!/usr/bin/env python3
"""PHASE 2c CLI — populate negatives[] on the [2a]+[2b] splits.

Loads each saved split payload and its graph, samples negatives (ADR-0011),
writes the updated split.schema-valid payload back, and reports easy/hard counts
and the realized ratio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import load_split_config, project_coords


def _distance_summary(graph: dict[str, Any], split: dict[str, Any]) -> str:
    """Pos vs neg endpoint-distance medians/means — the ADR-0021 overlap check."""
    nodes = graph["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    lons = np.array([n["lon"] for n in nodes], dtype=float)
    lats = np.array([n["lat"] for n in nodes], dtype=float)
    ba = split["block_assignment"]
    coords = project_coords(lons, float(ba["lat0"]), float(ba["lon0"]), lats)
    emap = {e["id"]: e for e in graph["edges"]}

    def dist(u: object, v: object) -> float:
        return float(np.hypot(*(coords[idx[u]] - coords[idx[v]])))

    pos = np.array([dist(emap[e]["u"], emap[e]["v"]) for e in split["supervision_edges"]])
    neg = np.array([dist(n["u"], n["v"]) for n in split["negatives"]])
    return (
        f"  endpoint distance m — POS median={np.median(pos):.1f} mean={pos.mean():.1f} | "
        f"NEG median={np.median(neg):.1f} mean={neg.mean():.1f}\n"
        f"  (matched: NEG median should be close to POS median; overlap = distance no "
        f"longer separates)"
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Run [2c] for both cities, saving updated splits and printing counts."""
    config = load_split_config()
    for city in CITIES:
        graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
        split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
        if not graph_path.exists() or not split_path.exists():
            print(f"{city}: graph or split not found; run build_graph/run_split/run_message_split.")
            return 1
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        updated = sample_negatives(split, graph, config)
        split_path.write_text(json.dumps(updated), encoding="utf-8")

        neg = updated["negatives"]
        hard = sum(1 for n in neg if n["hard"])
        n_sup = len(updated["supervision_edges"])
        mode = config.get("neg_mode", "random")
        print(f"\n===== {city} negative sampling (neg_mode={mode}) =====")
        print(
            f"  negatives={len(neg):,}  proximate(hard)={hard:,}  far={len(neg) - hard:,}  "
            f"realized_ratio={len(neg) / n_sup:.3f} (supervision={n_sup:,})"
        )
        print(_distance_summary(graph, updated))
        print(f"  updated split -> {split_path}")

    print("\nPHASE 2c complete: negatives sampled, spatially confined, schema-valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
