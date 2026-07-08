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

from osm_link_inference.split.negative_sampling import sample_negatives
from osm_link_inference.split.spatial_split import load_split_config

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
        print(f"\n===== {city} negative sampling =====")
        print(
            f"  negatives={len(neg):,}  easy={len(neg) - hard:,}  hard={hard:,}  "
            f"realized_ratio={len(neg) / n_sup:.3f} (supervision={n_sup:,})"
        )
        print(
            f"  neg_ratio={updated['neg_ratio']}  "
            f"hard_negative_share={updated['hard_negative_share']}"
        )
        print(f"  updated split -> {split_path}")

    print("\nPHASE 2c complete: negatives sampled, spatially confined, schema-valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
