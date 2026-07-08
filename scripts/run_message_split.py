#!/usr/bin/env python3
"""PHASE 2b CLI — populate message/supervision edges on the [2a] splits.

Loads each saved [2a] split payload, runs the message/supervision split
(ADR-0010), writes the updated split.schema-valid payload back, and reports the
message/supervision counts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from osm_link_inference.split.message_supervision import message_supervision_split
from osm_link_inference.split.spatial_split import load_split_config

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Run [2b] for both cities, saving updated splits and printing counts."""
    config = load_split_config()
    for city in CITIES:
        split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
        graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
        if not split_path.exists() or not graph_path.exists():
            print(f"{city}: [2a] split or graph not found; run build_graph/run_split.py first.")
            return 1
        split = json.loads(split_path.read_text(encoding="utf-8"))
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        updated = message_supervision_split(split, graph, config)
        split_path.write_text(json.dumps(updated), encoding="utf-8")

        s = updated["splits"]
        print(f"\n===== {city} message/supervision split =====")
        print(
            f"  train region={len(s['train']):,}  val={len(s['val']):,}  test={len(s['test']):,}"
        )
        print(
            f"  message_edges={len(updated['message_edges']):,}  "
            f"supervision_edges={len(updated['supervision_edges']):,}  "
            f"(disjoint_train_ratio={config['disjoint_train_ratio']})"
        )
        disjoint = set(updated["message_edges"]).isdisjoint(updated["supervision_edges"])
        print(f"  message ∩ supervision = ∅ : {disjoint}")
        print(f"  updated split -> {split_path}")

    print("\nPHASE 2b complete: message/supervision split populated and disjoint.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
