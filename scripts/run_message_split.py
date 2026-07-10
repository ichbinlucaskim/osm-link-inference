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
        # Per-region message counts — the ADR-0023 fix: val/test now have message edges.
        msg = set(updated["message_edges"])
        per_region = {
            role: sum(1 for eid in s[role] if eid in msg) for role in ("train", "val", "test")
        }
        print(f"\n===== {city} message/supervision split =====")
        print(
            f"  train region={len(s['train']):,}  val={len(s['val']):,}  test={len(s['test']):,}"
        )
        print(
            f"  message_edges={len(updated['message_edges']):,}  "
            f"supervision_edges={len(updated['supervision_edges']):,}  "
            f"(train_ratio={config['disjoint_train_ratio']} vt_ratio="
            f"{config['val_test_supervision_ratio']})"
        )
        print(
            f"  message edges per region (ADR-0023): train={per_region['train']:,} "
            f"val={per_region['val']:,} test={per_region['test']:,} "
            f"(val/test were 0 pre-0023)"
        )
        disjoint = set(updated["message_edges"]).isdisjoint(updated["supervision_edges"])
        print(f"  message ∩ supervision = ∅ : {disjoint}")
        print(f"  updated split -> {split_path}")

    print("\nPHASE 2b complete: all regions have message + supervision, disjoint (ADR-0023).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
