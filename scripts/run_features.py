#!/usr/bin/env python3
"""PHASE 3 CLI — extract features from each city's graph + [2a/2b/2c] split.

Emits the features.schema-valid JSON (source of truth, ADR-0007) and a torch-free
`.npz` cache of the dense matrices + fitted scaler (the PyG `.pt` conversion is
deferred to PHASE 4 after the torch>=2.6 upgrade, ADR-0007). Reports feature dims.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from osm_link_inference.features import extract_features

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Run PHASE 3 for both cities, saving features JSON + .npz and printing dims."""
    config = yaml.safe_load((REPO_ROOT / "conf" / "features.yaml").read_text())
    for city in CITIES:
        graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
        split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
        if not graph_path.exists() or not split_path.exists():
            print(f"{city}: graph or split not found; run the PHASE 1-2 scripts first.")
            return 1
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        result = extract_features(graph, split, config)  # validates internally

        out_json = ARTIFACTS_DIR / f"features_{city}_{SNAPSHOT}.json"
        out_json.write_text(json.dumps(result.payload), encoding="utf-8")
        npz_path = ARTIFACTS_DIR / f"features_{city}_{SNAPSHOT}.npz"
        np.savez_compressed(
            npz_path,
            node_features=result.node_features,
            edge_features=result.edge_features,
            pair_features=result.pair_features,
            pair_index=result.pair_index,
            pair_label=result.pair_label,
            **{f"scaler_{k}": v for k, v in result.scaler.items()},
        )

        p = result.payload
        print(f"\n===== {city} features =====")
        print(f"  node_features {result.node_features.shape}  "
              f"edge_features {result.edge_features.shape}  "
              f"pair_features {result.pair_features.shape}")
        print(f"  structural={[f['name'] for f in p['structural_features']]}")
        print(f"  positives={int(result.pair_label.sum()):,}  "
              f"negatives={int((result.pair_label == 0).sum()):,}")
        print(f"  json -> {out_json.name}   cache -> {npz_path.name}")

    print("\nPHASE 3 complete: features extracted (message-graph structural, "
          "fit-on-train), schema-valid; .npz cache (PyG .pt deferred to PHASE 4).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
