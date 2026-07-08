#!/usr/bin/env python3
"""PHASE 4 CLI — convert PHASE-3 features (.npz) + graph/split JSON to a PyG `Data` .pt.

Unblocked by torch>=2.6 (ADR-0007). The `.pt` is a derived, gitignored cache; JSON /
`.npz` remain the source of truth. `edge_index` is the message graph only (the
model-level leakage firewall, ADR-0016/0018 — asserted in build_pyg_data). No model,
no training here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from osm_link_inference.model.data import pyg_data_from_artifacts

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
CITIES = ("calgary", "edmonton")
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Build and save a PyG Data .pt for each city; print shapes."""
    for city in CITIES:
        graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
        split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
        npz_path = ARTIFACTS_DIR / f"features_{city}_{SNAPSHOT}.npz"
        if not all(p.exists() for p in (graph_path, split_path, npz_path)):
            print(f"{city}: missing graph/split/features artifacts; run PHASE 1-3 first.")
            return 1
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        npz = np.load(npz_path)
        data = pyg_data_from_artifacts(graph, split, npz)

        out = ARTIFACTS_DIR / f"pyg_{city}_{SNAPSHOT}.pt"
        torch.save(data, out)
        print(f"\n===== {city} PyG Data =====")
        print(f"  x={list(data.x.shape)}  edge_index(message)={list(data.edge_index.shape)}  "
              f"edge_attr={list(data.edge_attr.shape)}")
        print(f"  edge_label_index(candidates)={list(data.edge_label_index.shape)}  "
              f"pair_features={list(data.pair_features.shape)}  "
              f"positives={int(data.edge_label.sum())}")
        print(f"  saved -> {out.name} (gitignored cache; load with weights_only=False)")

    print("\nPHASE 4 data prep complete: message-graph-only PyG Data cached (firewall asserted).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
