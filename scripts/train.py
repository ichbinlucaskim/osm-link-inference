#!/usr/bin/env python3
"""PHASE 4 CLI — train the link-prediction model on a city (ADR-0018/0019).

Requires the [ml] extra + pyg-lib (LinkNeighborLoader neighbor sampling). Loads the
clean PHASE-2/3 artifacts (message-graph edge_index, role-separated candidates, pair
features), trains with streaming step/epoch logs, saves the best checkpoint, and emits
prediction.schema-valid test predictions — all to gitignored artifacts/.

    python scripts/train.py --city calgary            # or edmonton
    python scripts/train.py --city calgary --device cpu

This is a long-running job on the full graph; the streaming logs show live progress.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from osm_link_inference.contracts import validate
from osm_link_inference.model.gnn import build_model
from osm_link_inference.training import load_training_data, predict, train

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Train one city; save checkpoint + prediction.schema-valid test predictions."""
    ap = argparse.ArgumentParser(description="PHASE 4 link-prediction training")
    ap.add_argument("--city", required=True, choices=["calgary", "edmonton"])
    ap.add_argument("--device", default="cpu", help="cpu (default); cuda/mps if available")
    args = ap.parse_args()
    city = args.city

    model_cfg = yaml.safe_load((REPO_ROOT / "conf" / "model.yaml").read_text())
    train_cfg = yaml.safe_load((REPO_ROOT / "conf" / "train.yaml").read_text())

    graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
    split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
    npz_path = ARTIFACTS_DIR / f"features_{city}_{SNAPSHOT}.npz"
    if not all(p.exists() for p in (graph_path, split_path, npz_path)):
        print(f"{city}: missing graph/split/features artifacts; run PHASE 1-3 scripts first.")
        return 1

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    td = load_training_data(graph, split, npz)

    ckpt_name = f"checkpoint_{city}.pt"  # per-city — two cities never overwrite (ADR-0026)
    model = build_model(model_cfg, in_dim=td.in_dim, pair_dim=td.pair_dim)
    summary = train(td, model, train_cfg, device=args.device, out_dir=ARTIFACTS_DIR,
                    checkpoint_name=ckpt_name)

    # Emit prediction.schema-valid test predictions.
    predictions = predict(td, model, train_cfg, device=args.device)
    payload = {
        "schema_version": "1.0.0",
        "region": city,
        "snapshot_date": SNAPSHOT,
        "model_id": f"sage_hadamard_v1_{city}",
        "checkpoint": f"artifacts/{ckpt_name}",
        "edge_candidates": predictions,
        "attribute": None,
    }
    validate(payload, "prediction")
    pred_path = ARTIFACTS_DIR / f"predictions_{city}_{SNAPSHOT}.json"
    pred_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[done] best epoch {summary['best_epoch']} val_AP {summary['best_val_ap']:.4f} | "
          f"predictions ({len(predictions):,}) -> {pred_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
