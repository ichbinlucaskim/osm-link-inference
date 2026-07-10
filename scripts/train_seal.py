#!/usr/bin/env python3
"""SEAL/DRNL CLI (ADR-0024/0025) — train the proposed method on a city.

Requires the [ml] extra (torch/PyG). Pipeline per city: load the clean PHASE-2/3
artifacts -> build the message-graph CSR -> extract every candidate's DRNL-labeled
enclosing subgraph ONCE (throughput-logged, budget-guarded — a projected-too-slow
extraction ABORTS with advice instead of grinding) -> train the subgraph GNN with the
same streaming step/epoch logs as scripts/train.py -> save checkpoint_seal_{city}.pt +
prediction.schema-valid test predictions. All outputs to gitignored artifacts/.

    python scripts/train_seal.py --city calgary            # or edmonton
    python scripts/train_seal.py --city calgary --device cpu

This is a long-running job on the full graph; extraction progress ([extract:...] lines
with cand/s) then training progress (epoch/step lines) stream live.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from osm_link_inference.contracts import validate
from osm_link_inference.model.seal import (
    build_csr,
    build_seal_model,
    extract_candidates,
    seal_scores,
)
from osm_link_inference.training import load_training_data
from osm_link_inference.training.seal_trainer import train_seal

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Train SEAL on one city; save checkpoint + schema-valid test predictions."""
    ap = argparse.ArgumentParser(description="SEAL/DRNL proposed-method training (ADR-0024)")
    ap.add_argument("--city", required=True, choices=["calgary", "edmonton"])
    ap.add_argument("--device", default="cpu", help="cpu (default); cuda/mps if available")
    args = ap.parse_args()
    city = args.city

    seal_cfg = yaml.safe_load((REPO_ROOT / "conf" / "seal.yaml").read_text())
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

    # Message-graph CSR (built once) — the ONLY connectivity extraction ever sees.
    adj = build_csr(td.data.edge_index, int(td.data.num_nodes))
    print(f"[startup] extraction | message_edges={td.data.edge_index.shape[1]:,} "
          f"nodes={td.data.num_nodes:,} | h={seal_cfg['h']} "
          f"cap={seal_cfg['max_subgraph_nodes']} budget={seal_cfg['extraction_budget_min']}min",
          flush=True)
    samples = {
        role: extract_candidates(
            adj, cands.edge_label_index, cands.edge_label, seal_cfg,
            log=lambda m: print(m, flush=True), role=role,
        )
        for role, cands in (("train", td.train), ("val", td.val), ("test", td.test))
    }

    ckpt_name = f"checkpoint_seal_{city}.pt"  # per-city — two cities never overwrite (ADR-0026)
    model = build_seal_model(seal_cfg, in_dim=td.in_dim)
    summary = train_seal(
        model, td.data.x, samples["train"], samples["val"], train_cfg, seal_cfg,
        device=args.device, out_dir=ARTIFACTS_DIR, checkpoint_name=ckpt_name,
    )

    # Test predictions (sample order == candidate order), prediction.schema-valid.
    scores, _labels = seal_scores(
        model, samples["test"], td.data.x.to(args.device),
        int(train_cfg["batch_size"]), args.device,
    )
    idx = td.test.edge_label_index.numpy()
    predictions = [
        {"u": td.node_ids[int(idx[0, j])], "v": td.node_ids[int(idx[1, j])],
         "prob": float(scores[j])}
        for j in range(len(samples["test"]))
    ]
    payload = {
        "schema_version": "1.0.0",
        "region": city,
        "snapshot_date": SNAPSHOT,
        "model_id": f"seal_drnl_v1_{city}",
        "checkpoint": f"artifacts/{ckpt_name}",
        "edge_candidates": predictions,
        "attribute": None,
    }
    validate(payload, "prediction")
    pred_path = ARTIFACTS_DIR / f"predictions_seal_{city}_{SNAPSHOT}.json"
    pred_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[done] best epoch {summary['best_epoch']} val_AP {summary['best_val_ap']:.4f} | "
          f"SEAL predictions ({len(predictions):,}) -> {pred_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
