#!/usr/bin/env python3
"""Encoder-lift evaluation (ADR-0021/0022/0024): the 3-tier comparison table.

Reports, on the leakage-safe TEST split under matched negatives, the 4-column headline
result — **raw_dist | stretch | sage | seal** — with the same metrics for all
(AUC/AP/Hits@K/MRR/P@k) and the decision gaps: stretch-raw_dist (is stretch the right
feature?), sage-stretch (does the node GNN beat the best single feature?), and
seal-sage (does the link-level proposed method beat the node-based encoder? —
completes the 3-tier comparison, ADR-0024).

The SEAL column appears when its checkpoint exists (run scripts/train_seal.py first);
otherwise the table falls back to the 3-column SAGE view.

    python scripts/eval_encoder_lift.py --city calgary   # or edmonton

Requires the [ml] extra + pyg-lib (same as scripts/train.py). Not a long job (SEAL
re-extracts test subgraphs, minutes at most, throughput-logged).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from osm_link_inference.eval.encoder_lift import (
    compare,
    distance_only_scores,
    format_comparison,
    stretch_only_scores,
)
from osm_link_inference.model.gnn import build_model
from osm_link_inference.training import load_training_data, predict

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
SNAPSHOT = "2026-06-29"


def main() -> int:
    """Report the baseline|SAGE|SEAL encoder lift on a city's test split."""
    ap = argparse.ArgumentParser(description="ADR-0021/0024 encoder-lift evaluation")
    ap.add_argument("--city", required=True, choices=["calgary", "edmonton"])
    ap.add_argument("--device", default="cpu", help="cpu (default); cuda/mps if available")
    ap.add_argument("--checkpoint", default=None,
                    help="SAGE checkpoint (default: artifacts/checkpoint_{city}.pt)")
    ap.add_argument("--seal-checkpoint", default=None,
                    help="SEAL checkpoint (default: artifacts/checkpoint_seal_{city}.pt)")
    args = ap.parse_args()
    city = args.city

    model_cfg = yaml.safe_load((REPO_ROOT / "conf" / "model.yaml").read_text())
    train_cfg = yaml.safe_load((REPO_ROOT / "conf" / "train.yaml").read_text())

    graph_path = ARTIFACTS_DIR / f"graph_{city}_{SNAPSHOT}.json"
    split_path = ARTIFACTS_DIR / f"split_{city}_{SNAPSHOT}.json"
    npz_path = ARTIFACTS_DIR / f"features_{city}_{SNAPSHOT}.npz"
    # Per-city checkpoints (ADR-0026): default to the city's own file, not a shared name.
    ckpt_path = (
        Path(args.checkpoint) if args.checkpoint else ARTIFACTS_DIR / f"checkpoint_{city}.pt"
    )
    if not all(p.exists() for p in (graph_path, split_path, npz_path, ckpt_path)):
        print(f"{city}: missing graph/split/features/checkpoint; run PHASE 1-3 + train first.")
        return 1

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    td = load_training_data(graph, split, npz)

    model = build_model(model_cfg, in_dim=td.in_dim, pair_dim=td.pair_dim)
    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])

    # SAGE scores + labels on the TEST split (predict returns test-order probabilities).
    preds = predict(td, model, train_cfg, device=args.device)
    pf = td.test.pair_features.numpy()
    labels = td.test.edge_label.numpy()
    scores = {
        "raw_dist": distance_only_scores(pf),         # ADR-0021 raw-distance baseline
        "stretch": stretch_only_scores(pf),           # ADR-0022 single-feature stretch
        "sage": np.array([p["prob"] for p in preds], dtype=np.float64),  # classic tier
    }
    gap_pairs = [("stretch", "raw_dist"), ("sage", "stretch")]

    # Proposed tier (ADR-0024): SEAL column, when its per-city checkpoint exists.
    seal_ckpt_path = (
        Path(args.seal_checkpoint) if args.seal_checkpoint
        else ARTIFACTS_DIR / f"checkpoint_seal_{city}.pt"
    )
    if seal_ckpt_path.exists():
        from osm_link_inference.model.seal import (
            build_csr,
            build_seal_model,
            extract_candidates,
            seal_scores,
        )

        seal_cfg = yaml.safe_load((REPO_ROOT / "conf" / "seal.yaml").read_text())
        seal_model = build_seal_model(seal_cfg, in_dim=td.in_dim)
        seal_ckpt = torch.load(seal_ckpt_path, map_location=args.device, weights_only=True)
        seal_model.load_state_dict(seal_ckpt["model_state"])
        seal_model = seal_model.to(args.device)
        adj = build_csr(td.data.edge_index, int(td.data.num_nodes))
        test_samples = extract_candidates(
            adj, td.test.edge_label_index, td.test.edge_label, seal_cfg,
            log=lambda m: print(m, flush=True), role="test",
        )
        s, _y = seal_scores(
            seal_model, test_samples, td.data.x.to(args.device),
            int(train_cfg["batch_size"]), args.device,
        )
        scores["seal"] = s.astype(np.float64)
        gap_pairs.append(("seal", "sage"))
    else:
        print(f"[note] no SEAL checkpoint at {seal_ckpt_path.name} — run "
              "scripts/train_seal.py for the 4-column table; showing SAGE tiers only.")

    k = int(train_cfg["precision_at_k_k"])
    ks = [int(x) for x in train_cfg.get("hits_k", [k])]
    result = compare(scores, labels, k=k, ks=ks)
    n_pos = int(labels.sum())
    print(
        format_comparison(
            result,
            gap_pairs=gap_pairs,
            title=(
                f"\n=== {city} 3-tier encoder lift (test split, sage ckpt epoch "
                f"{ckpt.get('epoch', '?')}) ===\n"
                f"candidates={len(labels):,} pos={n_pos:,} neg={len(labels) - n_pos:,}"
            ),
        )
    )
    print(
        "\nRead (ADR-0021/0022/0024): stretch-raw_dist > 0 => stretch is the right "
        "feature; sage-stretch > 0 => the node GNN beats the best single feature; "
        "seal-sage > 0 => the link-level proposed method beats the node-based encoder "
        "(the 3-tier headline); seal-sage ~ 0 => the labeling trick adds nothing here."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
