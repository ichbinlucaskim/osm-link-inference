"""SEAL training loop (ADR-0024/0025) — same loss/metrics/logging discipline as the
SAGE path (ADR-0019/0021) so the two tiers are directly comparable.

Subgraphs are extracted ONCE by the caller (deterministic, reused across epochs,
ADR-0025); this loop only batches, trains, evaluates and checkpoints. Streaming logs:
startup counts, per-`log_every`-step lines with throughput, per-epoch val summary
(AUC/AP/MRR/Hits@K/P@k), checkpoint + early-stop events — flush handled by the logger.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from osm_link_inference.eval.metrics import evaluate_scores
from osm_link_inference.model.seal import SEALModel, SubgraphSample, iter_batches, seal_scores
from osm_link_inference.training.trainer import Logger, _hits_ks, _log, seed_everything


def train_seal(
    model: SEALModel,
    x_global: torch.Tensor,
    train_samples: list[SubgraphSample],
    val_samples: list[SubgraphSample],
    train_config: dict[str, Any],
    seal_config: dict[str, Any],
    *,
    device: str = "cpu",
    out_dir: Path | None = None,
    checkpoint_name: str = "checkpoint_seal_best.pt",
    log: Logger = _log,
) -> dict[str, Any]:
    """Train the SEAL subgraph GNN; returns {best_epoch, best_val_ap} (ADR-0024)."""
    seed_everything(int(train_config["seed"]))
    model = model.to(device)
    x_global = x_global.to(device)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(train_config["pos_weight"]), device=device)
    )
    lr = float(train_config["lr"])
    opt = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=float(train_config["weight_decay"])
    )
    batch_size = int(train_config["batch_size"])
    log_every = int(train_config["log_every"])
    k = int(train_config["precision_at_k_k"])
    hits0 = _hits_ks(train_config)[0]
    rng = np.random.RandomState(int(train_config["seed"]))

    n_pos = sum(1 for s in train_samples if s.label == 1.0)
    total_batches = (len(train_samples) + batch_size - 1) // batch_size
    log(
        f"[startup] SEAL/DRNL | device={device} | train_cand={len(train_samples):,} "
        f"(pos={n_pos:,}) val_cand={len(val_samples):,} | batches/epoch={total_batches} "
        f"batch_size={batch_size} | h={seal_config['h']} "
        f"max_subgraph_nodes={seal_config['max_subgraph_nodes']} "
        f"drnl_label_cap={seal_config['drnl_label_cap']}"
    )

    best_ap, best_epoch, patience = -1.0, 0, 0
    for epoch in range(1, int(train_config["epochs"]) + 1):
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        for step, batch in enumerate(
            iter_batches(train_samples, batch_size, shuffle=True, rng=rng), start=1
        ):
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch, x_global)
            loss = criterion(logits, batch.y)
            loss.backward()
            opt.step()
            running += float(loss.item())
            if step % log_every == 0 or step == total_batches:
                log(
                    f"epoch {epoch} | step {step}/{total_batches} | loss {loss.item():.4f} "
                    f"| lr {lr:g} | elapsed {time.perf_counter() - t0:.1f}s"
                )

        s, y = seal_scores(model, val_samples, x_global, batch_size, device)
        vm = evaluate_scores(s, y, k=k, ks=_hits_ks(train_config))
        val_ap = vm["ap"]
        is_best = val_ap > best_ap
        log(
            f"epoch {epoch} | train_loss {running / max(total_batches, 1):.4f} "
            f"| val_AUC {vm['auc']:.4f} | val_AP {val_ap:.4f} | val_MRR {vm['mrr']:.4f} "
            f"| val_Hits@{hits0} {vm[f'hits@{hits0}']:.4f} | val_P@{k} {vm['p@k']:.4f} "
            f"| epoch_time {time.perf_counter() - t0:.1f}s | {'BEST' if is_best else ''}"
        )

        if is_best:
            best_ap, best_epoch, patience = val_ap, epoch, 0
            if out_dir is not None:
                ckpt = out_dir / checkpoint_name
                torch.save({"model_state": model.state_dict(), "epoch": epoch,
                            "val_ap": val_ap}, ckpt)
                log(f"[checkpoint] saved best (val_AP={val_ap:.4f}) -> {ckpt.name}")
        else:
            patience += 1
            if patience >= int(train_config["early_stopping_patience"]):
                log(f"[early-stop] no val_AP improvement for {patience} epochs; "
                    f"stopping at epoch {epoch} (best epoch {best_epoch}, val_AP {best_ap:.4f})")
                break

    return {"best_epoch": best_epoch, "best_val_ap": best_ap}
