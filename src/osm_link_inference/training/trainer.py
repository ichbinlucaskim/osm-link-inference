"""PHASE 4 training loop (ADR-0019). Encoder over sampled message subgraphs +
HadamardMLP decoder, BCE loss, AUC/AP/P@k, early stopping, checkpointing.

Lives in the `[ml]` path (torch/PyG). Batching via `LinkNeighborLoader` (neighbor
sampling over MESSAGE edges only — the training-time firewall, ADR-0010/0016/0020;
candidates are seed `edge_label_index`, never message edges). We pack
`[label | pair_features]` into `edge_label` so per-candidate pair features travel with
each batch. Seeded/reproducible. Metrics are pure-numpy (no sklearn/scipy dependency).

Step-by-step logging streams live (flush=True) so a long run visibly advances:
- startup: device + candidate/edge counts (sanity-check scale before it grinds);
- per `log_every` steps: `epoch E | step S/total | loss | lr | elapsed`;
- per epoch: `epoch E | train_loss | val_AUC | val_AP | val_P@k | epoch_time | BEST?`;
- explicit checkpoint-save and early-stop lines.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader

from osm_link_inference.model.gnn import LinkPredictor
from osm_link_inference.training.data import RoleCandidates, TrainingData

Logger = Callable[[str], None]


def _log(msg: str) -> None:
    print(msg, flush=True)  # flush so a long run streams live, not buffered


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch RNG for reproducible training (ADR-0019)."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- metrics (numpy)
def _auc(scores: NDArray[Any], labels: NDArray[Any]) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic. Undefined -> nan."""
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Tie-averaged ascending ranks (Mann-Whitney U).
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg_rank = (csum - counts + 1 + csum) / 2.0  # per unique value, in ascending order
    ranks = avg_rank[inv]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _average_precision(scores: NDArray[Any], labels: NDArray[Any]) -> float:
    """Average precision (area under PR). Undefined (no positives) -> nan."""
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def _precision_at_k(scores: NDArray[Any], labels: NDArray[Any], k: int) -> float:
    """Fraction of the top-k highest-scored candidates that are positive."""
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    top = np.argsort(-scores)[:k]
    return float(labels[top].mean())


# ---------------------------------------------------------------- loaders / eval
def _make_loader(
    data: Data, cands: RoleCandidates, config: dict[str, Any], *, shuffle: bool
) -> LinkNeighborLoader:
    packed = torch.cat([cands.edge_label.unsqueeze(1), cands.pair_features], dim=1)
    return LinkNeighborLoader(
        data,
        num_neighbors=[int(n) for n in config["num_neighbors"]],
        edge_label_index=cands.edge_label_index,
        edge_label=packed,
        batch_size=int(config["batch_size"]),
        shuffle=shuffle,
    )


@torch.no_grad()
def _evaluate(
    model: LinkPredictor, data: Data, cands: RoleCandidates, config: dict[str, Any], device: str
) -> tuple[float, float, float]:
    """Batched forward over `cands`; return (AUC, AP, P@k) on the pooled scores."""
    model.eval()
    loader = _make_loader(data, cands, config, shuffle=False)
    scores, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        label = batch.edge_label[:, 0]
        pair_feats = batch.edge_label[:, 1:]
        logits = model(batch.x, batch.edge_index, batch.edge_label_index, pair_feats)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(label.cpu().numpy())
    s, y = np.concatenate(scores), np.concatenate(labels)
    k = int(config["precision_at_k_k"])
    return _auc(s, y), _average_precision(s, y), _precision_at_k(s, y, k)


def train(
    td: TrainingData,
    model: LinkPredictor,
    config: dict[str, Any],
    *,
    device: str = "cpu",
    out_dir: Path | None = None,
    log: Logger = _log,
) -> dict[str, Any]:
    """Train the link predictor (ADR-0019). Returns a summary dict.

    Emits streaming step/epoch logs; saves the best checkpoint and test predictions
    to `out_dir` (gitignored artifacts) when provided.
    """
    seed_everything(int(config["seed"]))
    model = model.to(device)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(config["pos_weight"]), device=device)
    )
    lr = float(config["lr"])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(config["weight_decay"]))
    train_loader = _make_loader(td.data, td.train, config, shuffle=True)
    total_batches = len(train_loader)
    log_every = int(config["log_every"])
    k = int(config["precision_at_k_k"])

    log(
        f"[startup] device={device} | message_edges={td.data.edge_index.shape[1]:,} "
        f"nodes={td.data.num_nodes:,} | train_cand={len(td.train):,} "
        f"(pos={td.train.n_pos:,}) val_cand={len(td.val):,} test_cand={len(td.test):,} | "
        f"batches/epoch={total_batches} batch_size={config['batch_size']} "
        f"fanout={config['num_neighbors']}"
    )

    best_ap = -1.0
    patience = 0
    best_epoch = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        t0 = time.perf_counter()
        running = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch.to(device)
            label = batch.edge_label[:, 0]
            pair_feats = batch.edge_label[:, 1:]
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_label_index, pair_feats)
            loss = criterion(logits, label)
            loss.backward()
            opt.step()
            running += float(loss.item())
            if step % log_every == 0 or step == total_batches:
                log(
                    f"epoch {epoch} | step {step}/{total_batches} | loss {loss.item():.4f} "
                    f"| lr {lr:g} | elapsed {time.perf_counter() - t0:.1f}s"
                )

        val_auc, val_ap, val_pk = _evaluate(model, td.data, td.val, config, device)
        is_best = val_ap > best_ap
        log(
            f"epoch {epoch} | train_loss {running / max(total_batches, 1):.4f} "
            f"| val_AUC {val_auc:.4f} | val_AP {val_ap:.4f} | val_P@{k} {val_pk:.4f} "
            f"| epoch_time {time.perf_counter() - t0:.1f}s | {'BEST' if is_best else ''}"
        )

        if is_best:
            best_ap, best_epoch, patience = val_ap, epoch, 0
            if out_dir is not None:
                ckpt = out_dir / "checkpoint_best.pt"
                torch.save({"model_state": model.state_dict(), "epoch": epoch,
                            "val_ap": val_ap}, ckpt)
                log(f"[checkpoint] saved best (val_AP={val_ap:.4f}) -> {ckpt.name}")
        else:
            patience += 1
            if patience >= int(config["early_stopping_patience"]):
                log(f"[early-stop] no val_AP improvement for {patience} epochs; "
                    f"stopping at epoch {epoch} (best epoch {best_epoch}, val_AP {best_ap:.4f})")
                break

    return {"best_epoch": best_epoch, "best_val_ap": best_ap}


@torch.no_grad()
def predict(
    td: TrainingData, model: LinkPredictor, config: dict[str, Any], *, device: str = "cpu"
) -> list[dict[str, Any]]:
    """Per-candidate probabilities on the TEST split, as OSM node pairs (ADR-0019).

    `LinkNeighborLoader.input_id` maps each batch's seed edges back to their global
    position in `edge_label_index`, so probabilities land in candidate order.
    """
    model.eval().to(device)
    loader = _make_loader(td.data, td.test, config, shuffle=False)
    probs = np.full(len(td.test), np.nan, dtype=np.float64)
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.edge_label_index, batch.edge_label[:, 1:])
        probs[batch.input_id.cpu().numpy()] = torch.sigmoid(logits).cpu().numpy()
    idx = td.test.edge_label_index.numpy()
    node_ids = td.node_ids
    return [
        {"u": node_ids[int(idx[0, j])], "v": node_ids[int(idx[1, j])], "prob": float(probs[j])}
        for j in range(len(td.test))
    ]
