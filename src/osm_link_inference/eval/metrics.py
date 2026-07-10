"""Link-prediction metrics — pure NumPy, TORCH-FREE (ML-boundary, CLAUDE.md).

Imbalance-honest ranking metrics (ADR-0011/0019/0021): ROC-AUC, average precision,
Precision@k, and the OGB-style ranking metrics Hits@K / MRR. No sklearn/scipy/torch —
these are deterministic array ops, so they live on the torch-free side and are shared
by `training` (per-epoch val) and `eval` (the encoder-lift baseline).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[Any]


def auc(scores: Arr, labels: Arr) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic. Undefined -> nan."""
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg_rank = (csum - counts + 1 + csum) / 2.0  # tie-averaged ascending ranks
    ranks = avg_rank[inv]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: Arr, labels: Arr) -> float:
    """Average precision (area under PR). Undefined (no positives) -> nan."""
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def precision_at_k(scores: Arr, labels: Arr, k: int) -> float:
    """Expected fraction of the top-k candidates that are positive, MIDRANK tie handling.

    With tied scores, argsort would break ties by arbitrary index; instead we take the
    expected precision under a random ordering of each tied group — a group straddling
    position k contributes its positives in proportion to the slots it fills. Tie-free
    inputs are exact (each group size 1). Fixes optimistic-tie inflation (ADR-0021).
    """
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ss, yy = scores[order], labels[order].astype(np.float64)
    exp_pos, filled, i, n = 0.0, 0, 0, len(ss)
    while filled < k and i < n:
        j = i
        while j < n and ss[j] == ss[i]:
            j += 1
        group_size = j - i
        take = min(group_size, k - filled)
        exp_pos += float(yy[i:j].sum()) * (take / group_size)  # proportional share of ties
        filled += take
        i = j
    return exp_pos / k


def rank_metrics(scores: Arr, labels: Arr, ks: list[int]) -> dict[str, float]:
    """MRR and Hits@K, ranking each positive against the pooled negatives (ADR-0021).

    **Midrank (average-rank) tie handling** (fixed — was optimistic, which inflated
    tied-score models like SEAL): rank(pos) = 1 + #(neg > pos) + #(neg == pos)/2. A
    positive tied with N negatives sits in the middle of that block, not above it. MRR =
    mean(1/rank); Hits@K = fraction of positives with rank <= K. Deterministic; the
    standard fair convention (OGB-style filtered ranking). Tie-free scores are unchanged.
    """
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return {"mrr": float("nan"), **{f"hits@{k}": float("nan") for k in ks}}
    neg_sorted = np.sort(neg)
    n_greater = neg.size - np.searchsorted(neg_sorted, pos, side="right")  # neg strictly > pos
    n_ge = neg.size - np.searchsorted(neg_sorted, pos, side="left")  # neg >= pos
    n_tied = n_ge - n_greater  # neg == pos
    ranks = n_greater + n_tied / 2.0 + 1.0  # midrank (may be fractional)
    out: dict[str, float] = {"mrr": float(np.mean(1.0 / ranks))}
    for k in ks:
        out[f"hits@{k}"] = float(np.mean(ranks <= k))
    return out


def evaluate_scores(scores: Arr, labels: Arr, *, k: int, ks: list[int]) -> dict[str, float]:
    """All metrics for a score/label vector: AUC, AP, P@k, MRR, Hits@K (ADR-0021)."""
    metrics = {"auc": auc(scores, labels), "ap": average_precision(scores, labels),
               "p@k": precision_at_k(scores, labels, k)}
    metrics.update(rank_metrics(scores, labels, ks))
    return metrics
