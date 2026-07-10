"""Evaluation — torch-free LP metrics + the encoder-lift baseline (ADR-0021).

`metrics` (AUC/AP/P@k/Hits@K/MRR) and `encoder_lift` (model vs distance-only baseline)
are pure NumPy and stay on the torch-free side of the ML boundary; the training loop
and the eval scripts share them. (PHASE 13 test-once generalization also lands here.)
"""

from osm_link_inference.eval.encoder_lift import (
    DISTANCE_COL,
    STRETCH_COL,
    compare,
    distance_only_scores,
    encoder_lift,
    format_comparison,
    format_lift,
    stretch_only_scores,
)
from osm_link_inference.eval.metrics import (
    auc,
    average_precision,
    evaluate_scores,
    precision_at_k,
    rank_metrics,
)

__all__ = [
    "DISTANCE_COL",
    "STRETCH_COL",
    "auc",
    "average_precision",
    "compare",
    "distance_only_scores",
    "encoder_lift",
    "evaluate_scores",
    "format_comparison",
    "format_lift",
    "precision_at_k",
    "rank_metrics",
    "stretch_only_scores",
]
