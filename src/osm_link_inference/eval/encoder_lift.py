"""Encoder-lift evaluation: model vs a distance-only baseline (ADR-0021), TORCH-FREE.

The PHASE-4 diagnosis showed the model's ranking is reproduced by endpoint distance
alone. ADR-0021 therefore makes the headline number the GAP between the trained
model and a distance-only baseline on the SAME split + (distance-matched) negatives:

- ``model - distance_only ≈ 0`` ⇒ the SAGE encoder adds nothing (reconsider
  features / GNN).
- a real positive gap that survives the spatial split ⇒ the encoder earns its keep.

The baseline ranks candidates by SHORTER endpoint distance. That is monotone in the
raw metres, so ranking metrics (AUC / AP / Hits@K / MRR) are identical whether we use
``-distance`` or a fitted single-feature logistic regression — we use ``-distance``
(dependency-free, exact). This module is pure NumPy: the model's scores are computed
by the caller (the torch side) and passed in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from osm_link_inference.eval.metrics import evaluate_scores
from osm_link_inference.features.extract import PAIR_FEATURE_NAMES

Arr = NDArray[Any]

DISTANCE_COL = PAIR_FEATURE_NAMES.index("endpoint_distance_m")
STRETCH_COL = PAIR_FEATURE_NAMES.index("stretch")  # ADR-0022 local detour ratio


def distance_only_scores(pair_features: Arr, dist_col: int = DISTANCE_COL) -> Arr:
    """Raw-distance baseline: shorter endpoint distance -> higher score.

    `pair_features[:, dist_col]` may be standardized (fit-on-train, ADR-0016); negation
    is monotone in the raw metres either way, so ranking metrics are unaffected.
    """
    return -np.asarray(pair_features[:, dist_col], dtype=np.float64)


def stretch_only_scores(pair_features: Arr, stretch_col: int = STRETCH_COL) -> Arr:
    """Stretch baseline (ADR-0022): HIGHER local stretch (on-graph/straight-line) ->

    higher score — a missing link detours far on the current graph. Monotone in raw
    stretch, so ranking metrics are unaffected by standardization.
    """
    return np.asarray(pair_features[:, stretch_col], dtype=np.float64)


def compare(scores_by_name: dict[str, Arr], labels: Arr, *, k: int, ks: list[int]) -> dict[
    str, dict[str, float]
]:
    """Metrics (AUC/AP/P@k/Hits@K/MRR) for each named score vector on shared labels."""
    y = np.asarray(labels)
    return {
        name: evaluate_scores(np.asarray(s, dtype=np.float64), y, k=k, ks=ks)
        for name, s in scores_by_name.items()
    }


def format_comparison(
    result: dict[str, dict[str, float]],
    *,
    gap_pairs: list[tuple[str, str]],
    title: str = "",
) -> str:
    """Render compare() as columns per method plus `a-b` gap columns (ADR-0021/0022)."""
    names = list(result)
    metrics = list(next(iter(result.values())))
    cols = names + [f"{a}-{b}" for a, b in gap_pairs]
    header = f"{'metric':<10}" + "".join(f"{c:>18}" for c in cols)
    lines = ([title] if title else []) + [header, "-" * len(header)]
    for m in metrics:
        row = f"{m:<10}" + "".join(f"{result[n][m]:>18.4f}" for n in names)
        row += "".join(f"{result[a][m] - result[b][m]:>+18.4f}" for a, b in gap_pairs)
        lines.append(row)
    return "\n".join(lines)


def encoder_lift(
    model_scores: Arr, distance_scores: Arr, labels: Arr, *, k: int, ks: list[int]
) -> dict[str, dict[str, float]]:
    """Compare model vs distance-only on the same candidates; return metrics + gap.

    Returns {"distance_only": {...}, "model": {...}, "gap": {model - distance_only}}.
    """
    labels = np.asarray(labels)
    base = evaluate_scores(np.asarray(distance_scores, dtype=np.float64), labels, k=k, ks=ks)
    model = evaluate_scores(np.asarray(model_scores, dtype=np.float64), labels, k=k, ks=ks)
    gap = {m: model[m] - base[m] for m in model}
    return {"distance_only": base, "model": model, "gap": gap}


def format_lift(result: dict[str, dict[str, float]], *, title: str = "") -> str:
    """Render an encoder_lift() result as an aligned metric table (for scripts/logs)."""
    metrics = list(result["model"].keys())
    header = f"{'metric':<10} {'distance_only':>14} {'model':>10} {'gap (model-dist)':>18}"
    lines = [title, header, "-" * len(header)] if title else [header, "-" * len(header)]
    for m in metrics:
        lines.append(
            f"{m:<10} {result['distance_only'][m]:>14.4f} {result['model'][m]:>10.4f} "
            f"{result['gap'][m]:>+18.4f}"
        )
    return "\n".join(lines)
