"""Encoder-lift evaluation + LP metrics (ADR-0021) — torch-free unit tests.

The metrics and the distance-only baseline are pure NumPy on the torch-free side of
the ML boundary; these tests need no torch/pyg. Known-value checks pin the metric
maths; the lift test checks the model-vs-distance gap is computed correctly.
"""

from __future__ import annotations

import numpy as np

from osm_link_inference.eval.encoder_lift import (
    DISTANCE_COL,
    STRETCH_COL,
    compare,
    distance_only_scores,
    encoder_lift,
    format_comparison,
    stretch_only_scores,
)
from osm_link_inference.eval.metrics import (
    auc,
    average_precision,
    evaluate_scores,
    precision_at_k,
    rank_metrics,
)

# scores/labels with hand-computed metrics (see asserts).
_S = np.array([0.9, 0.8, 0.4, 0.3])
_Y = np.array([1, 0, 1, 0])


def test_metric_known_values() -> None:
    """AUC / AP / P@k / Hits@K / MRR match hand computation on a 4-point example."""
    assert auc(_S, _Y) == 0.75  # 3 of 4 pos>neg pairs concordant
    assert abs(average_precision(_S, _Y) - (1.0 + 2.0 / 3.0) / 2.0) < 1e-9
    assert precision_at_k(_S, _Y, 2) == 0.5  # top-2 = {pos, neg}
    rm = rank_metrics(_S, _Y, [1, 2])
    assert abs(rm["mrr"] - 0.75) < 1e-9  # ranks 1 and 2 -> (1 + 1/2)/2
    assert rm["hits@1"] == 0.5 and rm["hits@2"] == 1.0


def test_midrank_tie_handling() -> None:
    """Tied scores use MIDRANK, not optimistic (the ADR-0021 correctness fix).

    scores=[.9,.5,.5,.5,.1] labels=[1,1,0,0,0]: pos .9 -> rank 1; pos .5 ties two negs
    -> rank 1 + 2/2 = 2 (NOT optimistic rank 1). So Hits@1=0.5 (optimistic gave 1.0).
    """
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    y = np.array([1, 1, 0, 0, 0])
    rm = rank_metrics(s, y, [1, 2])
    assert rm["hits@1"] == 0.5, "tied positive must NOT be credited above its tied negatives"
    assert rm["hits@2"] == 1.0
    assert abs(rm["mrr"] - (1.0 + 0.5) / 2.0) < 1e-9  # ranks 1 and 2
    # fair top-k precision: 0.9(pos) then a {1 pos, 2 neg} tie group; top-3 expected
    # positives = 1 + 1*(2/3) -> P@3 = (1 + 2/3)/3.
    assert abs(precision_at_k(s, y, 3) - (1.0 + 2.0 / 3.0) / 3.0) < 1e-9


def test_degenerate_metrics_are_nan() -> None:
    """All-positive (no negatives) leaves ranking metrics undefined, not crashing."""
    y = np.array([1, 1, 1])
    s = np.array([0.2, 0.5, 0.9])
    assert np.isnan(auc(s, y))
    assert np.isnan(rank_metrics(s, y, [1])["mrr"])


def test_distance_only_scores_are_monotone() -> None:
    """Shorter endpoint distance -> higher baseline score (col DISTANCE_COL)."""
    pf = np.zeros((3, DISTANCE_COL + 1))
    pf[:, DISTANCE_COL] = [10.0, 50.0, 200.0]  # increasing distance
    scores = distance_only_scores(pf)
    assert scores[0] > scores[1] > scores[2]  # strictly decreasing in distance


def test_encoder_lift_gap() -> None:
    """Gap = model - distance_only, per metric; a separating model beats random distance."""
    labels = np.array([1, 1, 0, 0, 1, 0])
    model_scores = labels + 1e-3 * np.arange(len(labels))  # ranks positives on top -> AUC 1
    rng = np.random.RandomState(0)
    dist_scores = rng.rand(len(labels))  # uninformative
    res = encoder_lift(model_scores, dist_scores, labels, k=2, ks=[1, 2])
    assert set(res) == {"distance_only", "model", "gap"}
    assert res["model"]["auc"] == 1.0
    for m in res["model"]:
        assert abs(res["gap"][m] - (res["model"][m] - res["distance_only"][m])) < 1e-12
    assert res["gap"]["auc"] > 0.0  # the model adds real ranking signal over distance


def test_evaluate_scores_bundles_all_metrics() -> None:
    """evaluate_scores returns AUC/AP/P@k plus every requested Hits@K and MRR."""
    m = evaluate_scores(_S, _Y, k=2, ks=[1, 2])
    assert {"auc", "ap", "p@k", "mrr", "hits@1", "hits@2"} <= set(m)


def test_three_way_compare_and_stretch_baseline() -> None:
    """3-column lift (raw_dist / stretch / model) with gaps (ADR-0022 Part 3)."""
    labels = np.array([1, 0, 1, 0, 1, 0])
    pf = np.zeros((len(labels), 4))               # [euclid, on_graph, stretch, katz]
    pf[:, DISTANCE_COL] = [5.0, 4.0, 6.0, 3.0, 7.0, 2.0]  # raw distance ~ uninformative
    pf[:, STRETCH_COL] = labels * 3.0 + 0.1              # stretch tracks the label
    scores = {
        "raw_dist": distance_only_scores(pf),
        "stretch": stretch_only_scores(pf),
        "model": labels + 1e-3 * np.arange(len(labels)),  # perfectly separating
    }
    res = compare(scores, labels, k=2, ks=[1, 2])
    assert res["stretch"]["auc"] == 1.0 and res["model"]["auc"] == 1.0
    assert res["stretch"]["auc"] - res["raw_dist"]["auc"] > 0.0  # stretch beats raw dist
    text = format_comparison(res, gap_pairs=[("stretch", "raw_dist"), ("model", "stretch")])
    assert "stretch-raw_dist" in text and "model-stretch" in text


def test_eval_modules_are_torch_free(import_is_torch_free) -> None:  # type: ignore[no-untyped-def]
    """ML boundary: the eval metrics + baseline import without pulling in torch."""
    assert import_is_torch_free("osm_link_inference.eval.metrics")
    assert import_is_torch_free("osm_link_inference.eval.encoder_lift")
