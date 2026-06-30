"""PHASE 2b — message/supervision edge split (ADR-0010), torch-free.

Composes with the [2a] spatial holdout (ADR-0009):

- supervision_edges = val-region edges + test-region edges (the held-out
  evaluation targets, never in message passing) + a `disjoint_train_ratio`
  subset of train-region edges (training-time targets).
- message_edges = the remaining train-region edges (the graph the encoder sees).
- buffer-quarantined edges (dropped in [2a]) belong to neither.

The hard invariant is message_edges ∩ supervision_edges = ∅. This is pure set
partitioning over edge ids — no torch.

ADR-0006 note: for link prediction the target is edge *existence*, which is
inherently observed (a real edge exists), so all supervision edges are eligible.
The `observed: true` rule constrains the later attribute-inference head, which
will further filter supervision edges to those carrying an observed value for the
attribute being trained.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from osm_link_inference.contracts import validate

SplitPayload = dict[str, Any]


def message_supervision_split(split_payload: SplitPayload, config: dict[str, Any]) -> SplitPayload:
    """Populate message_edges / supervision_edges on a [2a] split payload."""
    train = list(split_payload["splits"]["train"])
    val = list(split_payload["splits"]["val"])
    test = list(split_payload["splits"]["test"])

    ratio = float(config["disjoint_train_ratio"])
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"disjoint_train_ratio must be in [0, 1); got {ratio}")
    seed = int(config["seed"])

    rng = np.random.RandomState(seed)
    n_train = len(train)
    n_supervision = int(round(n_train * ratio))
    held_out = set(rng.permutation(n_train)[:n_supervision].tolist())

    message_edges = [eid for i, eid in enumerate(train) if i not in held_out]
    train_supervision = [eid for i, eid in enumerate(train) if i in held_out]
    supervision_edges = val + test + train_supervision

    # Hard leakage invariant (ADR-0010).
    if not set(message_edges).isdisjoint(supervision_edges):
        raise ValueError("ADR-0010 invariant violated: message_edges ∩ supervision_edges != ∅")

    out: SplitPayload = dict(split_payload)
    out["message_edges"] = message_edges
    out["supervision_edges"] = supervision_edges
    validate(out, "split")
    return out
