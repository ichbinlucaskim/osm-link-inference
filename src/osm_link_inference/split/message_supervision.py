"""PHASE 2b — message/supervision edge split (ADR-0010 + ADR-0020), torch-free.

Composes with the [2a] spatial holdout (ADR-0009):

- supervision_edges = val-region edges + test-region edges (the held-out
  evaluation targets, never in message passing) + a `disjoint_train_ratio`
  subset of train-region edges (training-time targets).
- message_edges = the remaining train-region edges (the graph the encoder sees).
- buffer-quarantined edges (dropped in [2a]) belong to neither.

The hard invariant is message ∩ supervision = ∅ at the **node-pair** level
(ADR-0020), not just edge-id: link prediction predicts node pairs, and road networks
have **parallel edges** (same intersection pair, different edge ids). If one parallel
edge were a message edge and its twin a supervision positive, the encoder would
already see that pair connected — leakage. So the train-region hold-out is done at
node-pair granularity: train edges are grouped by their undirected node-pair `(u, v)
≡ (v, u)` and whole groups go to message or supervision, so parallel edges never
straddle. Pure set partitioning over edge ids + node pairs — no torch.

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
NodePair = tuple[Any, Any]


def message_supervision_split(
    split_payload: SplitPayload, graph_payload: dict[str, Any], config: dict[str, Any]
) -> SplitPayload:
    """Populate message_edges / supervision_edges on a [2a] split payload.

    `graph_payload` supplies the edge -> node-pair mapping needed for node-pair-level
    disjointness (ADR-0020).
    """
    train = list(split_payload["splits"]["train"])
    val = list(split_payload["splits"]["val"])
    test = list(split_payload["splits"]["test"])

    ratio = float(config["disjoint_train_ratio"])
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"disjoint_train_ratio must be in [0, 1); got {ratio}")
    seed = int(config["seed"])

    emap = {e["id"]: e for e in graph_payload["edges"]}

    def npair(eid: Any) -> NodePair:
        e = emap[eid]
        u, v = e["u"], e["v"]
        return (u, v) if u < v else (v, u)

    # Group train edges by undirected node-pair (first-seen order = deterministic), so
    # parallel edges never straddle message vs held-out supervision (ADR-0020).
    groups: dict[NodePair, list[Any]] = {}
    for eid in train:
        groups.setdefault(npair(eid), []).append(eid)
    group_keys = list(groups)

    # Hold out whole node-pair groups until ~disjoint_train_ratio of train EDGES.
    rng = np.random.RandomState(seed)
    target = int(round(len(train) * ratio))
    held_pairs: set[NodePair] = set()
    n_held = 0
    for gi in rng.permutation(len(group_keys)):
        if n_held >= target:
            break
        key = group_keys[int(gi)]
        held_pairs.add(key)
        n_held += len(groups[key])

    message_edges = [eid for eid in train if npair(eid) not in held_pairs]
    train_supervision = [eid for eid in train if npair(eid) in held_pairs]
    supervision_edges = val + test + train_supervision

    # Edge-id invariant (ADR-0010) AND node-pair invariant (ADR-0020).
    if not set(message_edges).isdisjoint(supervision_edges):
        raise ValueError("ADR-0010 invariant violated: message ∩ supervision (edge id) != ∅")
    msg_pairs = {npair(eid) for eid in message_edges}
    sup_pairs = {npair(eid) for eid in supervision_edges}
    if not msg_pairs.isdisjoint(sup_pairs):
        raise ValueError("ADR-0020 invariant violated: message ∩ supervision (node pair) != ∅")

    out: SplitPayload = dict(split_payload)
    out["message_edges"] = message_edges
    out["supervision_edges"] = supervision_edges
    validate(out, "split")
    return out
