"""PHASE 2b — message/supervision edge split (ADR-0010/0020/0023), torch-free.

Composes with the [2a] spatial holdout (ADR-0009). **Every** region (train, val, test)
is partitioned into observed **message** edges and held-out **supervision** targets, so
the encoder has a real neighbourhood in val/test at inference (ADR-0023 — before 0023
val/test had 0 message edges, so all topology was degenerate on the exact split we
evaluate):

- message_edges     = train_message + val_message + test_message (the graph the encoder
  message-passes over; regions are disconnected components — buffer edges dropped in
  [2a] — so a candidate only ever aggregates its own region's observed edges).
- supervision_edges = train_supervision + val_supervision + test_supervision (the
  held-out prediction targets, never in ANY message set).
- train holds out `disjoint_train_ratio`; val/test hold out `val_test_supervision_ratio`.

The hard invariant is message ∩ supervision = ∅ at the **node-pair** level across ALL
splits (ADR-0020/0023), not just edge-id: link prediction predicts node pairs, and road
networks have **parallel edges** (same intersection pair, different edge ids). If one
parallel edge were a message edge and its twin a supervision target, the encoder would
already see that pair connected — leakage. So each region's hold-out is done at node-pair
granularity: edges are grouped by their undirected node-pair `(u, v) ≡ (v, u)` and whole
groups go to message or supervision, so parallel edges never straddle. A target is
reachable only via a DETOUR (the stretch signal), never its own direct edge. Pure set
partitioning over edge ids + node pairs — no torch.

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


def _partition_region(
    edges: list[Any], ratio: float, npair: Any, rng: np.random.RandomState
) -> tuple[list[Any], list[Any]]:
    """Split one region's edges into (message, supervision) by node-pair groups.

    Holds out whole undirected-node-pair groups until ~`ratio` of the region's EDGES are
    supervision, so parallel edges never straddle (ADR-0020). Deterministic given `rng`.
    """
    groups: dict[NodePair, list[Any]] = {}
    for eid in edges:
        groups.setdefault(npair(eid), []).append(eid)
    group_keys = list(groups)

    target = int(round(len(edges) * ratio))
    held_pairs: set[NodePair] = set()
    n_held = 0
    for gi in rng.permutation(len(group_keys)):
        if n_held >= target:
            break
        key = group_keys[int(gi)]
        held_pairs.add(key)
        n_held += len(groups[key])

    message = [eid for eid in edges if npair(eid) not in held_pairs]
    supervision = [eid for eid in edges if npair(eid) in held_pairs]
    return message, supervision


def message_supervision_split(
    split_payload: SplitPayload, graph_payload: dict[str, Any], config: dict[str, Any]
) -> SplitPayload:
    """Populate message_edges / supervision_edges on a [2a] split payload (ADR-0023).

    `graph_payload` supplies the edge -> node-pair mapping needed for node-pair-level
    disjointness (ADR-0020). Every region gets a message/supervision partition.
    """
    train = list(split_payload["splits"]["train"])
    val = list(split_payload["splits"]["val"])
    test = list(split_payload["splits"]["test"])

    for name in ("disjoint_train_ratio", "val_test_supervision_ratio"):
        if not 0.0 < float(config[name]) < 1.0:
            raise ValueError(f"{name} must be in (0, 1); got {config[name]}")
    train_ratio = float(config["disjoint_train_ratio"])
    vt_ratio = float(config["val_test_supervision_ratio"])

    emap = {e["id"]: e for e in graph_payload["edges"]}

    def npair(eid: Any) -> NodePair:
        e = emap[eid]
        u, v = e["u"], e["v"]
        return (u, v) if u < v else (v, u)

    # One shared seeded RNG, consumed train -> val -> test (train draw is unchanged from
    # the pre-0023 code path, so train's message/supervision split is byte-identical).
    rng = np.random.RandomState(int(config["seed"]))
    train_message, train_supervision = _partition_region(train, train_ratio, npair, rng)
    val_message, val_supervision = _partition_region(val, vt_ratio, npair, rng)
    test_message, test_supervision = _partition_region(test, vt_ratio, npair, rng)

    message_edges = train_message + val_message + test_message
    supervision_edges = train_supervision + val_supervision + test_supervision

    # All-splits firewall: edge-id (ADR-0010) AND node-pair (ADR-0020/0023) disjoint.
    if not set(message_edges).isdisjoint(supervision_edges):
        raise ValueError("ADR-0010 invariant violated: message ∩ supervision (edge id) != ∅")
    msg_pairs = {npair(eid) for eid in message_edges}
    sup_pairs = {npair(eid) for eid in supervision_edges}
    if not msg_pairs.isdisjoint(sup_pairs):
        raise ValueError(
            "ADR-0020/0023 invariant violated: a supervision node-pair is in a message set"
        )

    out: SplitPayload = dict(split_payload)
    out["message_edges"] = message_edges
    out["supervision_edges"] = supervision_edges
    validate(out, "split")
    return out
