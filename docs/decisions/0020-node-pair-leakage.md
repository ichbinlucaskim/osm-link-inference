# ADR 0020 — Node-pair-level message/supervision disjointness (parallel edges)

- Status: Accepted
- Date: 2026-07-08
- Strengthens: ADR-0010 (message/supervision split)

## Context

ADR-0010 defined the leakage firewall as **edge-ID** disjointness:
`message_edge_ids ∩ supervision_edge_ids = ∅`. But link prediction predicts **node
pairs** ("is there a road between intersections u and v?"), and road networks contain
**parallel edges** — two distinct edge IDs between the *same* intersection pair
(divided carriageways, service duplicates, multi-way segments). If one parallel edge
is a message edge and its twin is a supervision positive, the endpoints are *already
connected in the message graph*, so the encoder sees the answer — the positive is
trivially predictable. Edge-ID disjointness does not catch this; the node pair is
shared even though the IDs differ.

The PHASE-4 model-level firewall (`model/data.py`, checking candidate node-pairs
against `edge_index`) **surfaced this**: measured on snapshot 2026-06-29,

- **Edmonton: 1** parallel node-pair (2 edges) straddling message + supervision → **1
  leaked positive**; the `.pt` conversion correctly halted.
- **Calgary: 0** parallel node-pairs — clean.
- **Negatives: 0** overlap on both cities — negatives are sampled as non-edges (never
  a real edge node-pair), so they are already node-pair-safe (ADR-0011).

Why the straddle can only arise in 2b: the [2a] spatial split assigns whole **blocks**
to roles, and parallel edges share endpoints ⇒ the same block ⇒ the same role — so they
never straddle train/val/test. The only split point is [2b]'s random hold-out of
train-region edges, which could put one parallel edge in `message` and its twin in
held-out `supervision`. The fix therefore belongs in [2b].

## Decision

Strengthen the invariant to the **node-pair level** and enforce it upstream in [2b]:

> No supervision or negative candidate node-pair `(u, v)` may coincide with any
> message-edge node-pair. **Node-pairs are undirected: `(u, v) ≡ (v, u)`** (our primal
> drive graph is treated as undirected for link existence — the model already
> `to_undirected`s the message graph, and negatives/firewalls compare `min/max`
> endpoints).

**Dedup policy — (b) same-role node-pair assignment.** In [2b] the `disjoint_train_ratio`
hold-out is performed at **node-pair granularity**: train edges are grouped by their
undirected node-pair and whole groups are assigned to message or held-out supervision,
so parallel edges are never split across the two. This is preferred over the
alternatives:

- vs **(a) collapse parallel edges to one edge** — rejected: parallel edges are
  genuine distinct road segments (real geometry/attributes); collapsing them mutates
  the graph, node degrees, and features for a 1-in-202k cosmetic gain.
- vs **(c) drop the conflicting supervision candidate** — rejected: post-hoc dropping
  is a downstream patch; grouping prevents the straddle at the source and keeps the
  edge accounting intact.

Enforcing in [2b] means [2c] negatives, PHASE-3 features, `.pt` conversion, and the
model all receive node-pair-clean data by construction.

## Consequences

- ADR-0010's invariant and its contract test are **strengthened to node-pair level**;
  [2b] now asserts both edge-ID **and** node-pair disjointness. PHASE-2 output
  guarantees node-pair disjointness.
- `message_supervision_split` now takes the graph payload (to map edge → node-pair);
  the [2b] script passes it.
- The PHASE-4 model-level firewall (`build_pyg_data`) becomes a **redundant safety
  net** — defense in depth; retained. Edmonton's `.pt` now converts cleanly.
- **Data impact (transparent):** only **1** node-pair changes assignment (Edmonton);
  Calgary is unchanged in substance. The realized `disjoint_train_ratio` shifts
  negligibly (group granularity, groups are almost all singletons).
- The [2b] hold-out changes (node-pair-grouped, re-seeded), so both cities' splits,
  negatives, features, and `.pt` are regenerated.

## Alternatives considered

- **Keep edge-ID-level + rely on the model firewall to halt** — rejected: halting is
  not fixing; Edmonton could not proceed to `.pt`/training.
- **Handle only in `.pt` conversion** — rejected: a downstream patch every consumer
  would have to repeat; our philosophy fixes leakage at the source (like the gate /
  the split), not at each reader.

## References

- **ADR-0010** (message/supervision split — the invariant this strengthens),
  **ADR-0009** (block-level spatial roles — why the straddle is 2b-only),
  **ADR-0011** (negatives are non-edges — already node-pair-safe), **ADR-0018**
  (the model-level firewall that surfaced this).
