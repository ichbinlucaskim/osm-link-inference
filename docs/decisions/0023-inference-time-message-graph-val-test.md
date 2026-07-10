# ADR 0023 — Inference-time message graph for val/test (complete the inductive split)

- Status: Accepted
- Date: 2026-07-09
- Extends: ADR-0009 (spatial holdout) + ADR-0010/0020 (message/supervision split).

## Context

Stage 1 (ADR-0022) surfaced the real blocker behind "the encoder adds 0 over raw
distance": **the val/test regions have no message edges at all.** Measured on the
real split (Calgary): **0 of 31,759 val nodes and 0 of 34,254 test nodes have any
incident message edge** — all 122,659 message edges are (train, train).

Cause: ADR-0010's message/supervision split applied `disjoint_train_ratio` only to the
**train** region; every val/test-region edge became supervision. So at evaluation the
GraphSAGE encoder aggregates over an **empty neighbourhood** for every val/test
candidate, and every topological feature (degree, betweenness, common-neighbours,
on-graph distance, stretch, Katz) is degenerate there. Stretch is the right feature —
it beats raw distance on **train** candidates (AUC 0.531 → 0.694, +0.16) — but cannot
show on the held-out test split because the encoder has nothing to encode. Our split
was an **incomplete inductive split**: it held out targets everywhere but only gave the
model an observed graph in the train region.

Verified standard (searched before deciding):

- **PyG `RandomLinkSplit`** (installed 2.6.1, verified empirically) produces, for
  **each** of train/val/test, a message-passing `edge_index` **separate** from the
  supervision `edge_label_index`. The message graph grows train ⊆ val's message ⊆
  test's message (in our tiny check: 10 / 10 / 16 message edges), and **a split's
  supervision targets are never in its own message graph** (`val target ∈ val message
  == False`). `disjoint_train_ratio` *"train edges will not be shared for message
  passing and supervision"* — i.e. observed vs predicted are disjoint edge sets. This is
  the standard message-vs-supervision separation, and PyG applies it to val/test too,
  not only train.
- **The leakage rule** is exactly our node-pair firewall (ADR-0020): a target edge (and
  its parallels) is held out of the message set; the encoder may reach the two endpoints
  only via a **detour** (the stretch signal), never via the direct edge. Verified `val
  message ∩ val supervision == ∅` at the node-pair level in the PyG output.
- **Composition with spatial holdout is safe.** Message edges are region-internal
  (buffer edges were dropped in [2a]), so the regions are **disconnected components** of
  the message graph. A train candidate's k-hop neighbourhood therefore can never reach a
  val/test edge even under one unified message graph, and each val/test candidate
  aggregates only its own region's observed edges. Observing a test region's existing
  roads to infer its missing ones is exactly the inductive/unseen-city goal (ADR-0004);
  it is not leakage — only observing the held-out target edge would be.

## Decision

Split **every** region — train, val, and test — into **message (observed)** +
**supervision (held-out target)** subsets, node-pair-disjoint (ADR-0020), so the encoder
has a real neighbourhood in val/test at inference:

- `message_edges  = train_message ∪ val_message ∪ test_message`
- `supervision_edges = train_supervision ∪ val_supervision ∪ test_supervision`
- Val/test are partitioned by a new `val_test_supervision_ratio` (fraction of a region's
  edges held out as targets); train keeps `disjoint_train_ratio`. Held out by whole
  node-pair groups (ADR-0020), seeded.

Precise data flow:

- **Training:** encoder message-passes over `message_edges`; because regions are
  disconnected, train candidates only see `train_message`. Targets = `train_supervision`
  + confined negatives.
- **Val/Test evaluation:** encoder message-passes over the same `message_edges`; a
  val/test candidate's neighbourhood is its region's observed edges (`val_message` /
  `test_message`). Targets = `val_supervision` / `test_supervision` + confined negatives.
- **The firewall now spans all splits:** NO supervision or negative node-pair (train,
  val, or test) appears in ANY message set — asserted globally at node-pair granularity.

Candidate positives per region become the region's **supervision** subset (not all its
edges); the PHASE-2c negative sampler matches negatives to those per-region supervision
positives. This strictly extends ADR-0009/0010 — spatial separation and
message∩supervision=∅ are preserved and the firewall is strengthened, not weakened.

## Consequences

- Regenerate splits → features → `.pt` for both cities. **Val/test nodes now have
  message edges**, so stretch/on-graph/Katz/degree/betweenness are finally meaningful
  there, and the ADR-0021/0022 3-way encoder-lift (raw_dist | stretch | model) on the
  **test split** becomes a *valid* measurement of whether the encoder/stretch beat
  geometry on held-out data.
- Positives shrink: with `val_test_supervision_ratio = 0.3`, ~30% of each val/test
  region's edges are targets (~10k+/region — ample) and ~70% are observed message edges
  (dense neighbourhoods). Fewer positives, but honestly held out.
- The message graph is larger (all regions), but neighbour sampling cost is unchanged
  per candidate (local ball); spatial disconnection keeps regions isolated.

## Alternatives considered

- **Keep val/test target-only** (current) — rejected; it is the bug: a degenerate
  encoder on the exact split we evaluate.
- **Use the FULL graph as the val/test message set** (include the target edges) —
  rejected; that leaks the answer (a target would be its own message neighbour).
- **Transductive full-graph split** (one graph, incremental message like PyG's default)
  — rejected; it breaks the inductive / unseen-city (Edmonton) goal (ADR-0004) and, under
  spatial holdout, still leaves test nodes without local neighbourhoods.
- **`val_test_supervision_ratio` other than 0.3** — higher holds out more targets but
  thins the observed graph (weaker embeddings); 0.3 mirrors `disjoint_train_ratio` and
  keeps both ample. Tunable in `conf/split.yaml`.

## References

- **PyG `RandomLinkSplit`** — per-split message (`edge_index`) vs supervision
  (`edge_label_index`); `disjoint_train_ratio` separates observed vs predicted. Verified
  against docs + installed 2.6.1 (empirical: message grows 10⊆10⊆16; `val target ∈ val
  message == False`).
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.transforms.RandomLinkSplit.html
- **SEAL** (Zhang & Chen, NIPS 2018, arXiv:1802.09691) — inductive LP learns from a
  local observed subgraph around each candidate; the val/test observed subgraph is the
  inductive analogue adopted here. *Verified (Stage 1).*
- Project: ADR-0009 (spatial holdout), ADR-0010/0020 (message/supervision, node-pair
  firewall), ADR-0021 (matched negatives + encoder lift), ADR-0022 (stretch features);
  memory `message-graph-empty-in-val-test`.
