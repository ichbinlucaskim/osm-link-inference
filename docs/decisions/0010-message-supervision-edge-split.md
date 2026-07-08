# ADR 0010 — Message / supervision edge split (leakage firewall)

- Status: Accepted
- Date: 2026-06-30
- Strengthened by: **ADR-0020 (2026-07-08)** — the `message ∩ supervision = ∅`
  invariant below is raised from **edge-ID** to **node-pair** level, because parallel
  edges (same intersection pair, different edge IDs) can leak a supervision positive
  into the message graph. [2b] now enforces node-pair disjointness. See ADR-0020.

## Context

In GNN link prediction the edges used for **message passing** (the graph the
encoder sees) and the edges used as **supervision targets** (the links the model
is asked to predict) must be disjoint. If a target edge is present in the
message-passing graph, the model literally observes the answer it is being scored
on — the single most common silent leak in link-prediction code.

PyG encodes this directly. In `RandomLinkSplit`, the `disjoint_train_ratio`
parameter (default `0.0`) controls it: *"If set to a value greater than 0.0,
training edges will not be shared for message passing and supervision. Instead,
`disjoint_train_ratio` edges are used as ground-truth labels for supervision
during training."* `RandomLinkSplit` also splits edges into train/val/test with no
edge overlap, and `is_undirected=True` prevents a reverse edge from leaking a
held-out forward edge across splits.

Transductive vs inductive (verified distinction): **transductive** link
prediction predicts links among a fixed set of nodes seen during training;
**inductive** link prediction must generalize to unseen nodes/graphs (fully
inductive = an entirely new graph). Our intra-city dev split (ADR-0009) is
**transductive** — one fixed city graph whose edges are split into
message/supervision roles. The Calgary→Edmonton evaluation is **fully inductive**
and lives in PHASE 13; it requires an inductive-capable encoder (GraphSAGE/GAT,
per the pipeline) but does not change the intra-city split mechanics decided here.

## Decision

Split edges into **message edges** (visible to message passing) and
**supervision edges** (held-out prediction targets), enforced disjoint, composed
with the ADR-0009 spatial blocks as follows:

- **Test/val supervision edges** are the real edges that fall inside the spatial
  **test/val** blocks. They are **never** placed in the message-passing input —
  at evaluation the encoder sees only train-region (and buffer-respecting)
  message edges, and is scored on reconstructing the held-out test-region links.
- **Training** uses a within-train message/supervision separation (the
  `disjoint_train_ratio` mechanism): a disjoint subset of train-region edges is
  held out as training-time supervision targets while the rest carry messages, so
  even during training the model never message-passes over its current targets.
- Edges in the **buffer** (ADR-0009) are excluded from the message-passing input
  used to predict a given test block, so boundary adjacency cannot leak.
- **Only `observed: true` attributes are eligible as supervision targets**
  (ADR-0006). A value the model would itself infer is never used to supervise it.

The result is a single, explicit leakage invariant: **message edges ∩ supervision
edges = ∅**, holding both within training and between the train message graph and
the val/test targets.

## Consequences

- `split.schema` (PHASE 2) must carry `message_edges[]` and `supervision_edges[]`
  with an **enforced empty intersection**; a `contracts` test will assert
  `message ∩ supervision = ∅` on every emitted split.
- This invariant is the concrete thing the PHASE 2 validator checks — it is the
  machine-checkable form of "the model must not see the answer."
- The split is transductive within a city; the inductive Calgary→Edmonton case
  reuses the same disjointness rules on a separate held-out graph in PHASE 13.

### Implementation note — torch-free, deterministic set partitioning

Although PyG's `RandomLinkSplit` / `disjoint_train_ratio` is the reference for the
*semantics* above, the split is implemented as **deterministic set partitioning
over edge ids — no torch**. Message/supervision are plain Python lists/sets:
message = train-region edges minus a held-out subset; supervision = val + test +
that held-out subset; the invariant is checked with `set.isdisjoint`. This is
correct because the operation is pure partitioning, not learning — it needs no
tensors or GPU. Doing it torch-free keeps the `torch >= 2.6` upgrade (ADR-0007)
parked until just before PHASE 4, so PHASE 2 has no ML dependency. The held-out
`disjoint_train_ratio` subset is selected with a NumPy RNG seeded from
`conf/split.yaml` `seed`, so the split is fully reproducible (verified: two runs
yield byte-identical message/supervision sets).

## Alternatives considered

- **No message/supervision separation** (use all edges for both message passing
  and supervision): rejected — direct target leakage; the model trivially "reads
  off" edges it is scored on.
- **Transductive vs inductive split:** for intra-city development we choose the
  **transductive** edge split (fixed graph, disjoint message/target edges), which
  matches how PyG `RandomLinkSplit` operates and is the right granularity for fast
  iteration. The inductive regime is deliberately reserved for PHASE 13 so that
  development and the hard generalization test stay separate.

## References

- **PyG `RandomLinkSplit` docs** — *verified.* `disjoint_train_ratio` (> 0.0)
  makes training edges not shared between message passing and supervision;
  `num_val`/`num_test` split with no edge overlap; `is_undirected=True` prevents
  reverse-edge leakage; `add_negative_train_samples`, `neg_sampling_ratio`
  (default 1.0) cover negatives (see ADR-0011).
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.transforms.RandomLinkSplit.html
- **Transductive vs inductive link prediction (literature survey)** — *verified.*
  Transductive = links among nodes observed in training; inductive = generalize to
  unseen entities/graphs (semi- vs fully-inductive). Grounds our "transductive
  intra-city dev split, inductive Calgary→Edmonton in PHASE 13" framing.
