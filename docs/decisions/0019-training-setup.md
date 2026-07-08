# ADR 0019 — Training setup (PHASE 4): loss, metrics, batching, firewalls

- Status: Accepted
- Date: 2026-07-08

## Context

Training the PHASE-4 link-prediction model (ADR-0018). Link prediction is severely
class-imbalanced (~N² possible node pairs, few real edges); PHASE 2c gives us
**spatially-confined negatives at 1:1** (ADR-0011), so the *training* balance is
controlled, but the metrics must still be imbalance-honest. Training must scale to
~240k-node graphs, and torch is now **≥2.6** (ADR-0007, resolved) so the `.pt` PyG
`Data` cache is unblocked.

## Decision

- **Loss — binary cross-entropy** (`BCEWithLogitsLoss`) over positive (supervision)
  and negative (PHASE-2c) candidate edges, with **class weighting** (`pos_weight`)
  as a knob should the realized ratio drift from 1:1. LP is framed as binary
  classification of candidate edges, for which BCE-with-negative-sampling is the
  standard objective (the convention used by PyG's LP examples and the NCN/Flashlight
  line; treated here as standard, not novel).
- **Metrics — AUC, AP (average precision / PR-AUC), Precision@k.** Accuracy is
  **rejected under imbalance** — this cross-references the project framing and
  **ADR-0011**, which already fixed *"AUC, PR-AUC, Precision@k, never accuracy."*
  Evaluation runs on the **PHASE-2 spatial test split** for honest, leakage-safe
  scores.
- **Batching — PyG `LinkNeighborLoader`** (neighbor sampling from edge-level inputs;
  *verified* against installed PyG 2.6.1). It *"allows for mini-batch training of GNNs
  on large-scale graphs where full-batch training is not feasible."* Verified params
  we rely on: **`num_neighbors`** (per-hop fanout, e.g. `[10, 10]` for 2 hops),
  **`edge_label_index`** / **`edge_label`** (the candidate pairs + labels), and
  `neg_sampling` / `neg_sampling_ratio`; the **batch size** is passed via the loader
  `batch_size` kwarg (to the underlying data loader, not a named `__init__` param).
- **Firewall (carries ADR-0010/0016 into training):** the loader's graph
  (`edge_index`) is the **message edges only**; the **supervision + negative** edges
  are the `edge_label_index` targets and are **never** in message passing. We supply
  our own PHASE-2c negatives (fixed, spatially confined) rather than random
  `neg_sampling`, so the negatives stay leakage-safe. Neighbor sampling therefore
  only ever expands over message edges.
- **Reproducibility (CLAUDE.md):** all RNG (init, sampler, shuffling) seeded from
  `conf/train.yaml`; a twice-run must match within tolerance.

## Implementation note — pyg-lib prerequisite (verified 2026-07-08)

`LinkNeighborLoader`'s neighbor sampling requires a compiled backend
(`pyg-lib` or `torch-sparse`); without one it raises
`ImportError: 'NeighborSampler' requires either 'pyg-lib' or 'torch-sparse'`. This is
the "compiled extras" ADR-0007 anticipated. A compatible wheel exists and is adopted:
`pyg-lib==0.5.0+pt26` (cp311, macОS-arm64 `universal2`, built for torch 2.6), installed
from the PyG wheel index (`-f https://data.pyg.org/whl/torch-2.6.0+cpu.html`) — it is
not on PyPI, so it stays out of the hard `[ml]` pins and is a documented install step.
The batching design (neighbor sampling over message edges only) is unchanged.

## Consequences

- Defines `conf/model.yaml` (encoder dims/layers/dropout/aggregation, decoder MLP
  dims, pair-feature inputs) and `conf/train.yaml` (lr / schedule / epochs /
  early-stop, neighbor-sampling fanout, batch size, `pos_weight`, seed, metric set).
- **`.npz → PyG `Data` `.pt`** conversion happens **here in PHASE 4** (now unblocked
  by torch≥2.6, ADR-0007): the PHASE-3 `.npz` matrices become `Data(x, edge_index,
  edge_attr)` with `edge_index = message edges`, and the candidate pairs/labels feed
  `edge_label_index`. JSON/`.npz` stay the source of truth; `.pt` is the derived cache.
- **`prediction.schema` (next step, not built here):** the model's output — candidate
  edge probabilities `{u, v, score, is_hard?}` — will get a JSON-Schema contract
  mirroring the others, so predictions pass `contracts.validate`. Noted as the
  immediate follow-on; not implemented in this ADR-only task.

## Alternatives considered

- **Full-batch training** — *rejected.* 240k nodes + their features do not fit
  comfortably in memory for full-graph message passing;
  `LinkNeighborLoader` mini-batching is the scalable path (verified purpose above).
- **Non-weighted BCE** — *rejected* as the sole option; `pos_weight` is retained as a
  knob for imbalance if the realized positive:negative ratio drifts from 1:1.
- **Accuracy as a metric** — *rejected* under imbalance (ADR-0011 / project framing).
- **Random negative sampling at train time** (`neg_sampling` in the loader) — *not
  used for the leakage-safe targets*: we pass the fixed PHASE-2c spatially-confined
  negatives instead, so a negative never crosses the spatial buffer (ADR-0011).

## References

- **PyG `LinkNeighborLoader`** — *verified against installed PyG 2.6.1* — link-level
  neighbor-sampling loader for mini-batch LP on large graphs; params `num_neighbors`,
  `edge_label_index`, `edge_label`, `neg_sampling`/`neg_sampling_ratio`.
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.loader.LinkNeighborLoader.html
- **ADR-0011** (confined negatives; the AUC/PR-AUC/Precision@k metric set, accuracy
  rejected), **ADR-0010/0016** (message-graph-only firewall), **ADR-0007** (torch≥2.6,
  `.pt` cache unblocked), **ADR-0018** (the model these settings train).
