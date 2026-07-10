# ADR 0025 — SEAL scalability: small-h + sampled enclosing subgraphs

- Status: Accepted
- Date: 2026-07-09
- Depends on: ADR-0024 (SEAL/DRNL is the proposed method). Defines `conf/seal.yaml`.
  No SEAL code yet.

## Context

SEAL (ADR-0024) extracts an enclosing subgraph **per candidate** via a 2× h-hop search
and runs a GNN on each. This is the make-or-break practical decision at our scale:
~242k nodes and **~74k–114k candidates per city** (Calgary 147,986 candidates =
73,993 pos + 73,993 neg; Edmonton 114,288). A naïve per-candidate BFS + subgraph GNN is
an O(candidates × subgraph) cost, and enclosing-subgraph sizes are highly irregular —
exactly the blow-up class we have repeatedly guarded against (the O(N²)/wedged-run
lesson).

Verified grounding:

- **The scalability problem is real and named.** ScaLed states that subgraph LP methods
  *"do not scale well to large graphs as extraction and operation on enclosing subgraphs
  are computationally expensive, especially for large graphs"* (Louis, Jacob,
  Salehi-Abari, 2022, arXiv:2206.12004, *verified*).
- **The remedy is sampling the subgraph.** ScaLed *"takes multiple random walks from a
  target pair of nodes, then operates on the sampled enclosing subgraph induced by all
  visited nodes ... can scale to larger graphs with much less overhead while maintaining
  high accuracy"* (*verified*).
- **Small h suffices.** The SEAL paper empirically finds *"the performance typically does
  not increase after h ≥ 3"* (arXiv:1802.09691, *verified from full text*), so h = 1 or 2
  is the right regime — and road missing-links are inherently local (a hole is a
  short-range detour, ADR-0022), reinforcing small h.

## Decision

Bound SEAL's cost with explicit, config-driven caps:

1. **Small h** — `h = 2` (fallback `h = 1`), never ≥ 3. Justified by SEAL's "no gain
   after h ≥ 3" and the local nature of road missing-links.
2. **Sampled enclosing subgraphs** — ScaLed-style: cap each subgraph at
   `max_subgraph_nodes`; when the h-hop ball exceeds it, sample via `num_walks` random
   walks of `walk_length` from the two targets (seeded) and take the induced subgraph.
   This bounds the high-variance subgraph size to a constant.
3. **Batched extraction with a hard cap** — process candidates in batches; every subgraph
   is ≤ `max_subgraph_nodes`, so a batch's cost is bounded and predictable.
4. **A hard time/memory guard, not a grind.** Extraction cost is O(candidates ×
   max_subgraph_nodes); on a ~2.7-degree planar graph an h=2 ball is ~tens of nodes, well
   under the cap, so this is cheap and bounded. If real extraction ever exceeds a sane
   budget, **cap harder / sample fewer** — never wait out a wedged run (read the log once,
   diagnose; CLAUDE.md).

DRNL labels are integers that grow with distance; cap them at `drnl_label_cap` (labels ≥
cap share one bucket) so the label-embedding table is bounded. The subgraph GNN
(`conf/seal.yaml`) is small (few layers, modest width) with a graph-level pooling to one
logit. Torch/PyG live in the `[ml]` path; `data`/`split`/`features` and the gate stay
torch-free.

## Consequences

- Defines **`conf/seal.yaml`**: `h`, `max_subgraph_nodes`, sampling strategy + params
  (`num_walks`, `walk_length`), `drnl_label_cap`, subgraph-GNN dims/layers/pooling,
  `seed` — every field's origin documented (no magic numbers).
- SEAL emits **prediction.schema-valid** outputs, evaluated with the ADR-0021 encoder-lift
  protocol (AUC/AP + Hits@K/MRR), on the same leakage-safe test split.
- **Training is again the user's to run** (long job). The SEAL script MUST carry the same
  step-by-step streaming logs (startup counts + device, per-N-candidate/epoch progress,
  flush) and the "progressing vs wedged" discipline (ADR-0019); the implementer hands over
  the exact command, and does not run training.

## Alternatives considered

- **Full h-hop, no sampling** — rejected; unbounded subgraph size → the blow-up ScaLed
  documents.
- **h ≥ 3** — rejected; SEAL shows no accuracy gain past h ≥ 3, and road missing-links are
  local, so the extra hops only cost.
- **Precompute all enclosing subgraphs to disk** — noted trade-off: saves recompute across
  epochs but adds large gitignored cache + I/O; deferred (recompute-with-cap is simpler and
  the caps make extraction cheap). Revisit if extraction dominates training time.
- **CPU-only naïve SEAL** — rejected; the point of the caps is to keep per-subgraph work
  constant so the method is tractable regardless of device.

## References

- Louis, Jacob, Salehi-Abari, "Sampling Enclosing Subgraphs for Link Prediction" (ScaLed),
  2022. *Verified (SEAL extraction cost on large graphs; random-walk subgraph sampling).*
  https://arxiv.org/abs/2206.12004
- Zhang & Chen, "Link Prediction Based on Graph Neural Networks" (SEAL), NIPS 2018.
  *Verified ("performance typically does not increase after h ≥ 3").*
  https://arxiv.org/abs/1802.09691
- Project: ADR-0024 (SEAL/DRNL proposed method), ADR-0019 (streaming-log/wedged-run
  discipline), ADR-0022 (locality of road missing-links).
