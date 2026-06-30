# ADR 0011 — Negative sampling for link prediction

- Status: Accepted
- Date: 2026-06-30

## Context

Link prediction is extremely class-imbalanced: the number of possible node pairs
grows as ~N² (N(N-1)/2 undirected), while real edges are a tiny fraction of that
— for our city graphs ~200–265k real edges among ~10¹⁰-scale possible pairs. The
model is therefore trained and evaluated against **sampled** negatives (non-edges),
and the choice of negatives shapes what it learns.

Verified standard practice:

- PyG provides `negative_sampling`, which *"samples random negative edges of a
  graph given by edge_index"* (i.e. sampled non-edges), and
  `structured_negative_sampling`, which *"samples a negative edge (i,k) for every
  positive edge (i,j)"* — a structured/harder negative that shares an endpoint
  with a real edge.
- A **1:1** positive:negative convention is the PyG default
  (`RandomLinkSplit`/`neg_sampling_ratio = 1.0`); the ratio is a tunable knob, not
  a fixed law.

The danger with naive negatives: uniformly random non-edges are dominated by
node pairs that are far apart in space, so a model can score well by learning the
trivial rule "far apart ⇒ no edge" without learning real road topology.

## Decision

- **Positives** = real (observed) edges; **negatives** = sampled non-edges at a
  **configurable ratio** (default 1:1, the verified PyG convention), recorded in
  the split.
- Add a **hard-negative** component: node pairs that are **spatially proximate but
  unconnected** (structural near-misses). This forces the model past "distance ⇒
  no edge" and onto genuine topological cues — the verified `structured_/`
  hard-negative idea, specialized to our spatial setting and motivated by the same
  autocorrelation that drives ADR-0009.
- **Respect the spatial split (ADR-0009) and message/supervision split
  (ADR-0010).** Negatives for a given block are sampled **within that block's
  region**: a test negative is a non-edge whose endpoints lie in the test region,
  never crossing the buffer or drawing on train-region structure. Sampling
  negatives across the boundary would reintroduce exactly the leakage the spatial
  split exists to prevent.

## Consequences

- `split.schema` (PHASE 2) carries `negatives[]` with a `hard: bool` flag per
  negative and records the positive:negative `ratio` and the hard-negative
  strategy/parameters, so the sampling is reproducible and auditable.
- Evaluation must use imbalance-appropriate metrics — **AUC, PR-AUC,
  Precision@k**, never accuracy — already decided in the project framing
  (README "Task & metrics"); negatives feed those metrics, and the hard-negative
  share makes them honest.
- Negative sampling is the third member of the leakage-safe triad: spatial blocks
  (ADR-0009) say **where** pairs may come from, the message/supervision split
  (ADR-0010) says **which** edges are inputs vs targets, and this ADR says **how**
  non-edge targets are drawn — all confined to the same regions, so none of the
  three reintroduces leakage.

### Implementation note — definitions, confinement, torch-free determinism

These specifics are fixed here so they live durably, not just in run output:

- **"Spatially proximate" (hard negative)** = the two endpoints are within
  `hard_negative_radius_m` (default 500 m, `conf/split.yaml`) in the projected
  metric space and have **no real edge** between them. We take the *nearest*
  unconnected neighbours of sampled anchors (grid-hashed lookup), so a hard
  negative is a genuine near-miss, not a random pair that happens to be close.
- **Easy negatives** = random non-adjacent node pairs within the region.
- **Spatial confinement** is enforced by drawing both endpoints from the same
  role region — specifically from the endpoints of that role's edges, which are
  all non-buffer, same-role nodes. A negative therefore never spans train↔test
  nor crosses the buffer. `block_id` records the block of endpoint `u` (nearest
  centroid) for auditability.
- **Validity:** every negative is a true non-edge (checked against the real edge
  set), never a self-loop, and de-duplicated.
- **Torch-free & deterministic:** this is combinatorial sampling over node pairs,
  not learning, so it is implemented with seeded NumPy/Python — no torch (the
  `torch >= 2.6` upgrade stays parked for pre-PHASE-4, ADR-0007). All sampling
  uses the shared `conf/split.yaml` `seed`, so two runs yield byte-identical
  `negatives[]` (verified). PyG's `negative_sampling` /
  `structured_negative_sampling` are the cited semantic basis; we do not call them.

## Alternatives considered

- **Uniform-random negatives only:** simplest, and a reasonable baseline, but
  easy (mostly far-apart) negatives inflate scores and under-train topology. Kept
  as the configurable default share alongside, not instead of, hard negatives.
- **All-pairs (no sampling):** intractable at ~N² (~10¹⁰ pairs per city) and
  pointlessly imbalanced; rejected.
- **Only hard negatives:** would over-focus on near-misses and distort the base
  rate the metrics assume; we mix a configurable share of hard with random rather
  than going all-hard.

## References

- **PyG `negative_sampling` / `structured_negative_sampling` utilities** —
  *verified.* `negative_sampling` samples random non-edges from `edge_index`;
  `structured_negative_sampling` draws a negative `(i,k)` for every positive
  `(i,j)` — the verified mechanism for structured/hard negatives.
  https://pytorch-geometric.readthedocs.io/en/latest/modules/utils.html
- **PyG `RandomLinkSplit` `neg_sampling_ratio` (default 1.0)** — *verified.*
  Establishes the 1:1 positive:negative default we adopt as the configurable
  starting ratio.
  https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.transforms.RandomLinkSplit.html
- *Note:* the "spatially proximate hard negative" specialization is our design
  choice, grounded in the ADR-0009 autocorrelation rationale and the verified
  structured-negative mechanism above; it is not attributed to a specific external
  paper (no such source was independently verified for this task).
