# ADR 0009 — Spatial holdout split (intra-city, not random)

- Status: Accepted
- Date: 2026-06-30

## Context

Road attributes are strongly spatially autocorrelated: adjacent roads tend to
share similar lane counts, speed limits, and class. A random train/val/test
split places geographically adjacent (hence statistically dependent) edges on
both sides of the split, letting the model "sneak preview" test-region structure
through that autocorrelation and producing over-optimistic scores. This is the
leakage that separates a credible link-prediction system from a misleading one.

Verified magnitude of the effect:

- **Ploton et al. (2020)** evaluated a random forest predicting forest biomass:
  random splits suggested good predictive skill, while spatial cross-validation
  suggested **no predictive skill** — the gap was entirely leakage from
  insufficient spatial separation between train and test.
- The spatial-CV literature (e.g. the `blockCV` line of work) is built precisely
  because non-spatial validation is optimistically biased under autocorrelation.

This ADR covers **intra-city** spatial splitting — the primary dev/eval split
within each of our two city graphs (Calgary, Edmonton). **Inter-city**
generalization (train Calgary → evaluate Edmonton) is a separate, fully-inductive
concern handled in PHASE 13 (and see ADR-0010 for the transductive/inductive
distinction); it is referenced here but not decided here.

## Decision

Use **intra-city spatial holdout**, not random split.

- Partition each city graph into **spatially disjoint blocks**, then assign whole
  blocks to train / val / test so that geographically adjacent roads do not
  straddle the split. Two verified blocking techniques from `blockCV` are
  candidates: **spatial blocking** (a grid of spatial blocks, `cv_spatial`) and
  **k-means clustering of node coordinates** (`cv_cluster`, which adapts to
  irregular study-area shapes and yields exactly k partitions). We adopt
  coordinate-space blocking; block granularity is chosen so each block is large
  relative to the local autocorrelation range (many blocks per city, each
  containing many roads) so that train/test are genuinely independent yet each
  split still covers diverse urban fabric.
- Adopt a **buffer zone** between train and test blocks. Buffered cross-validation
  is a verified method (`blockCV`'s `cv_buffer`, a buffered leave-one-out form):
  edges within a set distance of a test block's boundary are dropped from
  training so boundary adjacency cannot leak across the split.
- For the first iteration we use a **single spatial holdout** (one train/val/test
  partition per city), not full k-fold spatial CV — cheaper to iterate on while
  still leakage-safe; k-fold spatial CV is a later robustness upgrade.

## Consequences

- Reported scores will be **lower** than a random split would show, and that
  lower number is the honest one. This is the intended firewall and feeds the
  PHASE 13 "honest gap report".
- `split.schema` (PHASE 2, not built here) must encode: `strategy =
  "spatial_holdout"`, a per-node/per-edge **block assignment**, the train/val/test
  role per block, and the buffer distance used.
- The buffer drops some near-boundary edges from training (a small data cost) in
  exchange for removing boundary leakage — an explicit, documented trade-off.
- This split is the substrate the message/supervision split (ADR-0010) and
  negative sampling (ADR-0011) sit inside: those two operate **within** the blocks
  defined here, so spatial regions, message/target roles, and negatives all
  respect the same boundaries (see ADR-0010/0011 for the composition).

## Alternatives considered

- **Random split:** rejected — leakage and over-optimism under spatial
  autocorrelation; Ploton et al. (2020) show it can manufacture apparent skill
  where none exists.
- **Inter-city-only split (Calgary↔Edmonton):** too coarse for day-to-day
  iteration — it defers all development signal to the PHASE 13 inductive test. Used
  there, not as the dev split.
- **k-fold spatial CV vs single holdout:** k-fold gives lower-variance estimates
  but multiplies training cost; we take a single spatial holdout first and treat
  k-fold spatial CV as a later upgrade.

## References

- **Ploton et al. (2020), Nature Communications** — *verified.* Random splits
  indicated predictive skill; spatial CV indicated none — leakage from
  insufficient train/test separation under spatial autocorrelation.
  (Surfaced and corroborated across the spatial-CV literature below.)
- **Valavi et al. (2019), "blockCV", Methods in Ecology and Evolution** —
  *verified.* Spatially/environmentally separated folds for k-fold and LOO CV;
  provides `cv_spatial` (grid blocks), `cv_cluster` (k-means clustering of
  coordinates), and `cv_buffer` (buffered LOO) — the named techniques this ADR
  builds on.
  https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.13107
- **Wadoux et al. (2021), "Spatial cross-validation is not the right way to
  evaluate map accuracy", Ecological Modelling** — *verified; cited as honest
  counterpoint.* Argues spatial CV can be pessimistically biased for *design-based
  map-accuracy estimation* (where probability sampling is preferable). Our use
  case is different — leakage-safe **model development and comparison**, not
  design-based accuracy estimation — so the leakage-avoidance rationale applies;
  we note the debate rather than ignore it.
  https://www.sciencedirect.com/science/article/abs/pii/S0304380021002489
