# ADR 0021 — Distance-matched negatives + encoder-lift evaluation protocol

- Status: Accepted
- Date: 2026-07-09
- Amends: ADR-0011 (negative sampling); adds an evaluation protocol used from PHASE 4 on.

## Amendment (2026-07-09) — Hits@K / MRR / P@k use MIDRANK tie handling

The initial `rank_metrics` used **optimistic** tie handling — `rank = 1 + #(neg > pos)`,
counting only *strictly* greater negatives. For a model with continuous, mostly-unique
scores (SAGE, ~92% unique) this is fine. But for a model that emits many **tied** scores
it is badly inflated: the SEAL/DRNL diagnosis found SEAL produces only ~10–15% unique
scores (clumps of ~1,500 candidates at one value), and optimistic ranking credits a
tied positive as sitting *above* all ~1,500 negatives it ties with — inflating Calgary
SEAL Hits@20 to 0.078 when the fair value is 0.0075 (a 10× artifact).

**Fix:** Hits@K and MRR now use **midrank (average-rank)** tie handling —
`rank = 1 + #(neg > pos) + #(neg == pos)/2` — the standard, deterministic fair
convention; `precision_at_k` uses the expected top-k precision under random tie order
(proportional share of a straddling tie group). AUC/AP already handle ties correctly and
are unchanged; tie-free models (SAGE) barely move. All ranking numbers reported for the
encoder-lift / 3-tier comparison use this corrected metric.

## Context

PHASE-4 diagnosis (recorded in the project memory) established, on the real
artifacts, that our headline `val_AUC ≈ 0.80` is **reproduced to four decimals by
endpoint Euclidean distance alone** — the trained SAGE+HadamardMLP adds nothing the
distance feature does not already carry:

| split (real data) | model val_AUC | `endpoint_distance_m`-alone AUC |
|---|---|---|
| Calgary / val | 0.8005 | **0.8005** |
| Edmonton / val | 0.8030 | **0.8030** |

Two mechanisms cause this, both now measured:

1. **The negatives make distance a near-sufficient statistic.** Under ADR-0011's
   confined-but-random (easy+hard) sampler, positives (real road segments) and
   negatives have wildly different endpoint-distance distributions:

   | endpoint distance (Calgary) | median | mean | 99th pct |
   |---|---|---|---|
   | positives (real edges) | 16.7 m | 33 m | 232 m |
   | negatives (ADR-0011) | 288 m | 6 849 m | 34 641 m |

   A model can score AUC ≈ 0.80 with the trivial rule "far apart ⇒ no edge" — the
   documented **easy-negatives pitfall**: Li et al. show existing LP evaluation uses
   *"an unrealistic evaluation setting that uses easy negative samples,"* which
   inflates measured performance (HeaRT, arXiv:2306.10453, verified). This is the
   direct analogue of Aiyappa et al.'s finding that the standard edge-sampling
   procedure has *"an implicit bias toward high-degree nodes … a 'null' link
   prediction method based solely on node degree can yield nearly optimal
   performance"* (arXiv:2405.14985, verified) — for us the nuisance statistic that
   leaks is **endpoint distance**, not degree.

2. **The topological pair features are dead on this graph.** `common_neighbors` and
   `adamic_adar` score AUC = **0.5000** (both cities, val and test): **96.8 % of
   candidate pairs have zero common neighbors** — primal drive graphs are
   near-planar with near-zero clustering, so candidate endpoints almost never share
   a neighbor. Independently, Liang et al. show GNNs *"cannot effectively learn
   structural information related to the number of common neighbors between two
   nodes … due to the nature of set-based pooling of the neighborhood aggregation
   scheme"* — an **architectural** limitation they present as density-independent
   (arXiv:2411.14711, verified). For us the CN signal is absent in the **data** to
   begin with; the architectural result compounds it. (We do **not** claim
   2411.14711 is a sparsity result — it is not; that nuance is recorded here so the
   citation is not overstated.)

The remedy is the pattern in the verified literature: **remove a nuisance statistic
from the negatives by matching its distribution to the positives**, so no single
feature can separate the classes. Abuoda et al. state *"it is important to control
for the shortest-path distance when sampling pairs of nodes to form negative
examples, since the difficulty of prediction varies with the shortest-path
distance"* (arXiv:1902.06679, verified); Aiyappa et al. operationalize the same idea
for degree via a *"degree-corrected link prediction task."* We adapt this to our
metric geometry.

**Honesty note (unverified-as-standard):** a **Euclidean**-distance-matched negative
sampler for a road-network GNN link-prediction task is **not** an off-the-shelf,
independently-cited standard. Abuoda controls *graph/hop* distance, not Euclidean
distance; Aiyappa corrects *degree*. Our design is **sound by analogy** — the same
"match the leaking nuisance statistic" principle applied to endpoint Euclidean
distance — and is labelled as such, not attributed to a paper that did exactly this.

## Decision

1. **Distance-matched negative sampling (`neg_mode: distance_matched`).** Bin the
   role's positive edges by endpoint Euclidean distance (bin width
   `distance_match_bin_m`, `conf/split.yaml`); for each bin draw
   `round(neg_ratio × positives_in_bin)` negatives whose endpoint distance falls in
   the **same** bin. This makes the negative distance histogram match the positive
   one, so distance is no longer discriminative (target: `endpoint_distance_m`-alone
   AUC ≈ 0.5). All ADR-0011/0009/0020 guarantees are preserved: negatives stay
   **spatially confined** to their role region (ADR-0009), are **true non-edges**,
   **no self-loop**, **de-duplicated**, **node-pair-disjoint** from the message graph
   (ADR-0020, via the real-edge exclusion), and **seeded** (reproducible). The
   ADR-0011 confined-random sampler remains available as `neg_mode: random` for
   comparison.

2. **Encoder-lift evaluation protocol.** Alongside every model score, always report a
   **distance-only baseline** — ranking candidates by shorter endpoint distance
   (monotone-equivalent to a single-feature logistic regression, so AUC / AP /
   Hits@K / MRR are identical to the fitted-logistic version) — on the **same** split
   and the **same** negatives. The **headline number is the gap** `model −
   distance_only`, not the absolute score. This baseline is a permanent fixture of
   evaluation, not a one-off.

3. **Metric emphasis → Hits@K and MRR under hard negatives.** ROC-AUC is weak under
   imbalance / easy negatives; the community LP standard is ranking metrics. OGB uses
   **Hits@K** (ogbl-ppa Hits@100, ogbl-collab Hits@50, ogbl-ddi Hits@20) and **MRR**
   (ogbl-citation2 / -wikikg2 / -biokg) for its link-property-prediction
   leaderboards, reserving ROC-AUC for a single dataset (ogbl-vessel) (OGB docs,
   verified); HeaRT likewise evaluates with ranking metrics against hard negatives.
   We therefore **report Hits@K and MRR as primary** while continuing to report
   AUC/AP for continuity. Ranking is done per positive against the pooled role
   negatives (optimistic tie handling; documented in code).

## Consequences

- **`conf/split.yaml` gains `neg_mode` (default `distance_matched`) and
  `distance_match_bin_m`.** Flipping the default means splits → features → `.pt` must
  be **regenerated** before training; the on-disk `.npz`/`.pt` caches are stale until
  then (JSON split remains the source of truth, ADR-0007).
- **Scores will drop, and that is the point.** With distance neutralized and CN/AA
  dead, absolute AUC/AP fall toward the base rate; the honest signal is whatever the
  encoder recovers **above** the distance-only baseline.
- **Bins can under-fill.** At the very shortest distances most close node pairs are
  real edges, so some short bins cannot reach their negative target; the sampler
  fills best-effort, records per-bin shortfall, and the realized ratio may sit
  slightly below `neg_ratio`. The matched property is asserted on the **achieved**
  distribution.
- **Decision rule for the architecture ADR that follows (out of scope here):**
  - `model − distance_only ≈ 0` under matched negatives ⇒ the SAGE encoder is **not**
    contributing; reconsider features (Stage 1) or the GNN choice.
  - a **real, positive** gap that **survives the spatial split** (ADR-0009) ⇒ the
    encoder earns its keep and v2 (NCN direction) is justified.
- The `hard: bool` field on a negative (ADR-0011 schema) is retained; in
  `distance_matched` mode it records whether the pair is spatially proximate
  (distance ≤ `hard_negative_radius_m`) for auditability, rather than the
  easy/hard-sampler split.

## Alternatives considered

- **Keep ADR-0011 random negatives:** rejected — it is precisely the distance
  leakage that makes the encoder look good; the whole diagnosis says the number is
  inflated.
- **Only change metrics (adopt Hits@K/MRR) without fixing the negatives:** rejected —
  ranking metrics computed against easy negatives are still ranking against easy
  negatives; the leakage stays. Metric change and negative change are adopted
  together.
- **Drop negatives entirely / full-ranking evaluation** (score every non-edge in the
  region): the most faithful ranking setup but O(N²) per region (~10¹⁰ pairs/city) —
  intractable at our scale; sampled matched negatives are the tractable proxy.
- **Match a different nuisance statistic (degree, à la Aiyappa):** degree is not the
  leaking variable here (distance is, empirically); degree-matching is deferred.
- **Log-distance or quantile bins instead of fixed-width metres:** the positive
  distances are heavy-tailed (median ~16 m, max ~2.6 km), so fixed-width bins leave
  many empty tail bins (skipped cheaply) — acceptable, and fixed-width keeps the bin
  edges interpretable in metres. Quantile bins are a possible future refinement.

## References

- **HeaRT — Li, Shomer, Mao, Zeng, Ma, Shah, Tang, Yin, "Evaluating Graph Neural
  Networks for Link Prediction: Current Pitfalls and New Benchmarking," 2023.**
  *Verified* (arXiv abstract). Easy negatives give *"an unrealistic evaluation
  setting"* that inflates LP metrics; proposes hard heuristic negatives.
  https://arxiv.org/abs/2306.10453
- **Aiyappa, Wang, Kim, Seckin, Yoon, Ahn, Kojaku, "Implicit degree bias in the link
  prediction task," 2024.** *Verified.* Standard edge sampling is biased toward
  high-degree nodes; a *degree-only null* is nearly optimal; proposes a
  degree-corrected task — the analogue we adapt to endpoint distance.
  https://arxiv.org/abs/2405.14985
- **Abuoda, De Francisci Morales, Aboulnaga, "Link Prediction via Higher-Order Motif
  Features," 2019.** *Verified.* *"it is important to control for the shortest-path
  distance when sampling pairs of nodes to form negative examples."* Controls
  **graph/hop** distance (not Euclidean) — analogue, not identical.
  https://arxiv.org/abs/1902.06679
- **Liang, Ding, Li, Liang, Zhang, Wang, Chen, "Can GNNs Learn Link Heuristics? A
  Concise Review and Evaluation of Link Prediction Methods," 2024.** *Verified.*
  GNNs *"cannot effectively learn … the number of common neighbors … due to …
  set-based pooling"* — an architectural (not sparsity) limit; corroborates why CN/AA
  cannot be relied on.
  https://arxiv.org/abs/2411.14711
- **Open Graph Benchmark, link-property-prediction leaderboards.** *Verified.*
  Metrics: Hits@100 (ogbl-ppa), Hits@50 (ogbl-collab), Hits@20 (ogbl-ddi), MRR
  (ogbl-citation2 / -wikikg2 / -biokg), ROC-AUC only for ogbl-vessel — the basis for
  the Hits@K/MRR emphasis.
  https://ogb.stanford.edu/docs/leader_linkprop/
- **This project:** memory `val-ranking-distance-dominated`; ADR-0009 (spatial
  holdout), ADR-0010/0020 (message/supervision + node-pair disjointness), ADR-0011
  (negative sampling, amended here), ADR-0015/0016 (feature strategy / leakage),
  ADR-0018/0019 (model / training).
