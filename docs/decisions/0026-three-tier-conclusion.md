# ADR 0026 — Conclusion: the 3-tier result (baseline → SAGE → SEAL)

- Status: Accepted
- Date: 2026-07-09
- Closes the model-comparison arc: ADR-0018/0019 (SAGE), 0021 (matched negatives +
  encoder lift), 0022 (stretch), 0023 (val/test message graph), 0024/0025 (SEAL/DRNL).

## Context

We built a leakage-safe link-prediction pipeline for OSM missing-road inference —
spatial holdout (ADR-0009), message/supervision split at node-pair granularity
(ADR-0010/0020), spatially-confined **distance-matched** negatives (ADR-0021),
message-graph-only structural features (ADR-0016/0022), and an inference-time message
graph for val/test (ADR-0023) — specifically so we could **honestly** compare three
tiers for the same task: a geometric **baseline**, a **classic** node-based GNN
(GraphSAGE + HadamardMLP), and a **proposed** link-level method (SEAL/DRNL). All numbers
below come from one consistent post-ADR-0023 run, evaluated on each city's leakage-safe
spatial **test** split with **midrank tie handling** (ADR-0021 amendment). Calgary is the
dev city and Edmonton a second independent city; both are **intra-city** spatial-holdout
experiments (not cross-city transfer — that is PHASE-13 future work), so "both cities"
means the finding **replicates across two independent graphs**.

## Result (our artifacts: `predictions_{sage,seal}_{city}`, corrected metric)

| tier | method | Calgary AUC | Edmonton AUC | Calgary Hits@20 | Edmonton Hits@20 | Calgary MRR | Edmonton MRR |
|---|---|---|---|---|---|---|---|
| baseline | raw endpoint distance | 0.532 | 0.538 | 0.033 | 0.079 | 0.012 | 0.031 |
| baseline | **stretch** (on-graph ÷ straight-line) | 0.691 | 0.710 | 0.046 | 0.096 | 0.024 | 0.059 |
| classic | **GraphSAGE + HadamardMLP** | **0.851** | **0.870** | **0.071** | **0.119** | **0.035** | **0.067** |
| proposed | SEAL / DRNL | 0.849 | 0.860 | 0.0075 | 0.0019 | 0.004 | 0.005 |

Score diversity (why the ranking gap): unique-score fraction — raw_dist 100 %, stretch
98 %, **SAGE 100 %, SEAL 16 % (Calgary) / 11 % (Edmonton)**.

Read: `stretch − raw_dist ≈ +0.16 AUC`; `sage − stretch ≈ +0.16 AUC`; **`sage − seal`:
AUC a near-tie (−0.002 / −0.010) but ranking decisively in SAGE's favour** (Hits@20
0.071 vs 0.008, 0.119 vs 0.002).

## The finding (the intellectual core)

**Road missing-links are long on-graph detours** — a hole is a pair that is close in
straight-line but far along the existing graph. Measured: the **test-positive on-graph
distance median is 750 m — the search cutoff — with 96–98 % of positives capped** (their
endpoints are not connected within the local search radius). Every local-structure method
failed on this by the **same mechanism, three times**:

1. **CN / Adamic-Adar are dead** (AUC 0.500; 96.8 % of candidate pairs have zero common
   neighbours) — near-planar road graphs have no triangles for common-neighbour heuristics
   to exploit (ADR-0021/0022).
2. **Raw Euclidean distance is weak** under matched negatives (~0.53) — straight-line
   geometry alone does not see the detour (ADR-0021).
3. **SEAL/DRNL underperforms on ranking** — its h=2 enclosing subgraph cannot reach the
   detour, so DRNL collapses to `{target=1, everything-else=0}` (max-label median 1),
   many candidates get identical tiny labeled subgraphs, and scores **tie** (11–16 %
   unique) → ranking collapses (ADR-0024/0025).

The signal that works is the **detour captured as a scalar — stretch** — with a
node-based GNN (SAGE) learning a further +0.16 AUC beyond it. This is a **"right tool for
the problem" result:** a domain-informed simple feature plus a classic node GNN beats the
complex link-level SOTA, because the SOTA's local-structure inductive bias (short paths,
common neighbours, small enclosing subgraphs) is **mismatched** to long-detour road holes.

## Decision / recommendation

- **Ship SAGE + the stretch feature** as the model. The geometric **detour (stretch) is
  the primary signal**; the node GNN earns its keep on top of it (both AUC and real,
  tie-free ranking, replicated across two cities).
- **SEAL/DRNL is not worth its cost here** — extraction + subgraph machinery for a model
  that ties on AUC and loses on ranking. Not broken, just not better on this data.
- Keep the full leakage-safe evaluation protocol (matched negatives, val/test message
  graph, midrank ranking metrics, distance/stretch baselines) as the standing bar any
  future model must clear.

## Caveats (stated honestly)

- **Absolute ranking is low** (Hits@20 ≈ 0.07–0.12 for the winner). Road link prediction
  is genuinely hard under honest, distance-matched negatives — consistent with the
  easy-negative-inflation literature (HeaRT, ADR-0021). The 3-tier *gaps* are the
  trustworthy comparison, not the absolute magnitudes.
- **AUC is a near-tie between SAGE and SEAL.** SEAL is not broken; it simply does not beat
  the node-based encoder here, and its ranking is hurt by score ties.
- **One proposed method, one scale.** We tested SEAL at h=2 (ADR-0025: SEAL shows no gain
  past h≥3, and larger h explodes the subgraph on planar graphs). We did **not**
  exhaustively tune; a larger-h ablation would confirm — but the detour mismatch is
  structural and likely persists.
- **Two intra-city experiments, not cross-city transfer.** The unseen-city showdown (train
  Calgary → test Edmonton, PHASE 13) is future work.

## Methodological finding worth recording

Our **own evaluation code** inflated SEAL's ranking before we caught it: `rank_metrics`
used optimistic tie handling, which credits a tied positive as ranked *above* all
negatives it ties with. On SEAL's heavily-tied scores this manufactured a fake "40×
Calgary ranking win" (Hits@20 0.078 vs the fair 0.008). Diagnosing it (and the stale
pre-ADR-0023 baseline it was compared against) and switching to midrank tie handling
(ADR-0021 amendment) was what made the table above trustworthy. **Evaluation-code
correctness mattered as much as model choice** — a reminder to verify the ruler, not just
the thing measured.

## Future work (scoped, not done here)

- **Per-city checkpoints** — ~~`train.py`/`train_seal.py` write one city-less checkpoint
  file, so the second city overwrites the first~~ **DONE** (reproducibility task):
  `train.py`→`checkpoint_{city}.pt`, `train_seal.py`→`checkpoint_seal_{city}.pt`, guarded
  by `test_per_city_checkpoint_names_do_not_overwrite`; library defaults stay city-less.
- **GPS-trajectory detour evidence** — the industry signal for road holes; our stretch is
  the structural proxy for it (ADR-0022 deferred it — no trajectory data).
- **Larger-h SEAL ablation** and **`stretch_cutoff_m` tuning** (750 m caps 96–98 % of
  positives; a larger cutoff/h might raise stretch and reduce SEAL ties, at cost).
- **PHASE 13 unseen-city transfer** (train Calgary → test Edmonton) and the attribute
  head.

## References

- Our artifacts: `predictions_{sage,seal}_{calgary,edmonton}_2026-06-29.json`, evaluated
  with the corrected `eval.metrics` (midrank) via the ADR-0021 encoder-lift protocol.
- ADR-0021 (matched negatives + encoder lift, + midrank tie-handling amendment), ADR-0022
  (stretch), ADR-0023 (val/test message graph), ADR-0024/0025 (SEAL/DRNL + scalability);
  memories `val-ranking-distance-dominated`, `message-graph-empty-in-val-test`,
  `seal-ranking-is-tie-artifact`.
- External anchors (verified in the cited ADRs): HeaRT (arXiv:2306.10453), Distance
  Encoding (2009.00142), SEAL (1802.09691), Labeling Trick (2010.16103), NCN (2302.00890),
  ScaLed (2206.12004).
