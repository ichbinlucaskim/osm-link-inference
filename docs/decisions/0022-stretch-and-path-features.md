# ADR 0022 — Planar-graph pair features: local stretch + truncated Katz

- Status: Accepted
- Date: 2026-07-09
- Amends: ADR-0015 (feature strategy). Feeds the ADR-0021 encoder-lift experiment.

## Context

Stage 0 (ADR-0021) established two facts on the real graphs:

1. **The topological pair features are dead.** `common_neighbors` and `adamic_adar`
   score AUC = 0.5000 on val/test (both cities): **96.8 % of candidate pairs have zero
   common neighbors** — primal drive graphs are near-planar with near-zero clustering.
2. **Raw endpoint distance was the whole model, and it is weak.** The SAGE model's
   ranking equalled `endpoint_distance_m`-alone to four decimals; under distance-matched
   negatives that single feature drops to **AUC ~0.55–0.58**. So the model had no
   structural signal beyond a now-weak geometric one.

The missing-road signal in the road-network literature is **not** raw Euclidean distance
but **local stretch / detour** — network shortest-path distance ÷ straight-line distance.
A missing link is exactly a pair whose endpoints are close as the crow flies but far
along the existing graph (you must currently detour around the hole).

Verified grounding (each fetched; honesty notes where a source could not be
machine-verified in this environment):

- **Distance Encoding** (Li, Wang, Wang, Leskovec, *NeurIPS 2020*, arXiv:2009.00142) —
  *verified.* DE *"captures the distance between the node set whose representation is to
  be learned and each node in the graph,"* with distance measures including *"shortest
  path distance or generalized PageRank scores."* This is the theoretical basis for
  pair-aware **shortest-path** and **PageRank/Katz** features (standard GNNs cannot
  recover them from node embeddings alone).
- **SEAL** (Zhang & Chen, *NIPS 2018*, arXiv:1802.09691) — *verified.* Learns link
  heuristics by *"extracting a local subgraph around each target link"* — i.e. the
  predictive signal is pair-local structure, which our current encoder does not encode.
- **Katz index** (Liben-Nowell & Kleinberg; def. via the *Link prediction* literature) —
  *verified.* Katz sums walk counts over all lengths, `∑_k α^k (A^k)_{uv}`, and so
  *"predict[s] links between nodes lacking common neighbors — a significant advantage in
  sparse network structures."* Precisely the property we need: a path feature that is
  **nonzero even when CN = 0** (its first surviving term for a non-adjacent CN-0 pair is
  the length-3 walk count).
- **Funke, Schirrmeister & Storandt, "Automatic Extrapolation of Missing Road Network
  Data in OpenStreetMap," MUD@ICML 2015** (CEUR-WS Vol-1392, pp. 27–35) — title/venue
  *verified* (dblp, CEUR). It is the road-domain precedent for using topological
  gap-features (secondary sources report *"local stretching"* among its features). The
  **primary PDF was not machine-readable in this environment**, so the specific
  local-stretch-as-feature claim is reported-but-not-primary-verified; the *concept* is
  independently verified via Distance Encoding and the Katz sparse-graph result above.
- **Detour coefficient (route-distance ÷ straight-line) as an industry signal** — a
  known routing/telematics quantity, but **no specific patent (number, assignee,
  inventors) was verified** in this environment. It is named here only as an analogue;
  nothing about a patent is asserted (no fabrication).

## Decision

Add candidate-pair features computed on the **message graph only** (the ADR-0016/0020
leakage firewall — a candidate's own edge is never in the message graph, so its
shortest path is a genuine detour, which we assert). Replace the dead CN/AA as the
primary structural signal:

1. **`on_graph_distance_m`** — weighted shortest-path distance (edge weight = `length_m`)
   between the candidate endpoints on the message graph, via a **bounded** Dijkstra
   (cutoff `stretch_cutoff_m`). No path within the cutoff (beyond radius, or the
   held-out edge was a bridge whose removal disconnects the pair) ⇒ capped at the cutoff
   — itself a strong "missing bridge" signal.
2. **`stretch`** — `on_graph_distance_m / max(euclidean, min_euclidean_m)` — the core
   missing-road signal (high stretch + low Euclidean ⇒ likely missing link). `stretch`
   ≈ 1 for a pair already well-connected on-graph; large for a genuine hole.
3. **`katz_trunc`** — truncated Katz index on the message graph,
   `β²·CN + β³·L3`, where `L3 = Σ_{a∈N(u)} |N(a) ∩ N(v)|` is the length-3 walk count
   (exactly `(A³)_{uv}` for a non-adjacent pair). This is the **path heuristic that
   survives CN = 0** — its length-2 term (CN) is ~0 here, so the length-3 term carries
   it. Truncated at L = 3 (β small, standardized downstream), so O(candidates ·
   degree²), **not** a matrix power / O(N²) blow-up. Chosen over rooted PageRank because
   Katz is verified for the CN-0 sparse case and is cheap in closed form here (PageRank
   would need a per-source power iteration; DE notes both are valid distance measures).

`endpoint_distance_m` (raw Euclidean) is **kept but demoted** — it remains a model input
and is the reference baseline in the encoder-lift eval. `common_neighbors` /
`adamic_adar` are **dropped** as standalone features: they are provably ~0.5 AUC here,
and CN survives inside `katz_trunc` as its (near-zero) length-2 term, so nothing is lost.

New pair-feature vector: `[endpoint_distance_m, on_graph_distance_m, stretch,
katz_trunc]` (pair_dim 3 → 4).

## Consequences

- `conf/features.yaml` gains `stretch_cutoff_m`, `min_euclidean_m`, `katz_beta`,
  `katz_max_len`. `features.schema` is unchanged structurally (pair-feature names are
  free-form); its descriptions are updated to list the new features. Regenerate
  features → `.pt` for both cities (still on the ADR-0021 matched negatives).
- **Scale is bounded, not O(N²)** (the earlier lesson): Dijkstra is run **once per
  unique source node**, reused across all that source's candidates, and hard-capped by
  `stretch_cutoff_m`, so each search touches only a local ball. `katz_trunc` uses only
  local adjacency (a few set intersections per candidate).
- The **encoder-lift protocol (ADR-0021) gains a third column.** It now reports
  **raw-distance-only**, **stretch-only** (single feature), and **model** (SAGE + all
  pair features), with two gaps: `stretch − raw_dist` (is stretch the right feature?)
  and `model − stretch` (does the GNN add anything over the best single feature?). Those
  two numbers decide the next architecture ADR:
  - `stretch − raw_dist ≈ 0` ⇒ stretch is not the signal either (deeper problem;
    reconsider negatives/labels).
  - `stretch − raw_dist` large but `model − stretch ≈ 0` ⇒ **a single hand-crafted
    feature beats the GNN** — the encoder is not earning its keep; consider dropping the
    GNN or moving to DRNL/SEAL-style pair labeling (below).
  - both gaps real and spatial-split-surviving ⇒ the encoder finally has signal to work
    with and earns its keep.

## Alternatives considered

- **Keep only raw Euclidean distance** — rejected; Stage 0 showed it is weak (~0.55)
  and structurally the wrong quantity (a hole is defined by the on-graph/straight-line
  *ratio*, not the straight line).
- **Rooted PageRank instead of Katz** — a valid DE distance measure, but needs a
  per-source power iteration (expensive at 240k nodes); truncated Katz gives the same
  "survives CN=0" property in cheap closed form. Deferred, not rejected.
- **GPS-trajectory / true route detour coefficient** — the strongest detour signal, but
  we have **no trajectory data**; deferred to a later research stage.
- **Full DRNL / SEAL enclosing-subgraph labeling** (arXiv:1802.09691) — the heavier,
  more expressive route if stretch + Katz still leave `model − stretch ≈ 0`; named as
  the next escalation, not adopted now (cost, and we test the cheap features first).
- **Unbounded exact shortest paths** — rejected; O(candidates · N) blow-up. Bounded
  Dijkstra + cap is the scalable form; the cap only loses the exact length of very long
  detours, which are already "high stretch" (the bit we need).

## References

- Li, Wang, Wang, Leskovec, "Distance Encoding: Design Provably More Powerful Neural
  Networks for Graph Representation Learning," NeurIPS 2020. *Verified.*
  https://arxiv.org/abs/2009.00142
- Zhang & Chen, "Link Prediction Based on Graph Neural Networks," NIPS 2018. *Verified.*
  https://arxiv.org/abs/1802.09691
- Liben-Nowell & Kleinberg, "The Link Prediction Problem for Social Networks" — origin
  of the Katz / rooted-PageRank LP predictors. Katz definition (`∑_k α^k A^k`) and its
  CN-0 / sparse-graph advantage *verified* via the link-prediction literature.
  https://www.cs.cornell.edu/home/kleinber/link-pred.pdf
- Funke, Schirrmeister & Storandt, "Automatic Extrapolation of Missing Road Network Data
  in OpenStreetMap," MUD@ICML 2015, CEUR-WS Vol-1392, pp. 27–35. Title/venue *verified*;
  local-stretch-as-feature *reported by secondary sources, primary PDF unverifiable
  here.* https://ceur-ws.org/Vol-1392/paper-04.pdf
- Detour coefficient (route ÷ straight-line): named as an industry analogue only; **no
  patent verified** — not asserted.
- Project: ADR-0021 (matched negatives + encoder lift), ADR-0015/0016 (feature strategy
  / leakage), memory `val-ranking-distance-dominated`.
