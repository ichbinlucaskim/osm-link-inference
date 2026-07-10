# ADR 0024 — Proposed method: SEAL with Double-Radius Node Labeling (DRNL)

- Status: Accepted
- Date: 2026-07-09
- Feeds: the 3-tier comparison (baseline → classic SAGE → proposed SEAL). Scalability in
  ADR-0025. No SEAL code yet — this records the architectural decision.

## Context

Our 3-tier experiment stands as follows (tiers 1–2 measured on this project's
leakage-safe test split under ADR-0021 matched negatives + ADR-0023 val/test message
graph; no external claim needed for these — they are our own artifacts):

| tier | method | test AUC | note |
|---|---|---|---|
| 1 baseline | raw endpoint distance | ~0.53 | Calgary 0.532 / Edmonton 0.538 (measured) |
| 1 baseline | **stretch** (on-graph ÷ straight-line) | **~0.70** | Calgary 0.691 / Edmonton 0.710; **+0.16/+0.17** over raw, holds on held-out test both cities |
| 2 classic | **GraphSAGE + HadamardMLP** | **~0.85–0.87** | Stage-B training run: beats stretch by ~+0.16 AUC; **Hits@K/MRR mixed** — Calgary ranking favours stretch |

The mixed ranking (SAGE wins AUC but not always Hits@K/MRR) is the tell that our
node-based encoder is leaving pair-structure on the table. The remaining question for
professional rigour: **does a link-level SOTA method beat the node-based encoder?**

Verified grounding (each fetched):

- **The node-based pairwise limitation.** Our model scores a pair by combining two
  *independent* node embeddings (`h_u ⊙ h_v ‖ pair_features`, ADR-0018). The Labeling
  Trick paper proves this is fundamentally limited: *"directly aggregating individual
  node representations does not lead to an effective joint representation for multiple
  nodes"* — it cannot capture *"the dependence between nodes in the node set"* (Zhang,
  Li, Xia, Wang, Jin, **NeurIPS 2021**, arXiv:2010.16103, *verified*). Concretely, a pure
  node-embedding decoder cannot distinguish links (v₁,v₂) vs (v₁,v₃) when v₂ and v₃ are
  isomorphic (automorphic) in the graph — they get identical embeddings. SEAL, Distance
  Encoding and ID-GNN are named there as methods that fix this via node labeling.
- **SEAL's remedy — enclosing subgraph + DRNL.** SEAL extracts, per candidate pair
  (x,y), the *h-hop enclosing subgraph* = the subgraph induced by *"the set of nodes
  {i | d(i,x) ≤ h or d(i,y) ≤ h}"*, and applies **Double-Radius Node Labeling**:
  `fl(i) = 1 + min(d_x, d_y) + (d/2)·[(d/2) + (d%2) − 1]`, where `d_x = d(i,x)`,
  `d_y = d(i,y)`, `d = d_x + d_y` (integer division `d//2`). The two targets get label
  **1**; a node with `d(i,x)=∞` or `d(i,y)=∞` gets the null label **0**. Crucially,
  *"when calculating d(i,x), we temporally remove y from the subgraph, and vice versa"* —
  the "pure distance" to each target. This injects pair-awareness into node features
  before the GNN, giving the model exactly the dependence the node-based decoder lacks
  (Zhang & Chen, **NIPS 2018**, arXiv:1802.09691, *verified from full text*).
- **DRNL is a distance-based labeling — the SAME signal stretch exploits.** DRNL encodes
  each node's shortest-path radii to the two targets; our winning stretch feature is
  on-graph distance ÷ straight-line. So DRNL should capture what stretch captures **and
  more** (it is per-node and architectural, not a single scalar), and it is the concrete,
  well-established instance of Distance Encoding (Li et al., NeurIPS 2020,
  arXiv:2009.00142, *verified Stage 1/2*; the Labeling Trick paper lists DE alongside
  SEAL).

## Decision

Implement **SEAL with DRNL** as the proposed (tier-3) method:

1. For each candidate pair (u,v), extract the h-hop enclosing subgraph **on the MESSAGE
   graph only** (leakage firewall). ADR-0010/0020/0023 already guarantee the candidate's
   own edge (and its parallels) are never in the message graph, so the direct u–v edge is
   never in the subgraph; DRNL distances are additionally computed with the *other* target
   removed (per the SEAL definition) — a target is reachable only via a detour, never
   itself.
2. Apply DRNL node labels; feed the labeled enclosing subgraph to a GNN; pool to a single
   link-existence logit.
3. Evaluate on the **same** leakage-safe test split with the **same** encoder-lift
   protocol (ADR-0021): report the 3-column `raw_dist | stretch | SEAL` (and vs SAGE),
   AUC/AP **and Hits@K/MRR** — the mixed-ranking finding is exactly why a link-level
   method is worth testing.

ADR-0023 is the enabler: SEAL needs val/test to have a message graph for the enclosing
subgraph to be non-trivial — which val/test now have (0% → 91% of nodes connected).

## Consequences

- A new **subgraph-based** model path alongside the node-based SAGE encoder; both trained
  and evaluated identically, emitting prediction.schema-valid outputs.
- The **3-tier table (baseline | SAGE | SEAL)** becomes the project's headline result and
  the honest answer to "is the GNN worth it, and is a link-level method worth more."
- Requires the scalability design in **ADR-0025** — SEAL is expensive at 240k nodes.
- The leakage firewall extends to subgraph extraction: message-graph-only + other-target-
  removed DRNL distances; asserted in code when implemented.

## Alternatives considered

- **NCN / NCNC** (Wang, Yang, Zhang, **ICLR 2024**, arXiv:2302.00890, *verified*) —
  **rejected.** NCN is *"an innovative architecture leveraging structural feature (SF) to
  guide MPNN's representation pooling,"* where the SF is **common neighbours**; the paper
  itself notes *"incompleteness reduces common neighbors ... significantly affecting model
  performance"* and adds NCNC to *complete* common-neighbour structure. But on our
  near-planar road graphs **CN is dead — 96.8% of candidate pairs have zero common
  neighbours** (ADR-0021/0022). NCN's central mechanism has no signal here, and NCNC
  presupposes the very structure that is absent. SEAL/DRNL's distance labeling does not
  depend on common neighbours, so it fits our graphs; NCN does not.
- **Distance Encoding (DE)** (Li et al., NeurIPS 2020, arXiv:2009.00142, *verified*) —
  the generalization of DRNL (shortest-path or PageRank distances as labels). We adopt
  **DRNL as the concrete, well-established instance**; DE is the theory it sits in.
- **NBFNet** (Zhu et al., 2021) — **rejected.** Powerful path-based reasoner, but reported
  by comparative LP analyses as among the **most time- and memory-intensive** methods,
  *"not well-suited for large-scale graph computations"* (secondary source: comparative
  analysis of path-based LP GNNs; *the specific memory figures were not primary-verified
  here* — cited as reported, not asserted). At 240k nodes this is the wrong tool.
- **Keep only SAGE** — rejected: leaves the 3-tier comparison incomplete; SAGE's pairwise
  limitation is exactly what SEAL addresses, and the mixed Hits@K/MRR result actively
  invites a link-level method.

## References

- Zhang, Li, Xia, Wang, Jin, "Labeling Trick: A Theory of Using Graph Neural Networks for
  Multi-Node Representation Learning," NeurIPS 2021. *Verified.*
  https://arxiv.org/abs/2010.16103
- Zhang & Chen, "Link Prediction Based on Graph Neural Networks" (SEAL), NIPS 2018.
  *Verified (DRNL formula + enclosing-subgraph def + other-target-removed, from full
  text).* https://arxiv.org/abs/1802.09691
- Wang, Yang, Zhang, "Neural Common Neighbor with Completion for Link Prediction," ICLR
  2024. *Verified (CN-dependence).* https://arxiv.org/abs/2302.00890
- Li, Wang, Wang, Leskovec, "Distance Encoding...," NeurIPS 2020. *Verified.*
  https://arxiv.org/abs/2009.00142
- NBFNet — Zhu et al., "Neural Bellman-Ford Networks," NeurIPS 2021
  (https://arxiv.org/abs/2106.06935); memory/time cost reported by a comparative analysis
  of path-based LP GNNs (https://www.sciencedirect.com/science/article/abs/pii/S0925231224012554),
  *cited as reported (secondary), not primary-verified.*
- Project: ADR-0018 (SAGE+Hadamard), ADR-0021 (encoder lift), ADR-0022 (stretch),
  ADR-0023 (val/test message graph); ADR-0025 (SEAL scalability).
