# ADR 0018 — Model architecture (PHASE 4): SAGE encoder + HadamardMLP decoder

- Status: Accepted
- Date: 2026-07-08

## Context

PHASE 4 builds the GNN for **link prediction** on our primal drive graph. The task
is **inductive**: the model must generalize Calgary→Edmonton (unseen city, ADR-0004,
PHASE 13). It consumes the PHASE-3 features and must carry the PHASE 2/3 leakage
firewalls into the model.

**The link-prediction (LP) model lineage** (verified where cited):

1. **Heuristics** — common neighbors (CN), Adamic–Adar (AA), resource allocation.
   Adamic–Adar (Adamic & Adar 2003) is the inverse-log-degree CN weighting we
   already compute in PHASE 3 (ADR-0015). *Verified (ADR-0015).*
2. **Vanilla GNNs** — GCN (Kipf & Welling 2017), **GraphSAGE** (Hamilton, Ying,
   Leskovec, NIPS 2017). GraphSAGE is *"inductive… generate[s] node embeddings for
   previously unseen data"* whereas *"previous approaches are inherently
   transductive"* (*verified*, arXiv 1706.02216). **These are today's LP baselines,
   not SOTA.**
3. **Structural-feature + MPNN methods** — SEAL (Zhang & Chen 2018, subgraph GNN;
   *verified* ADR-0015), Neo-GNN, BUDDY/ELPH (subgraph sketching, 2023).
4. **Current SOTA — NCN / NCNC** (Wang, Yang, Zhang, ICLR 2024; *verified*,
   arXiv 2302.00890): NCN uses a *"structural feature (SF) to guide MPNN's
   representation pooling"* — **learnable** pairwise features from the target pair's
   **common neighbors**. NCNC further tackles **graph incompleteness**: *"incompleteness
   reduces common neighbors and induces distribution shifts,"* so it uses *"a link
   prediction model to complete the common neighbor structure."* That incompleteness
   setting is **exactly ours** — inferring unobserved links in an incomplete OSM graph.

**Why a plain node encoder is not enough for LP:** a vanilla MPNN computes node
representations independently, and *"directly aggregating individual node
representations does not lead to an effective joint representation for multiple
nodes"* (Labeling Trick, Zhang et al., NeurIPS 2021; *verified* ADR-0015) — symmetric
nodes get identical embeddings, so the model needs an explicit **pairwise** signal.
Our PHASE-3 pair features (CN/AA/distance) supply that signal by hand.

## Decision

**v1 model = 2-layer GraphSAGE encoder + HadamardMLP decoder over PHASE-3 pair features.**

- **Encoder — 2-layer GraphSAGE (inductive).** SAGEConv is
  `x_i' = W_1 x_i + W_2 · mean_{j∈N(i)} x_j` (*verified*, PyG docs): a **separate
  weight for the root node** vs its neighbors, so a road intersection's own
  attributes are preserved rather than averaged into the neighborhood. This matters
  here — road semantics carry signal and **homophily is not guaranteed**. SAGE's
  neighbor sampling also scales to our ~240k-node graphs (ADR-0019).
- **Decoder — HadamardMLP over [pair embedding ⊙ + PHASE-3 pair features].** For a
  candidate `(u,v)`: take the **Hadamard product** `z_u ⊙ z_v` of the encoder
  embeddings, **concatenate our PHASE-3 pair features (CN, AA, endpoint distance)**,
  feed an MLP → sigmoid. Frame this honestly as **"the hand-crafted-pairwise baseline
  in the NCN direction"**: we *supply* CN/AA as features where NCN *learns* them.
- **Leakage (hard constraint):** the encoder consumes the **message graph only**
  (ADR-0010/0016). Supervision + negative edges are prediction targets and are
  **never** in message passing. The implementation and a test MUST enforce this — it
  carries the PHASE 2/3 firewalls into the model.

## Consequences

- Defines the `conf/model.yaml` shape (encoder layers/dims/dropout/aggregation,
  decoder MLP dims, which pair features are concatenated).
- **Versioned roadmap (why not SOTA first):** establish a *beatable, measured*
  baseline before climbing.
  - **v1** = SAGE + hand-crafted-pairwise HadamardMLP — must beat the
    distance-heuristic baseline (PHASE 13 evaluation).
  - **v2** = **NCN** — replace hand-crafted CN/AA with **learnable** common-neighbor
    pooling.
  - **v3** = **NCNC** — add common-neighbor **completion**, which directly targets our
    incomplete-graph setting.
  Starting at SOTA (NCN/NCNC) would leave no baseline to measure the gain against;
  the roadmap makes each step an evidenced, measured improvement.

## Alternatives considered

- **Dot-product decoder** — *rejected.* *Verified* (Flashlight: Scalable Link
  Prediction with Effective Decoders, Wang et al., LoG 2022): *"Dot Product demands
  the homophily of graph data… MLP can approximate any continuous function and thus
  does not demand the homophily… dot product decoder is only suitable for homophilic
  link prediction tasks,"* and *"a HadamardMLP is easy to learn Dot Product"* (it
  subsumes it). Our missing-link / attribute setting is not guaranteed homophilic, so
  HadamardMLP is the safer, strictly-more-expressive choice.
- **GCN encoder** — *rejected.* GCNConv aggregates over `N(i)∪{i}` with **added
  self-loops** and a **single shared weight** (*verified*, PyG docs:
  `Â = A + I`) — it blends a node's own features into its neighborhood, losing the
  ego/neighbor split we want; and the GCN line is transductive (SAGE was introduced
  precisely because *"previous approaches are inherently transductive,"* *verified*).
- **GAT** — a reasonable inductive alternative, but attention adds per-edge cost;
  SAGE's neighbor sampling scales cleanly to 240k nodes and already gives the
  ego/neighbor split we want. *(Architectural characterization; not separately
  fetched in this task — revisit if v1 under-fits.)*
- **Graph Transformer / APPNP** — *rejected for v1.* Their expressiveness targets
  long-range dependence / over-smoothing, not our bottleneck (missing-link inference
  is largely local); full-attention Graph Transformers are ~O(N²), intractable at
  240k nodes; both are mainly transductive. In our design, expressiveness is
  distributed across encoder + pair features + MLP decoder rather than maximized in
  the encoder. *(GT O(N²)/transductive are standard characterizations; not separately
  fetched here.)*
- **NCN / NCNC as v1** — *deferred, not rejected.* SOTA, and NCNC's incompleteness
  handling fits our problem — they are the v2/v3 roadmap above, adopted after a
  baseline exists to measure against.

## References

- **GraphSAGE** — Hamilton, Ying, Leskovec, NIPS 2017 — *verified* (inductive; unseen
  nodes). https://arxiv.org/abs/1706.02216
- **PyG `SAGEConv`** — *verified* — `x_i' = W_1 x_i + W_2·mean_j x_j` (separate root
  weight). https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.SAGEConv.html
- **PyG `GCNConv`** — *verified* — `Â = A + I` self-loops, single shared Θ over
  `N(i)∪{i}`. https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html
- **Flashlight: Scalable Link Prediction with Effective Decoders** — Wang et al.,
  LoG 2022 — *verified* (HadamardMLP vs dot-product / homophily / universal
  approximation). https://proceedings.mlr.press/v198/wang22a/wang22a.pdf
- **NCN / NCNC — "Neural Common Neighbor with Completion for Link Prediction"** —
  Wang, Yang, Zhang, ICLR 2024 — *verified* (learnable common-neighbor pairwise
  features; graph incompleteness / completion). https://arxiv.org/abs/2302.00890
- **Labeling Trick** — Zhang et al., NeurIPS 2021 — *verified (ADR-0015)* (MPNN
  pairwise limitation). https://arxiv.org/abs/2010.16103
- **ADR-0004** (inductive / no raw coords), **ADR-0015/0016** (PHASE-3 pair features,
  message-graph-only), **ADR-0010** (message/supervision), **ADR-0019** (training).
