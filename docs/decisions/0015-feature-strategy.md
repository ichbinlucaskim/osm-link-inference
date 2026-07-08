# ADR 0015 — Feature strategy for link prediction (PHASE 3)

- Status: Accepted
- Date: 2026-07-08

## Context

PHASE 3 turns the leakage-safe split (PHASE 2) into model inputs. The primary
task is **link prediction** (is a road segment missing between two intersections?);
attribute inference (lanes / maxspeed / oneway) is a **deferred second head** that
reuses the same graph but swaps which attributes are target vs input.

Our graph is a **primal drive network** (ADR-0004): nodes = intersections, edges =
road segments. Measured attribute coverage on edges (verified from
`artifacts/data_inventory_*.txt`, snapshot 2026-06-29 — Calgary / Edmonton):

| attribute | Calgary | Edmonton |
|-----------|---------|----------|
| `highway` | 100.0%  | 100.0%   |
| `lanes`   | 34.7%   | 38.7%    |
| `maxspeed`| 18.8%   | 32.6%    |
| `oneway`  | 34.4%   | 23.0%    |
| `name`    | 54.2%   | 53.9%    |

> **Note — corrected coverage.** The task brief that prompted this ADR quoted
> higher figures (lanes ~53/61%, maxspeed ~28/50%, oneway ~47/31%). Those do **not**
> match the measured inventory; the table above is the verified source of truth
> (consistent with ADR-0006). The sparsity of `lanes`/`maxspeed`/`oneway` is exactly
> why they are inference targets and why the provenance filter (ADR-0016) matters.

Verified practice for GNN link prediction:

- **Structure is highly informative, and plain node-level GNNs under-use it.** The
  *labeling trick* line of work shows that "directly aggregating individual node
  representations does not lead to an effective joint representation for multiple
  nodes" — a node-pair task like link prediction needs structural signal computed
  *relative to the candidate pair*, not just independent node embeddings (Zhang,
  Li, Xia, Wang, Jin, NeurIPS 2021 — *verified*).
- **Classical pairwise heuristics capture that signal and GNNs can learn them.**
  SEAL (Zhang & Chen 2018 — *verified*) shows a GNN can learn link-prediction
  heuristics such as common neighbors and the Katz index from local enclosing
  subgraphs, because "local subgraphs reserve rich information related to link
  existence." Adamic–Adar (Adamic & Adar 2003 — *verified*) is the inverse-log-degree
  weighting of common neighbors: `A(x,y) = Σ_{u∈N(x)∩N(y)} 1/log|N(u)|`.
- **Categorical encoding.** For a low-cardinality categorical, one-hot encoding is
  standard; embeddings are for high-cardinality features (Google ML Crash Course —
  *verified*: "When the number of categories is high, one-hot encoding is usually a
  bad choice… Embeddings…are usually a much better choice"). `highway` has 12
  classes — low cardinality — so one-hot is the right choice.

## Decision

Two feature axes, both fed to the link-prediction MVP:

1. **Structural / topological** (derived from the graph):
   - **Node-level:** node **degree** and a **centrality** measure (betweenness or a
     cheaper proxy — chosen at implementation time, recorded then).
   - **Pairwise (candidate node pair):** **common neighbors**, **Adamic–Adar**, and
     a **distance encoding** (graph/metric distance between the two endpoints).
     These directly answer "is an edge missing between these two nodes?" and are the
     signal plain aggregation under-represents (labeling-trick / SEAL, above).
   - *All computed over the message graph only — see ADR-0016; a structural feature
     that sees the answer is leakage.*
2. **Attribute / semantic** (derived from the roads):
   - `highway` class — **one-hot** over the 12 drivable classes (low cardinality).
   - edge `length_m`.
   - the OSM attributes (`lanes`, `maxspeed`, `oneway`) **and their `observed`
     flags** — but usable as features **only where `observed:true`** (ADR-0006 /
     ADR-0016); the `observed` flag itself is a feature (ADR-0006).

**Explicitly NOT used: raw node coordinates (`lon`/`lat`).** ADR-0004 keeps the
model from memorizing absolute position, which would destroy transfer to the unseen
city (Edmonton, PHASE 13). Relative/metric quantities (edge length, endpoint
distance) are allowed; absolute coordinates are excluded and recorded as such in
`features.schema`. This still holds in PHASE 3.

## Consequences

- Defines the `features.schema` fields: a `structural_features` list, an
  `attribute_features` list, an `excluded` list (raw coords), and node/edge feature
  matrix **shape** references (not the data — JSON stays the contract, ADR-0007; the
  dense matrix is a derived `.pt` cache).
- Structural features **must** be computed within the leakage-safe regions / message
  graph (ADR-0016); a centrality over the whole graph including test edges would
  leak. This ADR names the features; ADR-0016 fixes *where* they may be computed.
- These choices are the link-prediction MVP. The attribute-inference head reuses the
  same graph and structural features but moves the predicted attribute out of its own
  input set (ADR-0016 §3).

## Alternatives considered

- **Structure-only:** rejected — discards road semantics (`highway`, length) that
  plausibly correlate with where segments exist.
- **Attributes-only:** rejected — discards topology, which is the core of
  missing-link inference and the signal SEAL/labeling-trick show is decisive.
- **Learned node embeddings instead of handcrafted structural features:** a real
  trade-off — SEAL argues a GNN can *learn* heuristics, so handcrafted CN/AA are
  partly redundant with a strong model. We start with **handcrafted structural
  features + let the GNN learn the rest**: they are cheap, interpretable, and a
  strong baseline, and can be dropped later if the model subsumes them.
- **`highway` as an embedding:** rejected for now — 12 classes is low cardinality,
  where one-hot is preferred (Google ML, above).

## References

- **SEAL — Zhang & Chen, "Link Prediction Based on Graph Neural Networks", 2018**
  — *verified.* GNNs learn LP heuristics (common neighbors, Katz) from local
  enclosing subgraphs; γ-decaying heuristic theory. https://arxiv.org/abs/1802.09691
- **Labeling Trick — Zhang, Li, Xia, Wang, Jin, NeurIPS 2021** — *verified.*
  "directly aggregating individual node representations does not lead to an effective
  joint representation for multiple nodes" — motivates pairwise/structural features
  for the candidate pair. https://arxiv.org/abs/2010.16103
- **Adamic & Adar, "Friends and neighbors on the web", Social Networks, 2003** —
  *verified.* Defines the inverse-log-degree common-neighbor weighting used here.
  https://en.wikipedia.org/wiki/Adamic%E2%80%93Adar_index
- **Google ML Crash Course — categorical data / one-hot encoding** — *verified.*
  One-hot for low-cardinality, embeddings for high-cardinality categoricals.
  https://developers.google.com/machine-learning/crash-course/categorical-data/one-hot-encoding
- **ADR-0004** (primal graph, no raw-coord memorization), **ADR-0006** (provenance /
  `observed`), **ADR-0016** (feature leakage discipline).
