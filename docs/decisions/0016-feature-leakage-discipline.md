# ADR 0016 — Feature leakage discipline (PHASE 3)

- Status: Accepted
- Date: 2026-07-08

## Context

PHASE 2 built three leakage firewalls: spatial holdout (ADR-0009), message /
supervision edge split (ADR-0010), and spatially-confined negatives (ADR-0011).
Feature engineering can **silently reintroduce leakage** the split worked to
prevent, in two distinct ways:

1. **Preprocessing leakage — fitting transforms on all data.** If a scaler /
   encoder / normalizer is fit on the whole dataset (train + val + test), test-set
   statistics flow into the transform and inflate scores. scikit-learn is explicit
   (*verified*): "these transformations are only learnt from the training data…
   Never include test data when using the `fit` and `fit_transform` methods. Using
   all the data… can result in overly optimistic scores," and "Always split the data
   into train and test subsets first, particularly before any preprocessing steps."
2. **Structural leakage — computing graph features over target edges.** A topology
   feature (degree, centrality, common-neighbors for a candidate pair) computed over
   an edge set that *includes supervision / test edges* literally encodes the answer:
   the presence of the very edge we must predict changes its endpoints' degree and
   their common-neighbor count. This is the same spatial-autocorrelation-driven
   leakage ADR-0009 addresses, now via the feature graph rather than the split
   (spatial-CV leakage: Ploton 2020; blockCV / Valavi 2019 — *verified*, reused from
   ADR-0009).

Provenance (ADR-0006) adds a third: an attribute value we would later **infer** must
not enter as a **feature**, or the model is fed (a proxy for) its own target.

## Decision

Three rules, each with a `features.schema` field and a PHASE-3 firewall test (the
analogue of the PHASE-2 firewall tests):

1. **Fit on train only.** Every scaler / encoder / normalizer is **fit on the
   training split only** and then **applied (`transform`) to val/test** — never
   `fit`/`fit_transform` on val/test. The fitted transforms are **persisted** so the
   same statistics apply at inference and on the unseen city (Edmonton, PHASE 13).
   `features.schema` records `fit_on: "train_only"` (a `const`).
2. **Structural features respect the split.** Any topology-derived feature (degree,
   centrality, common-neighbors / Adamic–Adar / distance for a candidate) is computed
   over the **message graph** — the edges the model is allowed to see (ADR-0010) —
   **never** over supervision or test edges. `features.schema` records
   `structural_source: "message_graph"`. A test asserts structural features do not
   incorporate supervision/test edges.
3. **Provenance filter (ADR-0006).** For link prediction, an edge attribute used as a
   feature must be `observed:true`; an unobserved (to-be-inferred) value must not leak
   in as a feature. For the future **attribute-inference head**, the attribute being
   predicted is **excluded from its own feature set** (you cannot feature-encode the
   label).

## Consequences

- `features.schema` carries `fit_on` (`const "train_only"`), `structural_source`
  (`const "message_graph"`), the `derives_from_split` reference, and an `excluded`
  list (raw coords, ADR-0004). These make the discipline auditable in the artifact,
  not just in code.
- PHASE-3 firewall tests: (a) transforms are not fit on val/test; (b) structural
  features are computed on the message graph only (e.g. a node's feature-degree
  equals its message-graph degree, not its full-graph degree); (c) no excluded /
  unobserved attribute appears in the feature set. These mirror the PHASE-2 firewall
  tests and fail loudly on regression.
- Consistent with the whole leakage story: PHASE 2 says *where pairs come from* and
  *which edges are inputs*; this ADR says *features are built only from those inputs,
  fit only on train* — so PHASE 3 does not puncture the firewalls.

## Alternatives considered

- **Fit transforms on all data:** rejected — the canonical preprocessing leak;
  scikit-learn (above) documents the over-optimistic-score failure mode directly.
- **Compute structural features on the full graph:** rejected — it encodes the target
  edge into its endpoints' structural features; the message-graph restriction is
  mandatory, not a nicety.
- **Ignore provenance and use all attribute values as features:** rejected — feeds a
  proxy of the inference target back in as input (ADR-0006 leakage boundary).

## References

- **scikit-learn — "Common pitfalls and recommended practices" (data leakage)** —
  *verified.* Fit transformers on train only; never `fit` on test; split before any
  preprocessing. https://scikit-learn.org/stable/common_pitfalls.html
- **Ploton et al. (2020), Nature Communications** and **Valavi et al. (2019),
  "blockCV", Methods in Ecology and Evolution** — *verified (reused from ADR-0009).*
  Spatial-autocorrelation leakage when train/test are not separated — the same risk
  a full-graph structural feature reintroduces.
- **ADR-0009** (spatial holdout), **ADR-0010** (message/supervision split),
  **ADR-0011** (confined negatives), **ADR-0006** (provenance), **ADR-0004** (no
  raw coords), **ADR-0015** (the features these rules constrain).
