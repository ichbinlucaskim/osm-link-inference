# ADR 0006 — Attribute provenance flags (observed vs imputed)

- Status: Accepted
- Date: 2026-06-30

## Context

Our inference targets are sparsely populated in OSM. Measured on the Alberta
extract (snapshot 2026-06-29; `artifacts/data_inventory_*.txt`):

- `lanes`: 34.7% (Calgary) / 38.7% (Edmonton)
- `maxspeed`: 18.8% / 32.6%
- `oneway`: 34.4% / 23.0%

We must distinguish OSM-**observed** values from values the model will later
**infer**, both for honest leakage control (a model must not be supervised on a
value it produced) and for downstream consumers who need to know what is real.

## Decision

Carry an explicit per-attribute **`observed` boolean** in `graph.schema` (the
pipeline input), following the standard "is_imputed"-style provenance flag.

Provenance has two stages across the pipeline:

- `graph.schema` (PHASE 1 input) carries **`observed` only** — the input holds no
  inferred values yet.
- The later `proposal.schema` (PHASE 12 output) will add an **`imputed`** flag
  plus a confidence score for values the model fills in.

Only `observed: true` attributes are eligible as **supervision targets**. That is
the leakage boundary. As a direct corollary, in `graph.schema` an attribute with
`observed: false` must have `value: null` (no inferred values exist at input).

## Consequences

- The `observed` flag is itself a usable model feature: the model learns to trust
  observed values over inferred ones (per the Google reference below).
- Clean separation of "originally missing" vs "we filled it", end to end.
- Supports later replacement of inferred values with real OSM data as coverage
  improves, without ambiguity about which values were ours.
- `graph.schema` and the `contracts` validator must encode the
  `observed:false ⇒ value:null` invariant.

## Alternatives considered

- **Magic sentinel values** (e.g. `lanes = -1` for missing): rejected — creates
  discontinuities and hides provenance; the boolean-flag pattern is the
  recommended practice.
- **Single global provenance flag per edge**: too coarse — `lanes` can be
  observed while `maxspeed` is missing on the same edge; provenance must be
  per-attribute.

## Reference

- **Google Machine Learning Crash Course — "Datasets: Data characteristics"** —
  *verified.* Recommends adding a Boolean column (e.g. `temperature_is_imputed`)
  marking imputed vs actual values so the model "will probably gradually learn to
  trust examples containing imputed values for a feature less than examples
  containing actual (non-imputed) values." Direct basis for the `observed` flag.
  https://developers.google.com/machine-learning/crash-course/overfitting/data-characteristics
