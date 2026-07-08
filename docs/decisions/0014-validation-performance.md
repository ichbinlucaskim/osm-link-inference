# ADR 0014 — Validation performance: fastjsonschema + validate-once

- Status: Accepted
- Date: 2026-07-08

## Context

ADR-0007 makes JSON the source of truth and every inter-module payload passes
`contracts.validate(payload, schema_name)`. That contract layer is correct but
expensive: the validator is pure-Python `jsonschema` (`Draft202012Validator`), and
our payloads are quarter-million-element arrays (Calgary 261,067 / Edmonton 202,046
edges; a matching `negatives[]`). JSON-Schema validation dominates the ~9.5-minute
test suite — this is the "JSON-contract vs performance" tension surfacing, and it
compounds through PHASE 3–14 as payloads grow.

`fastjsonschema` compiles a schema to straight-line Python once, then validates
without the per-node interpreter overhead `jsonschema` pays. The gain is real
**only if it preserves our validation semantics exactly** — especially the ADR-0006
provenance invariant encoded with `if/then` + `allOf`/`$ref`
(`observed:false ⇒ value:null`) and the ADR-0005 drivable-class `enum` (a `service`
highway must be rejected).

### Part-0 compatibility finding — empirically verified 2026-07-08

- **Draft support (docs):** fastjsonschema's documentation historically states it
  implements drafts 04/06/07. Our schemas declare draft **2020-12**. Docs alone
  would say "wrong tool" — so we did not trust them; we tested the installed
  version (`fastjsonschema` **2.21.2**) against our *actual* schemas.
- **Compilation:** `fastjsonschema.compile()` compiles both
  `schemas/graph.schema.json` and `schemas/split.schema.json` (draft-2020-12,
  `if/then`, `allOf`, `$ref`, `enum`, `const`) **without error**.
- **Semantic equivalence — the two invariants that matter, on the real graph:**
  against the real Edmonton payload, `fastjsonschema` and `jsonschema` **agree on
  every case**, including both negatives:
  - `highway: "service"` → **both REJECT** (ADR-0005 enum).
  - `lanes: {value: 5, observed: false}` → **both REJECT** (ADR-0006
    `observed ⇒ null`); `{value: null, observed: false}` → **both ACCEPT**.
- **Speed:** accepting the real Edmonton graph took `jsonschema` **39.31 s** vs
  `fastjsonschema` **1.81 s** — a **21.7×** speedup on a single large payload.
- **Read-only:** compiled with `use_default=False`; validation does not mutate the
  payload (verified — `test_validate_does_not_mutate_payload` still holds).

Because semantics are preserved (proof above), fastjsonschema is the right tool
here; we do **not** weaken any schema to fit it.

## Decision

Two independent changes, both recorded here:

1. **Adopt `fastjsonschema` as the validation engine** behind the unchanged
   `contracts.validate(payload, schema_name)` interface. Schemas are compiled once
   and cached per name. `jsonschema`'s `Draft202012Validator.check_schema()` is
   retained as the **semantic reference**: it validates that each schema is itself
   a well-formed draft-2020-12 document at load time (a guard against
   fastjsonschema silently mis-handling a malformed schema). `jsonschema` stays a
   declared dependency and the reference implementation of record.
2. **Validate-once discipline.** A large payload is validated against its schema
   **once, at the boundary that produces it** (the builder/sampler emitting it),
   not repeatedly as a side-effect of every test or build step that merely
   *consumes* an already-validated payload. Consumers pass `do_validate=False`
   (or equivalent) where the payload was already validated upstream. The
   negative-path contract tests (invalid payloads must be rejected) are **kept** —
   they are the contract's proof and are cheap (small hand-built examples).

## Consequences

- The suite drops well under the ~9.5-minute baseline (fastjsonschema is ~1–2
  orders of magnitude faster on the large payloads that dominated it; see the
  21.7× single-payload measurement above). New end-to-end suite duration is
  recorded in the PHASE-2c/3-boundary run.
- The semantic invariants remain enforced identically — `observed ⇒ null`, the
  drivable-class `enum`, required fields, `additionalProperties:false` — proven by
  the Part-0 agreement matrix and by the retained negative-path tests continuing
  to reject the same payloads.
- `fastjsonschema` is a new pinned dependency (`pyproject.toml`); the referential
  reference `jsonschema` remains pinned too.
- **Semantics, not the engine, are the contract.** If a future fastjsonschema
  version ever diverged from `jsonschema` on our schemas, the negative-path tests
  and the `check_schema` guard would surface it; the reference implementation is
  the tie-breaker and we would revert the engine, never relax the schema.

## Alternatives considered

- **Stay on pure `jsonschema`:** rejected — too slow, and the cost compounds as
  PHASE 3–14 payloads (features, proposals) grow. Kept only as the semantic
  reference.
- **Validate-once discipline alone (no faster engine):** viable fallback and
  adopted *in addition*; it removes redundant re-validation but does not speed up
  the one authoritative validation of a 200k-element payload — fastjsonschema does.
  This was the designated fallback had Part 0 failed.
- **Sampling / partial validation of large arrays:** rejected — it weakens the
  contract (an unvalidated element could carry a leakage-invariant violation);
  the contract must cover every element.
- **Another compiler / a different draft engine:** unnecessary — fastjsonschema
  passed the empirical Part-0 gate on our real schemas.

## References

- **fastjsonschema** — https://horejsek.github.io/python-fastjsonschema/ (draft
  04/06/07 per docs) and the installed **2.21.2** behavior *empirically verified*
  2026-07-08 to compile our draft-2020-12 schemas and agree with `jsonschema` on
  the ADR-0005 `enum` and ADR-0006 `observed ⇒ null` invariants (see Part-0
  finding above). Speed: 39.31 s → 1.81 s (21.7×) on the real Edmonton graph.
- **ADR-0007** (JSON source of truth; everything validated) — the cost this ADR
  addresses. **ADR-0005** (drivable-class enum) and **ADR-0006** (provenance /
  `observed ⇒ null`) — the invariants that must remain enforced.
