# ADR 0012 — Graph referential integrity (edge endpoints must exist)

- Status: Accepted
- Date: 2026-06-30

## Context

`graph.schema` (JSON Schema, draft 2020-12) validates **structure** — types,
enums, required fields, value ranges — but it cannot express **referential
integrity**: "every edge endpoint `u`/`v` exists in the node list." That is a
foreign-key constraint, and JSON Schema has no construct for it (a value in one
array cannot be required to match a key in another).

PHASE 2a surfaced the consequence: the PHASE 1b city builds emitted edges whose
endpoints are absent from the node set — Calgary 3,290 edges (1.24%), Edmonton
1,747 (0.86%). The most likely cause is the osmium bbox pre-clip: a `complete_ways`
extract keeps ways that cross the bbox boundary, but their out-of-extent endpoint
nodes are not all materialised in the parsed node set, leaving "dangling" edges.

The PHASE 1c gate did not catch this because it checked schema validity plus
aggregate counts (components, orphans, coverage) — never a cross-reference between
edges and nodes. So a structurally valid but referentially broken graph passed.

## Decision

Referential integrity is a **hard invariant** of a valid graph payload, enforced
at two layers:

1. **PHASE 1b guarantees** the emitted node set covers every edge endpoint.
2. **PHASE 1c gate** adds a deterministic `referential_integrity` check (count of
   edges with an endpoint not in the node set) as a **hard FAIL** condition, since
   structure-only schema validation provably cannot catch it.

**Policy — drop, not recover.** When an edge has an endpoint outside the node set,
PHASE 1b **drops the edge** (rather than recovering the missing boundary node from
source). Rationale:

- Dropping is simple, deterministic, and safe: the loss is a ~1–2% boundary
  effect, acceptable for a city-interior study (our bboxes are municipal extents,
  so the lost edges are at the clip boundary, not the core).
- Recovering the missing endpoints would reintroduce **boundary nodes that are
  themselves incomplete** — they would have partial neighbourhoods (edges cut by
  the clip), degrading the very topology we infer over. A clean interior is worth
  more than a ragged, larger boundary.
- The drop is logged per city so the loss is transparent and reproducible.

(If a future use case needs the boundary, the recover path can be revisited by
enlarging the osmium clip with a margin before filtering — but the committed
default is drop.)

## Consequences

- `graph.schema` stays **structural**; the **semantic** cross-reference invariant
  lives in the gate. This division is intentional and now explicit: schema for
  structure, gate for cross-reference/semantic checks (the gate is exactly why a
  "broken graph → FAIL" principle is enforceable where JSON Schema stops).
- The gate's `quality_report` gains a `referential_integrity` entry in `checks[]`
  (and `failures[]` on violation). The generic `checks[]` array already supports
  it — no `quality_report.schema` shape change is required.
- After hardening, **a gate-passed graph has zero dangling endpoints**, so PHASE 2
  no longer needs its "unmapped edges" skip — the gap is closed upstream, not
  worked around downstream.
- Edge counts drop slightly (the dropped boundary edges): Calgary ≈ −3,290,
  Edmonton ≈ −1,747 (~1–2%). Reported transparently when the cities are
  regenerated.

## Alternatives considered

- **Leave it to downstream consumers to skip dangling edges:** rejected — every
  consumer (split, features, model) would reimplement the check, and silent skips
  hide data loss. Integrity belongs at the source.
- **Express it in JSON Schema:** rejected — not expressible; cross-array
  foreign-key constraints are outside JSON Schema. This is precisely the gap the
  gate exists to fill.
- **Ignore it as negligible (~1%):** rejected — "broken graph → gate FAIL" is our
  stated design principle (ADR-0008 family), and a known integrity hole
  contradicts the production-grade posture, however small.
- **Recover missing endpoint nodes from source:** rejected as the default (see
  Decision) — reintroduces incomplete boundary nodes; kept as a documented future
  option via a margined clip.
