# ADR 0004 — Graph representation (primal first)

- Status: Accepted
- Date: 2026-06-30

## Context

A road network can be modeled as a **primal** graph (intersections = nodes, road
segments = edges) or a **dual** graph (roads = nodes, adjacency = edges). Our
primary task is link prediction plus attribute inference (lanes/speed), which
depends on spatial/metric detail.

## Decision

Use the **primal** representation first. It:

- preserves the spatial/metric information (length, geometry) that attribute
  inference needs;
- is the OSMnx/industry-standard model;
- makes "is an edge missing between these two nodes?" a natural link-prediction
  framing.

A dual view is **deferred** as a possible auxiliary representation (the SOTA
Relational Fusion Network approach fuses both); it is not built now.

## Consequences

- PHASE 1 graph construction targets **primal via OSMnx 2.x** (see ADR 0001).
- Turn-restriction and continuity concerns — a dual-graph strength — are handled
  **deterministically in the PHASE 12 topology gate** rather than learned.
- Adding a dual view later stays open via the `graph_model` field in
  `conf/data.yaml` (`primal | dual`).

## Alternatives considered

- **Dual-first** — better for turn-restriction modeling, but discards spatial
  detail and complicates attribute inference.
- **Dual + primal fusion from the start** — matches SOTA, but too large a first
  step for an unbuilt PHASE 1.

## Amendment — anchor for the no-raw-coord / inductive-transfer convention (2026-07-10)

Later ADRs (0015, 0016, 0018, 0023) cite **this** ADR as the origin of two
downstream consequences of the primal + structural choice: (a) **raw absolute
coordinates are not used as features** — the primal structural representation is
adopted precisely so the model does not memorize absolute position, which would
destroy transfer to an unseen city; and (b) the **inductive / unseen-city
(Calgary→Edmonton) goal** that this representation serves. This amendment records
that ADR-0004 is the *anchor* those citations point to; the *enforcement* lives in
the citing ADRs — feature exclusion of raw coords in **ADR-0016**, the spatial
holdout in **ADR-0009**, and the inductive architecture in **ADR-0018**.
