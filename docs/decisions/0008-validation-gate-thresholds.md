# ADR 0008 — Validation-gate thresholds (PHASE 1c)

- Status: Accepted
- Date: 2026-06-30

## Context

PHASE 1c is a deterministic gate that decides whether a built primal drive graph
is usable before any downstream phase runs on it. Two of its thresholds are
genuine judgment calls (connectivity tolerance and the mean-degree sanity range)
and must be grounded in a source rather than guessed. The rest derive directly
from our measured PHASE 1b drivable baselines (service excluded): Calgary 242,615
nodes / 264,357 edges; Edmonton 188,804 / 203,793; n_components = 1, orphans = 0;
coverage lanes 53.1/61.3%, maxspeed 27.9/50.2%, oneway 47.1/30.7%, name 84.3/89.0%.

## Decision

Thresholds live in `conf/gate.yaml` (no magic numbers). Defaults and origins:

- **`max_components: 1`** (judgment call). OSMnx builds drive graphs with
  `retain_all=False`, which keeps only the largest weakly connected component
  precisely because boundary-clipped drive graphs can carry small disconnected
  fragments that inhibit routing; a real municipal drive graph is essentially one
  giant connected component. Both our cities measured exactly 1, so the strict
  default 1 is justified; it is configurable upward for regions that deliberately
  retain boundary fragments.
- **`min_mean_degree: 1.5`, `max_mean_degree: 6.0`** (judgment call). The
  literature reports simplified street-network mean node degree across 100 world
  cities at **2.30–3.55 (median 2.93)**. Our payload stores *raw* (unsimplified)
  degrees, whose mean (~2.14) sits just below that range because interstitial
  geometry vertices depress it (our simplified mean was ~2.9, inside the
  literature band). This is a **corruption guard, not a quality target**: the wide
  [1.5, 6.0] window contains both the raw (~2.14) and simplified (~2.9) regimes
  and the entire literature range, and only catches catastrophically malformed
  graphs (mean ≪ 2 or ≫ 6).
- **`max_orphan_fraction: 0.005`** — measured 0; a 0.5% tolerance for future
  ingestion paths that might carry a few boundary node-table orphans.
- **`min_highway_coverage_pct: 99.0`** — `highway` is schema-required and measured
  100.0%; slack for rounding.
- **Inference-target floors** `lanes 15%`, `maxspeed 10%`, `oneway 10%` — these
  are **usability guards, not quality targets** (sparsity is the point of the
  project). They sit comfortably below the lowest measured actuals (maxspeed 27.9%
  Calgary; oneway 30.7% Edmonton) so both real cities pass with margin and the
  gate only FAILs on catastrophic sparsity.
- **`min_edge_node_ratio: 0.5`, `max_edge_node_ratio: 3.0`** — planar road
  networks satisfy E < 3N; measured E/N ≈ 1.08–1.09.

## Consequences

- Both Calgary and Edmonton PASS with the defaults (verified in PHASE 1c).
- The gate is deterministic and auditable: every check records threshold + actual.
- Thresholds are tunable per region without code changes; their origins are
  documented inline in `conf/gate.yaml`.
- The mean-degree range is intentionally permissive — if we later gate on the
  *simplified* degree we could tighten to ~[2.0, 4.0]; for now the raw-degree
  payload makes the wide guard the honest choice.

## Alternatives considered

- **`max_components` via largest-component fraction** (e.g. ≥99% of nodes in the
  giant component) instead of an absolute count: arguably more robust, but the
  `graph.schema` payload carries only `n_components` (a scalar), not component
  sizes. Deferred; revisit if `graph.schema` later records the giant-component
  fraction.
- **Tight degree band [2.30, 3.55] from the literature directly**: rejected for
  now because it applies to the *simplified* graph, whereas the gate measures raw
  payload degrees (~2.14) — a tight band would spuriously FAIL valid graphs.

## References

- **OSMnx `retain_all` behavior (Boeing)** — *verified.* Default `retain_all=False`
  retains only the largest weakly connected component because boundary-clipped
  drive graphs contain small disconnected fragments; supports `max_components`.
  https://osmnx.readthedocs.io/en/stable/user-reference.html
- **"A Review of the Structure of Street Networks" (Findings)** — *verified.*
  Average node degree across 100 world cities is 2.30–3.55, median 2.93 (Helsinki
  2.35, Singapore 3.0, Buenos Aires 3.55); supports the mean-degree sanity range.
  https://findingspress.org/article/122117-a-review-of-the-structure-of-street-networks
