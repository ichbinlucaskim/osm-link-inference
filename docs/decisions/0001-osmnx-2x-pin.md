# ADR 0001 — Pin osmnx 2.0.7 (target the 2.x API, not 1.x)

- Status: Accepted
- Date: 2026-06-30

## Context

The Day 1 spec requested `osmnx==1.9.4` alongside `pyrosm==0.6.2`. That set does
not install on Python 3.11 / macOS arm64:

- `pyrosm==0.6.2` has no wheel for this platform; building from source fails
  because its `pyrobuf` build dependency breaks against modern setuptools.
- The only `pyrosm` wheels available are `0.10.0`, which requires `shapely>=2.1`.
- `osmnx 1.9.4` requires `shapely<2.1`, so it conflicts with `pyrosm 0.10.0`.

The mutually compatible, wheel-backed resolution is `osmnx 2.0.7` + `pyrosm
0.10.0` + `geopandas 1.0.1` + `shapely 2.1.2`.

## Decision

Pin **osmnx 2.0.7**. This is a major-version jump from the requested 1.9.4 and
carries breaking API changes (module reorganization, removed/renamed functions,
changed defaults).

**PHASE 1 graph-construction code must target the osmnx 2.x API, not 1.x
tutorials.** Notable 1.x → 2.x changes to watch when building PHASE 1:

- Top-level shortcuts moved into submodules (e.g. `ox.graph_from_place` now
  lives under `ox.graph`; many `ox.*` conveniences were relocated).
- `ox.geometries_*` was removed in favor of `ox.features_*`.
- `ox.utils_graph` helpers were reorganized (e.g. graph/GeoDataFrame
  conversions, consolidation).
- Several function signatures and defaults changed.

Always check the installed version's reference (`ox.__version__` is 2.0.7), not
older blog posts or 1.x docs.

## Consequences

- No osmnx calls exist in the codebase yet (PHASE 1 is unbuilt), so there is
  nothing to migrate today — this note is a forward guard.
- If a deployment target requires the 1.x stack, it must use an environment
  (e.g. Linux x86 with `pyrosm 0.6.2` wheels) where that resolution is feasible;
  that would be a separate, platform-conditional pin set.
