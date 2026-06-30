# ADR 0002 — Data source and license

- Status: Accepted
- Date: 2026-06-30

## Context

We need OSM road data for a region containing Calgary and Edmonton — i.e. the
province of Alberta. OSM data carries the Open Database License (ODbL) 1.0, which
is distinct from the license on our own code (MIT). The two must not be conflated.

## Decision

Source road data from **Geofabrik regional extracts** — specifically the Alberta
extract (`north-america/canada/alberta`).

- **Code** is licensed **MIT**.
- **Data** is **© OpenStreetMap contributors, under ODbL 1.0**.
- Raw `.osm.pbf` is **never committed** to the repository: it is downloaded by
  `scripts/download_data.py` into a gitignored `data/raw/`.
- The README carries `© OpenStreetMap contributors` plus ODbL attribution and a
  link to https://www.openstreetmap.org/copyright.

## Consequences

- Attribution to OpenStreetMap is required in docs and in any published output.
- A substantial extraction of OSM into a training set is a **Derivative
  Database** under ODbL **if publicly distributed**, and would inherit
  share-alike duties.
- Model **predictions/proposals are a Produced Work** and are **not**
  ODbL-encumbered (attribution still expected).
- Because we do not re-host raw data, we sidestep the share-alike redistribution
  obligations that re-hosting would trigger.

## Alternatives considered

- **Overture Maps** — the road/transportation theme is also ODbL / © OSM, so it
  offers no licensing advantage while adding schema and tooling complexity.
- **Direct Overpass API** — rate-limited and oriented to targeted queries, not
  bulk regional extracts; unsuitable for downloading a whole province.
