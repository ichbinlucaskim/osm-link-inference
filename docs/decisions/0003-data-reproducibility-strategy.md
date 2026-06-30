# ADR 0003 — Data reproducibility strategy

- Status: Accepted
- Date: 2026-06-30

## Context

Geofabrik's `-latest.osm.pbf` URL is an always-evolving file: the same URL yields
different data day to day, which breaks reproducibility. Geofabrik also publishes
timestamped (dated) archive files via the raw directory index — e.g.
`alberta-YYMMDD.osm.pbf` — but **deletes older ones after a retention window**,
and occasionally adjusts clip boundaries so the same region name can contain
more or less data over time. The companion `.md5` files follow the
`<file>.osm.pbf.md5` convention but are not guaranteed to persist for older
dated archives even when the `.pbf` itself is still served.

## Decision

- Use **dated archive URLs** (`alberta-YYMMDD.osm.pbf`) as the primary source.
  **Never** use `-latest`.
- Verify the downloaded file against its **MD5 checksum**: fetch Geofabrik's
  companion `.md5` when available, otherwise use an `expected_md5` pinned in
  `conf/data.yaml`. **Fail loud on mismatch.**
- Keep the downloaded file locally (gitignored) as a hedge against Geofabrik's
  retention expiry.
- The reproducibility guard rejects `latest`, empty, and placeholder
  `snapshot_date` values, and rejects malformed dates.

## Consequences

- True reproducibility within Geofabrik's retention window.
- **MD5 is the real integrity guarantee** — it catches silent drift from clip
  boundary changes or extract re-initialization, not merely a stale date. If the
  companion `.md5` and the pinned `expected_md5` disagree, that is drift and the
  script fails loud.
- If the dated URL 404s after retention expiry, the script fails with a clear
  message naming the `expected_md5` required to recover the file from a local or
  backup copy.
- A **data lockfile** that pins the resolved MD5 is a planned future step,
  intentionally not implemented now.

## Alternatives considered

- **`latest` + record-MD5-after-download** — simpler, but not reproducible for a
  third party, who would fetch a different file from the same URL.
- **Commit raw data to git** — violates the clean-repo rule, bloats history, and
  carries an ODbL redistribution duty.
- **External archive (e.g. Zenodo)** — overkill for the current single-developer
  stage; revisit if/when we publish.
