# CLAUDE.md

Operating contract for `osm-link-inference`. Read every session. Rules and facts only.

## What this is

- GNN pipeline inferring missing road connections & attributes in OpenStreetMap primal **drive** graphs.
- Production-grade: the value is data governance, schema contracts, leakage-safe splits, and ADR
  discipline — not just a model.
- Full pipeline (PHASEs 0–14) and the ML boundary live in `README.md`; do not restate them here.
- Real cities: **Calgary** (dev) + **Edmonton** (generalization, PHASE 13).

## Commands

Activate the venv first (`.venv/bin` on PATH) — the Makefile calls bare `python -m ...`.

- `make lint` · `make typecheck` · `make test` — ruff / mypy / pytest.
- `make data` (= `python scripts/download_data.py`) — dated, MD5-verified OSM fetch.
- Pipeline scripts, in order: `scripts/build_graph.py` (1b) → `scripts/run_gate.py` (1c) →
  `scripts/run_split.py` (2a) → `scripts/run_message_split.py` (2b) →
  `scripts/run_negative_sampling.py` (2c). `scripts/inspect_data.py` = data inventory.
  (PHASE 1-2 subset; `make reproduce` runs the full chain through features/train/eval.)
- **Test suite runs ~2-3 min** — JSON-Schema validation of 200k+-element payloads dominates;
  `fastjsonschema` is adopted (ADR-0014, ~21.7x over pure-Python `jsonschema`).

## Critical workflow rules

- **YOU MUST write the ADR before the code.** Record every non-trivial decision in
  `docs/decisions/NNNN-title.md` (Context · Decision · Consequences · Alternatives · References)
  BEFORE implementing it. ADRs are the spec.
- **YOU MUST verify technical facts against live sources — never assert from memory.** Versions,
  API signatures, CVE IDs, citations, library behavior: fetch and cite the source. Unverifiable →
  mark it "unverified," do not state it. (We shipped a wrong arXiv ID once — verify everything.)
- **YOU MUST NOT use `sleep`/`until`/`while` wait loops for background jobs.** Read the job's output
  file ONCE for the final pass/fail line. A poll loop outlives a finished job and burns the session.
  Slow job → diagnose it (tail the log, check the process), don't wait it out.
- **IMPORTANT: record rationale durably.** Any non-obvious choice goes in an ADR or a module
  docstring — never only in an ephemeral run/task summary.
- **IMPORTANT: scope discipline.** Do exactly the stated scope. Discover a bug or a needed decision
  outside it → flag it and STOP; surface it for a separate task, do not fix inline.

## Architecture invariants

- **JSON is the source of truth; `.pt` is a derived, gitignored training cache** (ADR-0007). Never
  treat `.pt` as canonical.
- **Every inter-module payload passes `contracts.validate(payload, schema_name)`** against
  `schemas/<name>.schema.json`.
- **JSON Schema validates STRUCTURE; the gate validates SEMANTICS / cross-references** (e.g.
  referential integrity, ADR-0012). Different layers — don't conflate them.
- **ML boundary: `data`/`split`/`topology` and the gate are deterministic — NO `torch`/`model`/
  `training` imports.** ML lives only in `model`/`training`. Keep the torch-free modules torch-free.
- **Reproducibility: all sampling is seeded from config; data sourced via dated URL + MD5, never
  `latest`** (ADR-0003).

## Layout

- `src/osm_link_inference/{data,split,features,model,training,topology,eval,serve}` map 1:1 to
  pipeline PHASEs; `contracts/` is the shared validator.
- `schemas/*.schema.json` = JSON Schema contracts (graph, quality_report, split).
- `docs/decisions/` = ADRs (currently **0001–0026**, 0017 unused — 25 files). `conf/*.yaml` =
  configs — **no magic numbers in code**.
- Raw data in gitignored `/data/`; outputs in gitignored `artifacts/`.
- Detail lives in `README.md` and `docs/decisions/`.

## Conventions

- **Code = MIT; OSM data = ODbL** (attribution required) — keep them separate (ADR-0002).
- **torch==2.6.0** is pinned (ADR-0007 "Resolution", CVE-2025-32434 / `weights_only` default);
  the pre-PHASE-4 upgrade is **done**.
