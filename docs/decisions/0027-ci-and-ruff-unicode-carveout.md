# ADR 0027 — CI workflow + RUF002/003 unicode carve-out

- Status: Accepted
- Date: 2026-07-20
- Adds automated enforcement to the gate that ADR-0007/0013/0019 built by hand (ruff, mypy
  strict, pytest via the Makefile), and aligns the ruff config with sibling repo
  `mcp-router-eval` (its ADR-0032).

## Amendment (2026-07-20) — CI runs without built city-graph payloads

Runner verification (PR #1) showed the workflow runs **74 of 109 tests**, not the full suite: the
35 data-dependent integration tests self-skip with *"PHASE 1b city payloads not built"* because the
workflow does not build them. This is deliberate, not a hole in the gate.

- **Decision:** the CI gate runs without built city-graph payloads. 74 tests execute on the runner
  alongside ruff and mypy strict; 35 integration tests self-skip.
- **Rationale:** (1) the gate is already meaningful — ruff, mypy strict, and 74 tests run; the 35
  that skip are integration tests requiring built payloads, not a hole in coverage. (2) A per-push
  Geofabrik download would make CI slow and couple it to an external service. (3) A gate that goes
  red for reasons unrelated to the code trains people to ignore red. The tests self-skip with a
  clear message rather than hard-failing when payloads are absent — deliberate design, kept.
- **Rejected alternative:** add a Geofabrik build step (`scripts/build_graph.py`) so all 109 run on
  the runner. Rejected for CI runtime and external-dependency fragility — **not** for difficulty.
- **Contrast with mcp (ADR-0032):** mcp's `fetch_data.py` is **load-bearing** — without it the suite
  has nothing to run against and CI would be empty, so mcp fetches its dataset in CI. osm's data
  build is **optional** — the gate is already meaningful without it. The same-looking tradeoff was
  decided the other way because the two data dependencies differ in kind: necessary vs. optional.
  Symmetry between the repos was not itself treated as a reason.
- **Consequence:** the osm gate proves lint cleanliness, strict type-correctness, and that the
  data-independent logic (features, splits, negative sampling, schema contracts, determinism locks)
  passes on a clean machine. It does **not** exercise the end-to-end graph-building integration path
  on the runner; that stays covered locally (`make test` → 109 passed) before release.

This supersedes the "full 109-test suite" phrasing in the Consequences section below, which
described the local run; on the runner it is 74 passed / 35 skipped.

## Context

The repo had rigorous local quality gates — ruff, `mypy strict = true`, and 109 tests, all
exposed as `make lint` / `make typecheck` / `make test` — but nothing ran them automatically.
Every commit landed on `main` with the gates enforced only by discipline. The sibling AEC repos
already run CI on push and PR; this repo and `mcp-router-eval` were the two without it.

Two width/notation facts, established while rolling CI across the portfolio:

- This repo **passes ruff cleanly at `line-length = 100`** (`ruff check src scripts tests` exit 0).
  `mcp-router-eval` did not — its code was written to ~120 columns — so the two repos keep
  different widths (100 here, 120 there) with **identical rule families**. Each lints at the width
  its code was actually written to; widening this repo to 120 would loosen a passing gate for no
  reason.
- RUF002/RUF003 flag `α`, `×`, `−`, `–` as "ambiguous unicode." In `mcp-router-eval` these are
  deliberate math notation in the ADRs and GNN write-ups. This repo has none today, but the ignore
  is added here too so the portfolio's ruff config is symmetric and future GNN notation is safe.

## Decision

- Add `.github/workflows/ci.yml` (`push` + `pull_request`, matrix 3.11/3.12) that installs the
  `ml` + `dev` extras plus pyg-lib, then runs `make lint` → `make typecheck` → `make test`. CI
  reuses the Makefile targets so CI and local stay in lockstep; **mypy strict is part of the gate**.
- Keep `line-length = 100` (unchanged).
- Add `ignore = ["RUF002", "RUF003"]` to `[tool.ruff.lint]` for portfolio symmetry.

## Consequences

- Lint, strict type-check, and the full 109-test suite now run on every push and PR. mypy strict
  passes against the pinned `numpy==1.26.4` stubs (a newer numpy's `savez_compressed` stub reports a
  spurious error; CI uses the pin, so the gate is clean).
- The one test needing pyg-lib (`LinkNeighborLoader`) skips cleanly if the PyG wheel index is
  unavailable, so a wheel hiccup degrades to 108 passed / 1 skipped rather than a red build.
- Ruff config now matches `mcp-router-eval` in rule families and the unicode carve-out, differing
  only in `line-length` (100 vs 120), by design.

## Alternatives considered

- **Widen to 120 to share one portfolio width.** Rejected: loosens a gate that already passes at 100.
- **Enforce via a pre-commit hook instead of CI.** Rejected: pre-commit is opt-in per developer; CI
  is the non-bypassable gate. (A hook can be added later as a convenience, not a replacement.)
- **Skip the RUF002/003 ignore since there is no ambiguous unicode here today.** Rejected: config
  symmetry with `mcp-router-eval` is cheap and future-proofs GNN notation in this repo.
