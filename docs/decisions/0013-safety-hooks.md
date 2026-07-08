# ADR 0013 — Deterministic safety hooks (PreToolUse) for unsafe Bash

- Status: Accepted
- Date: 2026-07-08

## Context

`CLAUDE.md` is loaded as **guidance, not enforced configuration**. Claude Code
reads it as context (memory) and may not follow it on every turn — in practice we
observe roughly ~70% adherence. This has already bitten us: CLAUDE.md forbids
`sleep`/`until`/`while` wait-loops on background jobs, yet we have repeatedly hit
exactly that failure mode — a poll loop that outlives a finished job and burns the
session. Guidance alone could not prevent it.

The reliable, deterministic guarantee in Claude Code is a **PreToolUse hook** that
inspects a tool call before it runs and **exits with code 2 to block it**. Verified
against the official hooks documentation (https://code.claude.com/docs/en/hooks):

- **Exit code 2 blocks the call.** The "Exit code 2 behavior per event" table lists
  `PreToolUse` → *Can block? Yes → "Blocks the tool call"*, and on exit 2 the hook's
  **stderr is fed back to Claude** as the blocking message.
- **Input arrives on stdin as JSON**; for the Bash tool the command text is at
  `tool_input.command` (docs show `COMMAND=$(jq -r '.tool_input.command' < /dev/stdin)`).
- **Registration schema:** `settings.json` → `hooks.PreToolUse` is an array of
  `{ "matcher": "Bash", "hooks": [ { "type": "command", "command": "…" } ] }`.
- **`${CLAUDE_PROJECT_DIR}`** resolves to the project root and is available to hook
  commands, so a committed script can be referenced portably.

Some other actions are also safety-critical and better *enforced* than merely
requested: raw OSM data and derived artifacts must never be committed (they are
gitignored and license-separated per ADR-0002/0007), and `git push` is a human
action in our workflow (commits are local until a person pushes).

## Decision

Add a **PreToolUse hook on the `Bash` tool** that deterministically **BLOCKS
(exit 2, with a message fed back to Claude)** a small, PRECISE set of patterns.
The hook lives in `.claude/hooks/block-unsafe-bash.sh` (committed, so the guarantee
is shared) and is registered in `.claude/settings.json`.

Blocked patterns:

1. **Wait/poll loops** — an `until` or `while` loop combined with `sleep` in the
   same command (the exact pattern we keep hitting). Message: read the job's output
   file ONCE for the final line; do not poll.
2. **Committing raw data / artifacts** — `git add` or `git commit` whose command
   text references `*.osm.pbf`, `data/`, or `artifacts/` (defense-in-depth on top
   of `.gitignore`). Message: these are gitignored ODbL/derived data (ADR-0002/0007).
3. **`git push`** — blocked outright; push is a human action in our workflow.

**The patterns MUST be precise to avoid false positives.** A bare `sleep N`
(one-off sleep, fine), a `while` loop with no `sleep` (normal stream processing),
and a legitimate `git add` of source files must all PASS. Enforcement is
deterministic; `CLAUDE.md` retains the human-readable rationale — the hook is the
mechanism, CLAUDE.md is the explanation.

## Consequences

- These three rules become **guarantees, not suggestions**. The wait-loop rule in
  particular can no longer be violated by the agent.
- The hook runs with the **user's shell permissions**, so it must be reviewed,
  minimal, and fast (pure `jq` + `grep`/`case`, single-digit ms) — it adds latency
  to every Bash call. It does no network and no writes; it only reads stdin.
- Because it is committed under `.claude/` and versioned, changes are auditable.
- **Parked note:** if false positives appear in practice, tighten the regex rather
  than loosen the intent; the versioned hook makes such changes reviewable.

## Alternatives considered

- **CLAUDE.md-only (status quo):** rejected — advisory, ~70% adherence, already
  demonstrably failing for wait loops. Kept for rationale, not enforcement.
- **Permission deny-rules (`permissions.deny`):** Claude Code permission rules can
  deny a tool call by pattern and are the right tool for *coarse, path/prefix-style*
  bans. `git push` and raw-data commits are partially expressible this way, but a
  permission rule matches command shape, not composed shell semantics, and cannot
  express "`while`/`until` *together with* `sleep`" — the precise wait-loop pattern
  that is our primary motivation. We therefore enforce all three in one hook for a
  single reviewable mechanism and a custom, actionable block message per pattern;
  the hook subsumes what a deny-rule would cover.
- **HTTP / prompt / agent hook types:** rejected — overkill and slower; a local
  `command` hook is the fastest sufficient mechanism and runs offline.

## References

- **Claude Code hooks documentation** — *verified* 2026-07-08,
  https://code.claude.com/docs/en/hooks : the "Exit code 2 behavior per event"
  table (`PreToolUse` → *Yes* → "Blocks the tool call"); stdin JSON input with
  `tool_input.command` (`jq -r '.tool_input.command'`); the
  `hooks.PreToolUse[].matcher` + `hooks[].{type:"command",command}` settings schema;
  and `${CLAUDE_PROJECT_DIR}` as the project-root path variable.
- **ADR-0002** (code MIT / data ODbL separation) and **ADR-0007** (JSON source of
  truth, `.pt`/artifacts derived & gitignored) — why raw data/artifacts must not be
  committed.
- **`CLAUDE.md`** — the human-readable operating contract this hook enforces a
  subset of (the wait-loop prohibition in particular).
