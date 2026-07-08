#!/usr/bin/env bash
# PreToolUse hook (ADR-0013): deterministically block unsafe Bash commands.
#
# Reads the tool call as JSON on stdin, extracts tool_input.command, and exits 2
# (blocks the call, stderr fed back to Claude — verified: code.claude.com/docs/en/hooks)
# on a PRECISE match of three patterns; exits 0 otherwise. No network, no writes.
#
#   1. wait/poll loops  — `until`/`while` combined with `sleep` (CLAUDE.md forbids)
#   2. raw-data commits — `git add`/`git commit` touching *.osm.pbf | data/ | artifacts/
#   3. git push         — blocked outright (push is a human action)
#
# Precision guards against false positives: a bare `sleep N`, a `while` with no
# `sleep`, and a normal `git add` of source must all pass (exit 0).

set -euo pipefail

CMD="$(jq -r '.tool_input.command // empty')"

# Nothing to inspect (non-Bash tool or empty command) -> allow.
[ -z "$CMD" ] && exit 0

block() {
  echo "BLOCKED by .claude/hooks/block-unsafe-bash.sh (ADR-0013): $1" >&2
  exit 2
}

# --- Pattern 1: wait/poll loop = (until | while) AND sleep in the same command ---
# Require a loop keyword AND a `sleep` call. A lone `sleep 2` or a `while` without
# `sleep` does not match. `\bsleep[[:space:]]` avoids matching e.g. `sleeper`.
if printf '%s' "$CMD" | grep -Eq '(^|[^[:alnum:]_])(until|while)([^[:alnum:]_])' \
   && printf '%s' "$CMD" | grep -Eq '(^|[^[:alnum:]_])sleep[[:space:]]'; then
  block "wait/poll loop (until/while + sleep). Read the background job's output file ONCE for the final pass/fail line — do not poll. See CLAUDE.md."
fi

# --- Pattern 2: committing raw data / artifacts ---
if printf '%s' "$CMD" | grep -Eq '(^|[^[:alnum:]_])git[[:space:]]+(add|commit)([^[:alnum:]_]|$)' \
   && printf '%s' "$CMD" | grep -Eq '(\.osm\.pbf|(^|[^[:alnum:]_./])(data|artifacts)/)'; then
  block "git add/commit references raw data or artifacts (*.osm.pbf, data/, artifacts/). These are gitignored ODbL/derived data (ADR-0002/0007) — never commit them."
fi

# --- Pattern 3: git push ---
if printf '%s' "$CMD" | grep -Eq '(^|[^[:alnum:]_])git[[:space:]]+push([^[:alnum:]_]|$)'; then
  block "git push is a human action in our workflow (ADR-0013). Commit locally and let a person push."
fi

exit 0
