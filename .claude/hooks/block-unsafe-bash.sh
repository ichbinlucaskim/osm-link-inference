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
# Precision (avoid false positives, ADR-0013 + ADR-0014 tightening):
#   - Quoted strings are stripped before matching, so a command whose *message*
#     merely mentions a token (e.g. `git commit -m "touches data/ and artifacts/"`)
#     is NOT blocked.
#   - The raw-data check runs per command SEGMENT (split on ; && || | newlines):
#     git add/commit are simple commands that never span a separator, so a heredoc
#     body feeding a message file lands in its own (non-git) segment and is ignored.
#   - A bare `sleep N`, a `while` without `sleep`, and a `git add` of source pass.

set -euo pipefail

CMD="$(jq -r '.tool_input.command // empty')"
[ -z "$CMD" ] && exit 0   # non-Bash tool or empty command -> allow

# Strip single- and double-quoted substrings (message text, quoted args) so that
# tokens appearing only inside a string never trigger a block.
strip_quotes() { sed -E "s/\"[^\"]*\"//g; s/'[^']*'//g"; }

SCAN="$(printf '%s' "$CMD" | strip_quotes)"

block() {
  echo "BLOCKED by .claude/hooks/block-unsafe-bash.sh (ADR-0013): $1" >&2
  exit 2
}

# --- Pattern 1: wait/poll loop = (until | while) AND sleep in the command ---
# Checked over the whole (quote-stripped) command because a loop legitimately
# spans `;` separators. A lone `sleep 2` or a `while` without `sleep` is fine.
if printf '%s' "$SCAN" | grep -Eq '(^|[^[:alnum:]_])(until|while)([^[:alnum:]_])' \
   && printf '%s' "$SCAN" | grep -Eq '(^|[^[:alnum:]_])sleep[[:space:]]'; then
  block "wait/poll loop (until/while + sleep). Read the background job's output file ONCE for the final pass/fail line — do not poll. See CLAUDE.md."
fi

# --- Pattern 2: committing raw data / artifacts (per-segment, quote-stripped) ---
# Split on ; && || | and newlines; inspect only git add/commit segments.
segments="$(printf '%s' "$CMD" | sed -E 's/&&/\n/g; s/\|\|/\n/g; s/\|/\n/g' | tr ';' '\n')"
while IFS= read -r seg; do
  printf '%s' "$seg" | grep -Eq '(^|[^[:alnum:]_])git[[:space:]]+(add|commit)([^[:alnum:]_]|$)' || continue
  stripped="$(printf '%s' "$seg" | strip_quotes)"
  if printf '%s' "$stripped" | grep -Eq '(\.osm\.pbf|(^|[^[:alnum:]_./])(data|artifacts)/)'; then
    block "git add/commit references raw data or artifacts (*.osm.pbf, data/, artifacts/). These are gitignored ODbL/derived data (ADR-0002/0007) — never commit them."
  fi
done <<EOF
$segments
EOF

# --- Pattern 3: git push (quote-stripped whole command) ---
if printf '%s' "$SCAN" | grep -Eq '(^|[^[:alnum:]_])git[[:space:]]+push([^[:alnum:]_]|$)'; then
  block "git push is a human action in our workflow (ADR-0013). Commit locally and let a person push."
fi

exit 0
