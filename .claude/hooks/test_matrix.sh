#!/usr/bin/env bash
# Test harness for block-unsafe-bash.sh. Cases live here as data (read at runtime),
# so the harness's own command line carries no unsafe tokens for the live hook to
# trip over. Run: bash .claude/hooks/test_matrix.sh
set -u
H="$(dirname "$0")/block-unsafe-bash.sh"

# expected_exit <TAB> label <TAB> command
run() {
  local want="$1" label="$2" cmd="$3" out ec
  out=$(printf '%s' "$cmd" | jq -Rs '{tool_input:{command:.}}' | "$H" 2>&1); ec=$?
  local verdict="FAIL"; [ "$ec" = "$want" ] && verdict="PASS"
  printf '%-4s exit=%s(want %s) | %-26s | %s\n' "$verdict" "$ec" "$want" "$label" "$cmd"
  [ "$verdict" = "PASS" ]
}

fails=0
echo "===== SHOULD BLOCK (exit 2) ====="
run 2 "wait-loop until+sleep" 'until grep done f; do sleep 15; done' || fails=$((fails+1))
run 2 "wait-loop while+sleep" 'while ! test -f done; do sleep 5; done' || fails=$((fails+1))
run 2 "git push"              'git push origin main' || fails=$((fails+1))
run 2 "commit raw data pbf"   'git add data/raw/x.osm.pbf' || fails=$((fails+1))
run 2 "commit artifacts"      'git add artifacts/graph.json' || fails=$((fails+1))

echo
echo "===== SHOULD ALLOW (exit 0) — no false positives ====="
run 0 "bare sleep"            'sleep 2' || fails=$((fails+1))
run 0 "while no sleep"        'while read line; do echo "$line"; done < f' || fails=$((fails+1))
run 0 "git add source"        'git add src/osm_link_inference/split/negative_sampling.py' || fails=$((fails+1))
run 0 "pytest"                'pytest tests/' || fails=$((fails+1))
run 0 "commit msg mentions"   'git commit -m "message mentioning data/ and artifacts/"' || fails=$((fails+1))
run 0 "push word in msg"      'git commit -m "prep before we git push later"' || fails=$((fails+1))
# The exact pattern ADR-0013 flagged: a heredoc writing a message that mentions
# data/ + artifacts/ in one segment, then git commit -F in another. Must pass.
run 0 "heredoc msg + commit -F" 'cat > /tmp/m <<EOF
body mentions data/ and artifacts/ and file.osm.pbf
EOF
git add src/x.py && git commit -F /tmp/m' || fails=$((fails+1))

echo
echo "TOTAL FAILURES: $fails"
exit "$fails"
