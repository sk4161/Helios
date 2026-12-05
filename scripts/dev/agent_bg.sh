#!/usr/bin/env bash
# A headless Claude Code subagent: for work started from another tool (Antigravity) or carried by another login.
#   scripts/dev/agent_bg.sh NAME BRIEF_FILE [AGENT]
# AGENT = an agent of .claude/agents/ (default builder). Runs `claude -p` inside the repository (so CLAUDE.md applies),
# permission mode auto (the same checks as an interactive session; nothing is bypassed), no stdin.
# Model: AGENT_MODEL overrides the agent definition's model (e.g. fable for a review the user asked for).
# Login: AGENT_LOGIN = a Claude config directory (default: the session's own login). Cap: AGENT_BUDGET USD (default 15).
# Output: logs/agents/NAME.json (the full result) and logs/agents/NAME.report.md (the report, cost, denials).
# Start it as ONE background command of the session so that its exit notifies; never poll it.
set -u
name=$1; brief=$2; agent=${3:-builder}
root=$(cd "$(dirname "$0")/../.." && pwd); cd "$root" || exit 2
out=logs/agents; mkdir -p "$out"
[ -e "$out/$name.json" ] && { echo "exists: $out/$name.json (choose another NAME)"; exit 2; }
echo "START $name $(date '+%F %T') agent=$agent" >> "$out/events.log"
[ -n "${AGENT_LOGIN:-}" ] && export CLAUDE_CONFIG_DIR=$AGENT_LOGIN
claude -p "$(cat "$brief")" --agent "$agent" \
  ${AGENT_MODEL:+--model "$AGENT_MODEL"} \
  --permission-mode auto --max-budget-usd "${AGENT_BUDGET:-15}" --output-format json \
  > "$out/$name.json" 2> "$out/$name.err" < /dev/null
rc=$?
python3 - "$out/$name.json" "$out/$name.report.md" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    head = "is_error=%s turns=%s cost_usd=%s denials=%s" % (d.get("is_error"), d.get("num_turns"),
                                                            d.get("total_cost_usd"), len(d.get("permission_denials") or []))
    body = str(d.get("result"))
except Exception as e:
    head, body = "UNREADABLE RESULT: %r" % e, open(sys.argv[1], errors="replace").read()[:2000]
open(sys.argv[2], "w").write(head + "\n\n" + body + "\n")
print(head)
PY
echo "END $name $(date '+%F %T') rc=$rc" >> "$out/events.log"
