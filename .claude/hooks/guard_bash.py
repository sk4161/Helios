#!/usr/bin/env python3
"""PreToolUse hook for the Bash tool (see .claude/settings.json). Blocks the three shell patterns that killed or hung our
own shells several times (docs/notebook: "pgrep -f gotcha"):
  pkill -f PATTERN / kill $(pgrep -f PATTERN) / pgrep -f PATTERN | xargs kill   -> PATTERN is part of the calling command
      line, so the caller is killed too (also through ssh: the remote shell carries the pattern);
  while pgrep -f PATTERN; do sleep ...                                          -> matches itself and never ends.
Exit code 2 + a message on stderr = the call is refused and the message goes back to the model. Anything else passes.
Test:  echo '{"tool_input":{"command":"pkill -f foo"}}' | python3 .claude/hooks/guard_bash.py; echo $?"""
import json
import re
import sys

try:
    cmd = (json.load(sys.stdin).get("tool_input") or {}).get("command") or ""
except Exception:
    sys.exit(0)
F = r"-[a-zA-Z]*f\b"
why = None
if re.search(rf"\bpkill\b[^|;&\n]*\s{F}", cmd):
    why = "`pkill -f PATTERN` also kills the shell that runs it (the pattern is in its own command line)"
elif re.search(rf"\bkill\b[^;\n]*(\$\(|`)\s*pgrep\b[^)`]*\s{F}", cmd) or re.search(rf"\bpgrep\s+{F}[^|\n]*\|\s*xargs[^|\n]*\bkill\b", cmd):
    why = "`kill $(pgrep -f PATTERN)` also kills the shell that runs it (the pattern is in its own command line)"
else:
    m = re.search(rf"\b(while|until)\b[^;\n]*\bpgrep\s+{F}\s+(\S+)", cmd)
    if m and "[" not in m.group(2):
        why = "a waiter on `pgrep -f PATTERN` matches its own command line and never ends"
if why:
    print(f"Blocked by .claude/hooks/guard_bash.py: {why}. Read the PID in one command (ps -o pid=,args= | grep '[x]yz'), "
          "kill it by number in the next; wait on a log line or a PID instead of a process pattern. "
          "If this text is only being written into a file, use the Write or Edit tool.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
