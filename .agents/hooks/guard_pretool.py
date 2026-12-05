#!/usr/bin/env python3
"""Fail-closed PreToolUse adapter for Antigravity (.agents/hooks.json).

Single sources of truth (in .claude/, never duplicated here):
  1. .claude/hooks/guard_bash.py  - forbidden shell patterns (pkill -f, kill $(pgrep -f ...), etc.)
  2. .claude/settings.json        - permissions.deny rules (Edit(frozen/**), ...)

Contract:
  - Always outputs a single valid JSON object on stdout and exits 0.
  - Any error, timeout, missing source file, non-zero exit (other than clean exit 0), or
    unexpected invalid JSON from guard_bash.py produces {"decision": "deny", "reason": ...}.
  - Only an explicit clean pass returns {"decision": "allow"} (which lets Antigravity's
    normal permission engine evaluate allow/ask/deny; it does not bypass user deny or ask rules).
"""
import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD_BASH = ROOT / ".claude" / "hooks" / "guard_bash.py"
CLAUDE_SETTINGS = ROOT / ".claude" / "settings.json"
INNER_TIMEOUT_SEC = 5

WRITE_TOOLS = {
    "edit_file",
    "write_file",
    "replace_file_content",
    "multi_replace_file_content",
    "write_to_file",
}
READ_TOOLS = {
    "read_file",
    "view_file",
    "view_file_outline",
    "view_code_item",
    "find_by_name",
    "grep_search",
    "list_dir",
}
PATH_ARG_KEYS = (
    "Path",
    "TargetFile",
    "AbsolutePath",
    "FilePath",
    "SearchDirectory",
    "SearchPath",
    "DirectoryPath",
    "path",
    "file_path",
)


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def deny(reason: str) -> None:
    emit({"decision": "deny", "reason": reason})
    sys.exit(0)


def allow() -> None:
    emit({"decision": "allow"})
    sys.exit(0)


def load_deny_rules() -> tuple[list[str], list[str]]:
    """Read Edit(...) / Write(...) and Read(...) deny patterns from .claude/settings.json."""
    if not CLAUDE_SETTINGS.is_file():
        deny(f"guard_pretool.py: missing {CLAUDE_SETTINGS} (fail-closed)")
    try:
        data = json.loads(CLAUDE_SETTINGS.read_text(encoding="utf-8"))
    except Exception as exc:
        deny(f"guard_pretool.py: unreadable .claude/settings.json (fail-closed): {exc}")
    raw_rules = (data.get("permissions") or {}).get("deny")
    if not isinstance(raw_rules, list):
        deny("guard_pretool.py: missing permissions.deny list in .claude/settings.json (fail-closed)")
    edit_pats: list[str] = []
    read_pats: list[str] = []
    for entry in raw_rules:
        if not isinstance(entry, str):
            continue
        m = re.match(r"^(Edit|Write|Read)\((.+)\)$", entry.strip())
        if not m:
            continue
        action, pat = m.group(1), m.group(2).strip()
        if action in ("Edit", "Write"):
            edit_pats.append(pat)
        elif action == "Read":
            read_pats.append(pat)
    return edit_pats, read_pats


def _candidate_paths(raw: str, cwd: Path) -> list[str]:
    expanded = os.path.expanduser(raw)
    p = Path(expanded)
    cands = []
    if p.is_absolute():
        cands.append(os.path.abspath(str(p)))
        cands.append(os.path.realpath(str(p)))
    else:
        for base in (cwd, ROOT):
            joined = base / p
            cands.append(os.path.abspath(str(joined)))
            cands.append(os.path.realpath(str(joined)))
    return list(dict.fromkeys(cands))


def _pattern_prefix(pat: str) -> tuple[str, bool]:
    """Return (resolved_base, is_recursive) for patterns like 'frozen/**' or '~/dir/sealed/**'."""
    recursive = pat.endswith("/**") or pat.endswith("/*")
    stripped = pat[:-3] if pat.endswith("/**") else (pat[:-2] if pat.endswith("/*") else pat)
    expanded = os.path.expanduser(stripped)
    p = Path(expanded)
    if not p.is_absolute():
        p = ROOT / p
    return os.path.abspath(str(p)), recursive


def path_matches_pattern(raw_target: str, pat: str, cwd: Path) -> bool:
    if not raw_target:
        return False
    targets = _candidate_paths(raw_target, cwd)
    base_abs, recursive = _pattern_prefix(pat)
    base_real = os.path.realpath(base_abs)
    bases = list(dict.fromkeys([base_abs, base_real]))
    has_glob = any(ch in pat for ch in "*?[") and not (
        pat.endswith("/**") and not any(ch in pat[:-3] for ch in "*?[")
    )
    for t in targets:
        for b in bases:
            if recursive and not has_glob:
                if t == b or t.startswith(b.rstrip("/") + "/"):
                    return True
            elif has_glob:
                expanded_pat = os.path.expanduser(pat)
                full_pat = expanded_pat if os.path.isabs(expanded_pat) else str(ROOT / expanded_pat)
                if fnmatch.fnmatch(t, full_pat):
                    return True
                if pat.endswith("/**"):
                    dir_pat = full_pat[:-3]
                    if t == dir_pat or t.startswith(dir_pat.rstrip("/") + "/"):
                        return True
            else:
                if t == b or t.startswith(b.rstrip("/") + "/"):
                    return True
    return False


def check_shell_read_denies(cmd: str, read_pats: list[str]) -> str | None:
    """Defense in depth: block shell commands referencing any Read(...) denied directory."""
    home = str(Path.home())
    for pat in read_pats:
        base_abs, _ = _pattern_prefix(pat)
        base_real = os.path.realpath(base_abs)
        needles = {base_abs, base_real}
        for b in (base_abs, base_real):
            if b.startswith(home + "/"):
                rel = b[len(home) + 1 :]
                needles.add("~/" + rel)
                needles.add("$HOME/" + rel)
                needles.add("${HOME}/" + rel)
                needles.add(rel)
        for needle in needles:
            if needle and needle in cmd:
                return (
                    f"Blocked by .agents/hooks/guard_pretool.py (rule Read({pat}) from "
                    f".claude/settings.json): command references protected path {needle!r}."
                )
    return None


def run_guard_bash(cmd: str) -> None:
    if not GUARD_BASH.is_file():
        deny(f"guard_pretool.py: missing {GUARD_BASH} (fail-closed)")
    payload = json.dumps({"tool_input": {"command": cmd}})
    try:
        proc = subprocess.run(
            [sys.executable, str(GUARD_BASH)],
            input=payload,
            text=True,
            capture_output=True,
            timeout=INNER_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        deny(f"guard_pretool.py: .claude/hooks/guard_bash.py timed out after {INNER_TIMEOUT_SEC}s (fail-closed)")
    except Exception as exc:
        deny(f"guard_pretool.py: failed to run .claude/hooks/guard_bash.py (fail-closed): {exc}")

    if proc.returncode == 2:
        msg = proc.stderr.strip() or "Blocked by .claude/hooks/guard_bash.py"
        deny(msg)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "(no output)"
        deny(
            f"guard_pretool.py: .claude/hooks/guard_bash.py exited with status "
            f"{proc.returncode} (fail-closed): {detail}"
        )
    out = proc.stdout.strip()
    if out:
        try:
            parsed = json.loads(out)
        except Exception as exc:
            deny(f"guard_pretool.py: .claude/hooks/guard_bash.py printed invalid JSON on stdout (fail-closed): {exc}")
        if isinstance(parsed, dict):
            hso = parsed.get("hookSpecificOutput")
            if isinstance(hso, dict) and hso.get("permissionDecision") == "deny":
                deny(str(hso.get("permissionDecisionReason") or "Blocked by guard_bash.py"))
            if parsed.get("decision") == "deny":
                deny(str(parsed.get("reason") or "Blocked by guard_bash.py"))


def main() -> None:
    raw = sys.stdin.read()
    try:
        event = json.loads(raw) if raw.strip() else None
    except Exception as exc:
        deny(f"guard_pretool.py: invalid JSON on stdin (fail-closed): {exc}")
    if not isinstance(event, dict):
        deny("guard_pretool.py: expected JSON object on stdin (fail-closed)")

    tc = event.get("toolCall")
    if not isinstance(tc, dict):
        deny("guard_pretool.py: missing toolCall object (fail-closed)")

    name = str(tc.get("name") or "")
    args = tc.get("args")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        deny("guard_pretool.py: malformed toolCall.args (fail-closed)")

    cwd = Path(str(event.get("cwd") or ROOT))
    edit_pats, read_pats = load_deny_rules()

    if name == "run_command":
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        run_guard_bash(cmd)
        sealed_err = check_shell_read_denies(cmd, read_pats)
        if sealed_err:
            deny(sealed_err)
        allow()

    target_paths = [str(args[k]) for k in PATH_ARG_KEYS if args.get(k)]
    if name in WRITE_TOOLS:
        for tp in target_paths:
            for pat in edit_pats:
                if path_matches_pattern(tp, pat, cwd):
                    deny(
                        f"Blocked by .agents/hooks/guard_pretool.py (rule Edit({pat}) from "
                        f".claude/settings.json): writing/editing {tp} is forbidden."
                    )
            for pat in read_pats:
                if path_matches_pattern(tp, pat, cwd):
                    deny(
                        f"Blocked by .agents/hooks/guard_pretool.py (rule Read({pat}) from "
                        f".claude/settings.json): accessing {tp} is forbidden."
                    )
        allow()

    if name in READ_TOOLS:
        for tp in target_paths:
            for pat in read_pats:
                if path_matches_pattern(tp, pat, cwd):
                    deny(
                        f"Blocked by .agents/hooks/guard_pretool.py (rule Read({pat}) from "
                        f".claude/settings.json): reading {tp} is forbidden."
                    )
        allow()

    allow()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        deny(f"guard_pretool.py: unhandled error (fail-closed): {exc!r}")
