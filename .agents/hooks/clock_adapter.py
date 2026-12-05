#!/usr/bin/env python3
"""Clock hook adapter for Antigravity (.agents/hooks.json), mirroring .claude/hooks/clock.py.

Separate log files (same JSONL schema as .claude/hooks/clock.py, under untracked logs/time/):
  logs/time/agy_turns.jsonl   - finished Antigravity turns (kept separate from Claude Code's
                                turns.jsonl so the two tools never overwrite or skew each
                                other's measured speeds and `clock.py backfill` never wipes them)
  logs/time/agy_bash.jsonl    - Antigravity run_command durations (same schema as bash.jsonl)
  logs/time/.agy_state/       - per-conversation deduplication state so PreInvocation injects
                                a [clock] systemMessage ONLY when the text changes

Events handled (always exits 0 and prints valid JSON so a clock fault never stops work):
  PreInvocation               - injects [clock] on turn start or right after a run_command,
                                and emits {} when nothing changed
  PostToolUse (run_command)   - records command duration in agy_bash.jsonl and queues a short
                                [clock] duration note for the next PreInvocation
  Stop                        - appends the finished turn from transcript_full.jsonl to agy_turns.jsonl

Manual CLI (matches .claude/hooks/clock.py):
  python3 .agents/hooks/clock_adapter.py past PATTERN   # searches BOTH bash.jsonl and agy_bash.jsonl + bg.sh logs
  python3 .agents/hooks/clock_adapter.py rates          # prints measured Antigravity (or baseline) speeds
"""
import datetime as dt
import fcntl
import json
import os
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "time"
CLAUDE_TURNS = LOG / "turns.jsonl"
CLAUDE_BASH = LOG / "bash.jsonl"
AGY_TURNS = LOG / "agy_turns.jsonl"
AGY_BASH = LOG / "agy_bash.jsonl"
STATE_DIR = LOG / ".agy_state"
WAITS = {"ask_question"}
EDIT_TOOLS = {"write_file", "edit_file", "replace_file_content", "multi_replace_file_content", "write_to_file"}


def parse_ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def span(s: float) -> str:
    n = int(round(max(0.0, s)))
    if n < 60:
        return f"{n}s"
    return f"{n // 60}m{n % 60:02d}s" if n < 3600 else f"{n // 3600}h{n % 3600 // 60:02d}m"


def read_jsonl(p: Path) -> list[dict]:
    recs: dict[tuple, dict] = {}
    if p.exists():
        for line in p.open(encoding="utf-8", errors="replace"):
            try:
                r = json.loads(line)
                recs[(r.get("session"), r.get("start") or r.get("at"))] = r
            except ValueError:
                pass
    return sorted(recs.values(), key=lambda r: r.get("start") or r.get("at") or 0)


def append_jsonl(p: Path, rec: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec) + "\n"
    with p.open("a", encoding="utf-8") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(line)
            f.flush()
        finally:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


def quantile(vals: list[float], p: float) -> float:
    v = sorted(vals)
    return v[min(len(v) - 1, int(p * len(v)))]


def format_rates(rs: list[dict], label: str) -> str:
    rs = [r for r in rs if r.get("calls")][-400:]
    if len(rs) < 10:
        return ""
    out = [f"own time per tool call {st.median(r['own_s'] / r['calls'] for r in rs):.0f}s"]
    for name, lo, hi in (("1-3 calls", 1, 3), ("4-10 calls", 4, 10), ("11-30 calls", 11, 30), ("31+ calls", 31, 9999)):
        g = [r["s"] for r in rs if lo <= r["calls"] <= hi]
        if len(g) >= 5:
            out.append(f"{name}: median {span(st.median(g))}, 9 of 10 under {span(quantile(g, 0.9))} (n={len(g)})")
    return f"Measured over the last {len(rs)} {label} turns here: " + "; ".join(out) + "."


def state_path(conv_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id or "default")[:80]
    return STATE_DIR / f"{safe}.json"


def load_state(conv_id: str) -> dict:
    p = state_path(conv_id)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def save_state(conv_id: str, st_obj: dict) -> None:
    p = state_path(conv_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(st_obj), encoding="utf-8")
    os.replace(tmp, p)


def union_intervals(iv: list[tuple[float, float]]) -> float:
    total, end = 0.0, 0.0
    for a, b in sorted(iv):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def read_transcript_tail(path: str, max_bytes: int = 4 << 20) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            f.readline()  # discard partial first line
        raw_lines = f.read().splitlines()
    steps = []
    for raw in raw_lines:
        if not raw.strip():
            continue
        try:
            d = json.loads(raw)
            if isinstance(d, dict) and d.get("created_at"):
                steps.append(d)
        except ValueError:
            pass
    return steps


def first_transcript_ts(path: str) -> float | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        for raw in f:
            try:
                d = json.loads(raw)
                if isinstance(d, dict) and d.get("created_at"):
                    return parse_ts(d["created_at"])
            except ValueError:
                continue
    return None


def parse_last_turn(path: str, session_id: str) -> dict | None:
    steps = read_transcript_tail(path)
    if not steps:
        return None
    last_user_idx = None
    for i, s in enumerate(steps):
        if s.get("type") == "USER_INPUT":
            last_user_idx = i
    if last_user_idx is None:
        return None
    turn_steps = steps[last_user_idx:]
    start = parse_ts(turn_steps[0]["created_at"])
    end = max(parse_ts(s["created_at"]) for s in turn_steps)
    now = time.time()
    if now > end:
        end = now

    calls = 0
    lines = 0
    files: list[str] = []
    tool_iv: list[tuple[float, float]] = []
    wait_iv: list[tuple[float, float]] = []

    for idx, s in enumerate(turn_steps):
        if s.get("type") != "PLANNER_RESPONSE":
            continue
        tcs = s.get("tool_calls") or []
        if not tcs:
            continue
        step_t = parse_ts(s["created_at"])
        next_t = parse_ts(turn_steps[idx + 1]["created_at"]) if idx + 1 < len(turn_steps) else end
        has_wait = False
        for tc in tcs:
            calls += 1
            tname = tc.get("name") or ""
            args = tc.get("args") or {}
            if tname in WAITS:
                has_wait = True
            if tname in EDIT_TOOLS:
                txt = str(args.get("Content") or args.get("Replacement") or args.get("ReplacementContent") or "")
                lines += txt.count("\n") + 1 if txt else 0
                fp = args.get("Path") or args.get("TargetFile") or ""
                if fp:
                    bn = os.path.basename(str(fp))
                    if bn and bn not in files:
                        files.append(bn)
        if next_t > step_t:
            (wait_iv if has_wait else tool_iv).append((step_t, next_t))

    wait_s = union_intervals(wait_iv)
    tool_s = union_intervals(tool_iv)
    total_s = round(max(0.0, end - start - wait_s), 1)
    own_s = round(max(0.0, total_s - tool_s), 1)
    return {
        "session": session_id,
        "start": start,
        "end": end,
        "kind": "antigravity",
        "calls": calls,
        "lines": lines,
        "files": files,
        "s": total_s,
        "own_s": own_s,
    }


def build_turn_clock(e: dict) -> str:
    now = time.time()
    agy_rs = read_jsonl(AGY_TURNS)
    bits = [dt.datetime.now().astimezone().strftime("Now %F %H:%M %Z.")]

    t_first = first_transcript_ts(str(e.get("transcriptPath") or ""))
    if t_first is not None:
        bits.append(f"Session started {span(now - t_first)} ago.")
    conv_id = str(e.get("conversationId") or "")
    prev = [r for r in agy_rs if r.get("session") == conv_id]
    if prev:
        bits.append(f"Last reply ended {span(now - prev[-1]['end'])} ago.")

    big = [r for r in agy_rs if r.get("calls", 0) >= 4][-4:]
    if big:
        bits.append(
            "Latest longer Antigravity turns: "
            + "; ".join(
                f"{span(r['s'])} for {r['calls']} calls" + (f" ({', '.join(r['files'][:2])})" if r.get("files") else "")
                for r in big
            )
            + "."
        )

    rate_str = format_rates(agy_rs, "Antigravity")
    if not rate_str:
        rate_str = format_rates(read_jsonl(CLAUDE_TURNS), "Claude Code baseline")
    if rate_str:
        bits.append(rate_str)
    bits.append(
        "Estimate your own work by tool calls and measured speeds, never human time; "
        "compute and waiting: `python3 .agents/hooks/clock_adapter.py past PATTERN`."
    )
    return "[clock] " + " ".join(b for b in bits if b)


def on_pre_invocation(e: dict) -> dict:
    conv_id = str(e.get("conversationId") or "")
    st_obj = load_state(conv_id)
    now = time.time()
    inv_num = e.get("invocationNum")
    user_in = str(e.get("lastUserInput") or "")

    candidate = ""
    pending_bash = st_obj.pop("pending_bash_note", None)
    if pending_bash:
        candidate = f"[clock] {pending_bash}"
    elif inv_num == 0 or user_in != st_obj.get("last_turn_input"):
        candidate = build_turn_clock(e)
        st_obj["last_turn_input"] = user_in

    st_obj["last_preinv_ts"] = now
    last_text = st_obj.get("last_clock_text") or ""
    if candidate and candidate != last_text:
        st_obj["last_clock_text"] = candidate
        save_state(conv_id, st_obj)
        return {"injectSteps": [{"systemMessage": {"systemMessage": candidate}}]}

    save_state(conv_id, st_obj)
    return {}


def on_post_tool(e: dict) -> dict:
    tc = e.get("toolCall") or {}
    if tc.get("name") != "run_command":
        return {}
    args = tc.get("args") or {}
    cmd = str(args.get("CommandLine") or args.get("command") or "")[:300]
    conv_id = str(e.get("conversationId") or "")
    now = time.time()
    at_hms = dt.datetime.now().strftime("%T")

    # Estimate start time from the latest step in transcript_full.jsonl or last PreInvocation
    started_at = None
    steps = read_transcript_tail(str(e.get("transcriptPath") or ""), max_bytes=256 * 1024)
    for s in reversed(steps):
        if s.get("type") == "PLANNER_RESPONSE":
            for call in s.get("tool_calls") or []:
                if call.get("name") == "run_command" and (call.get("args") or {}).get("CommandLine") == args.get("CommandLine"):
                    started_at = parse_ts(s["created_at"])
                    break
            if started_at is not None:
                break
    st_obj = load_state(conv_id)
    if started_at is None and isinstance(st_obj.get("last_preinv_ts"), (int, float)):
        started_at = float(st_obj["last_preinv_ts"])

    dur = round(max(0.0, now - started_at), 1) if started_at is not None else None
    append_jsonl(AGY_BASH, {"at": started_at if started_at is not None else now, "s": dur, "cmd": cmd})
    note = f"last run_command took {dur:.1f}s, ended {at_hms}" if dur is not None else f"last run_command ended {at_hms}"
    if e.get("error"):
        note += f" (error: {str(e['error'])[:80]})"
    st_obj["pending_bash_note"] = note
    save_state(conv_id, st_obj)
    return {}


def on_stop(e: dict) -> dict:
    conv_id = str(e.get("conversationId") or "")
    rec = parse_last_turn(str(e.get("transcriptPath") or ""), conv_id)
    if rec:
        append_jsonl(AGY_TURNS, rec)
    return {}


def cmd_past(pat: str) -> None:
    """Runs of 5 s or more across Claude Code (bash.jsonl), Antigravity (agy_bash.jsonl), and bg.sh logs."""
    jobs = []
    run_dir = ROOT / "logs" / "run"
    if run_dir.exists():
        for f in run_dir.glob("*.log"):
            txt = f.read_text(errors="replace")
            a = re.match(r"BG_START (\S+) (\S+ \S+)", txt)
            b = re.search(r"^BG_END \S+ (\S+ \S+) rc=(\d+)", txt[-4000:], re.M)
            if a and b:
                x, y = (dt.datetime.fromisoformat(v).timestamp() for v in (a[2], b[1]))
                jobs.append((a[1], x, y - x, b[2]))
    rows = []
    for src, path in (("claude", CLAUDE_BASH), ("agy", AGY_BASH)):
        for r in read_jsonl(path):
            cmd = str(r.get("cmd") or "")
            if pat not in cmd:
                continue
            cmd_1 = cmd.replace("\n", " ")
            if r.get("s") is not None:
                rows.append((r["at"], float(r["s"]), f"[{src}] {cmd_1}"))
            else:
                rows += [
                    (x, s, f"[{src} background rc={rc}] {cmd_1}")
                    for n, x, s, rc in jobs
                    if f"bg.sh {n} " in cmd_1 and abs(x - r["at"]) < 60
                ]
    rows = sorted(r for r in rows if r[1] >= 5)
    if not rows:
        print(f"no earlier run of 5 s or more contains {pat!r}")
        return
    print(f"{len(rows)} runs, median {span(st.median(r[1] for r in rows))}, longest {span(max(r[1] for r in rows))}; latest:")
    for a, s, c in rows[-12:]:
        print(f"  {dt.datetime.fromtimestamp(a):%m-%d %H:%M}  {span(s):>7}  {c[:120]}")


def cmd_rates() -> None:
    agy_str = format_rates(read_jsonl(AGY_TURNS), "Antigravity")
    claude_str = format_rates(read_jsonl(CLAUDE_TURNS), "Claude Code")
    if agy_str:
        print(agy_str)
    else:
        print("Antigravity: fewer than 10 recorded turns in logs/time/agy_turns.jsonl yet.")
    if claude_str:
        print(claude_str)


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["past"] and len(args) >= 2:
        cmd_past(args[1])
        return
    if args[:1] == ["rates"]:
        cmd_rates()
        return

    out: dict = {}
    try:
        raw = sys.stdin.read()
        e = json.loads(raw) if raw.strip() else {}
        ev = e.get("hookEventName")
        if ev == "PreInvocation":
            out = on_pre_invocation(e)
        elif ev == "PostToolUse":
            out = on_post_tool(e)
        elif ev == "Stop":
            out = on_stop(e)
    except Exception as exc:
        try:
            append_jsonl(LOG / "agy_errors.jsonl", {"at": time.time(), "error": repr(exc)})
        except Exception:
            pass
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
