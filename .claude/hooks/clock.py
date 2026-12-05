#!/usr/bin/env python3
"""Gives the model the clock it does not have, and the measured speed of its own past work (see .claude/settings.json).

As a hook (event JSON on stdin; always exits 0, so a fault here never blocks a session):
  UserPromptSubmit        -> adds: time now, session age, pause since the last activity, recent turns with their real
                             duration, and the measured speed that estimates are converted with
  PostToolUse(Failure)    -> Bash only: adds how long the command took, and keeps it in logs/time/bash.jsonl
  Stop                    -> appends the finished turn (seconds, tool calls, files, lines) to logs/time/turns.jsonl
By hand:
  clock.py past PATTERN   earlier durations of commands containing PATTERN (foreground, and jobs run through bg.sh)
  clock.py rates          the measured speed, as the hook prints it
  clock.py backfill       rebuild turns.jsonl and bash.jsonl from the transcripts on this machine
Nothing of the conversation is stored: a turn is named by the files it edited. logs/time/ is not tracked."""
import datetime as dt
import json
import os
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "time"
TURNS, BASH = LOG / "turns.jsonl", LOG / "bash.jsonl"
WAITS = {"AskUserQuestion", "ExitPlanMode"}  # time the user spends answering


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def span(s):
    s = int(round(s))
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m{s % 60:02d}s" if s < 3600 else f"{s // 3600}h{s % 3600 // 60:02d}m"


def entries(lines):
    for line in lines:
        if b'"type":"user"' in line or b'"type":"assistant"' in line:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") in ("user", "assistant") and d.get("timestamp") and not d.get("isSidechain"):
                yield d


def blocks(d):
    c = (d.get("message") or {}).get("content")
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def is_start(d):
    return d["type"] == "user" and bool(d.get("origin") or d.get("promptSource")) and not any(b.get("type") == "tool_result" for b in blocks(d))


def union(iv):
    total, end = 0.0, 0.0
    for a, b in sorted(iv):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def turns(lines, session):
    """Finished turns and foreground Bash durations found in transcript lines."""
    out, bash, cur, open_ = [], [], None, {}
    for d in entries(lines):
        t = ts(d["timestamp"])
        if is_start(d):
            cur = {"session": session, "start": t, "end": t, "kind": (d.get("origin") or {}).get("kind", "headless"), "calls": 0, "lines": 0,
                   "files": [], "tool": [], "wait": []}
            out.append(cur)
            continue
        if cur is None:
            continue
        cur["end"] = max(cur["end"], t)
        for b in blocks(d):
            if b.get("type") == "tool_use":
                i, n = b.get("input") or {}, b.get("name")
                open_[b["id"]] = (t, n, i)
                cur["calls"] += 1
                if n in ("Write", "Edit"):
                    cur["lines"] += str(i.get("content") or i.get("new_string") or "").count("\n") + 1
                    f = os.path.basename(str(i.get("file_path")))
                    if f not in cur["files"]:
                        cur["files"].append(f)
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in open_:
                a, n, i = open_.pop(b["tool_use_id"])
                cur["wait" if n in WAITS else "tool"].append((a, t))
                if n == "Bash":
                    bash.append({"at": a, "s": None if i.get("run_in_background") else round(t - a, 1),
                                 "cmd": str(i.get("command"))[:300]})
    for c in out:
        wait, tool = union(c.pop("wait")), union(c.pop("tool"))
        c["s"] = round(c["end"] - c["start"] - wait, 1)      # the turn, without waiting for the user
        c["own_s"] = round(max(0.0, c["s"] - tool), 1)       # the model's own thinking and writing
    return out, bash


def tail_turns(path, session):
    """The last turn of a transcript, reading only as much of its end as needed."""
    size, n = os.path.getsize(path), 4 << 20
    while True:
        with open(path, "rb") as f:
            f.seek(max(0, size - n))
            got = turns(f.read().split(b"\n"), session)[0]
        if got or n >= size:
            return got[-1:]
        n *= 4


def read(p):
    """Records of a log, oldest first; of a turn written twice the later one counts."""
    recs = {}
    if p.exists():
        for line in p.open():
            try:
                r = json.loads(line)
                recs[(r.get("session"), r.get("start") or r.get("at"))] = r
            except ValueError:
                pass
    return sorted(recs.values(), key=lambda r: r.get("start") or r.get("at"))


def append(p, r):
    LOG.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(r) + "\n")


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def rates(rs):
    rs = [r for r in rs if r["calls"]][-400:]
    if len(rs) < 10:
        return ""
    out = [f"own time per tool call {st.median(r['own_s'] / r['calls'] for r in rs):.0f}s"]
    for name, lo, hi in (("1-3 calls", 1, 3), ("4-10 calls", 4, 10), ("11-30 calls", 11, 30), ("31+ calls", 31, 9999)):
        g = [r["s"] for r in rs if lo <= r["calls"] <= hi]
        if len(g) >= 5:
            out.append(f"{name}: median {span(st.median(g))}, 9 of 10 under {span(q(g, .9))} (n={len(g)})")
    return f"Measured over the last {len(rs)} turns here: " + "; ".join(out) + "."


def on_prompt(e):
    now, rs, bits = time.time(), read(TURNS), []
    bits.append(dt.datetime.now().astimezone().strftime("Now %F %T %Z."))
    p = e.get("transcript_path")
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            first = next(entries(f), None)
        if first:
            bits.append(f"Session started {span(now - ts(first['timestamp']))} ago.")
        last = [r for r in rs if r["session"] == e.get("session_id")]
        if last:
            bits.append(f"Last reply ended {span(now - last[-1]['end'])} ago.")
    big = [r for r in rs if r["calls"] >= 4][-4:]
    if big:
        bits.append("Latest longer turns: " + "; ".join(
            f"{span(r['s'])} for {r['calls']} calls" + (f" ({', '.join(r['files'][:2])})" if r["files"] else "") for r in big) + ".")
    bits.append(rates(rs))
    bits.append("Estimate your own work by the tool calls it needs and convert with these numbers, never by how long a "
                "person would take; compute and waiting: `python3 .claude/hooks/clock.py past PATTERN`.")
    return "[clock] " + " ".join(b for b in bits if b)


def on_tool(e):
    i, ms = e.get("tool_input") or {}, e.get("duration_ms")
    if e.get("tool_name") != "Bash":
        return None
    at = dt.datetime.now().strftime("%T")
    if i.get("run_in_background"):
        append(BASH, {"at": time.time(), "s": None, "cmd": str(i.get("command"))[:300]})
        return f"[clock] started in the background at {at}"
    if ms is None:
        return f"[clock] ended {at}"
    append(BASH, {"at": time.time() - ms / 1000, "s": round(ms / 1000, 1), "cmd": str(i.get("command"))[:300]})
    return f"[clock] took {ms / 1000:.1f}s, ended {at}"


def past(pat):
    """Runs of 5 s or more; a background command takes its duration from the log bg.sh wrote for it."""
    jobs = []
    for f in (ROOT / "logs" / "run").glob("*.log"):
        txt = f.read_text(errors="replace")
        a, b = re.match(r"BG_START (\S+) (\S+ \S+)", txt), re.search(r"^BG_END \S+ (\S+ \S+) rc=(\d+)", txt[-4000:], re.M)
        if a and b:
            x, y = (dt.datetime.fromisoformat(v).timestamp() for v in (a[2], b[1]))
            jobs.append((a[1], x, y - x, b[2]))
    rows = []
    for r in read(BASH):
        if pat not in r["cmd"]:
            continue
        cmd = r["cmd"].replace("\n", " ")
        if r["s"] is not None:
            rows.append((r["at"], r["s"], cmd))
        else:
            rows += [(x, s, f"[background rc={rc}] {cmd}") for n, x, s, rc in jobs
                     if f"bg.sh {n} " in cmd and abs(x - r["at"]) < 60]
    rows = sorted(r for r in rows if r[1] >= 5)
    if not rows:
        return print(f"no earlier run of 5 s or more contains {pat!r}")
    print(f"{len(rows)} runs, median {span(st.median(r[1] for r in rows))}, longest {span(max(r[1] for r in rows))}; latest:")
    for a, s, c in rows[-12:]:
        print(f"  {dt.datetime.fromtimestamp(a):%m-%d %H:%M}  {span(s):>7}  {c[:120]}")


def backfill():
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    T, B = [], []
    for f in (home / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))).glob("*.jsonl"):
        with f.open("rb") as fh:
            t, b = turns(fh, f.stem)
        T, B = T + t, B + b
    LOG.mkdir(parents=True, exist_ok=True)
    for p, rs, k in ((TURNS, T, "start"), (BASH, B, "at")):
        p.write_text("".join(json.dumps(r) + "\n" for r in sorted(rs, key=lambda r: r[k])))
        print(p, len(rs))


def main():
    a = sys.argv[1:]
    if a[:1] == ["past"]:
        return past(a[1])
    if a[:1] == ["rates"]:
        return print(rates(read(TURNS)))
    if a[:1] == ["backfill"]:
        return backfill()
    try:
        e = json.load(sys.stdin)
        ev, text = e.get("hook_event_name"), None
        if ev == "UserPromptSubmit":
            text = on_prompt(e)
        elif ev in ("PostToolUse", "PostToolUseFailure"):
            text = on_tool(e)
        elif ev == "Stop":
            for r in tail_turns(e["transcript_path"], e["session_id"]):
                late = time.time() - r["end"]  # the final reply is not in the transcript yet
                r["end"] += late
                r["s"], r["own_s"] = round(r["s"] + late, 1), round(r["own_s"] + late, 1)
                append(TURNS, r)
        if text:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": ev, "additionalContext": text}}))
    except Exception as x:  # a clock must never stop the work; the reason is kept
        try:
            append(LOG / "errors.jsonl", {"at": time.time(), "error": repr(x)})
        except Exception:
            pass


main()
