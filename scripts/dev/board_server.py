"""Task board in the browser: who has to do what, and what is running, on one page that refreshes itself.
  .venv/bin/python scripts/dev/board_server.py [--port 8780]         then open http://localhost:8780
The tasks are in docs/tasks.json (edited by the orchestrating session whenever something changes); the page adds what
can be read from the machine at that moment: the designers (model calls, last score, notice read), the mapping relay,
and for a task with "watch": {"file": F, "done": REGEX} whether the regex is in the file and when the file last changed.
Listens on 127.0.0.1 only; nothing is sent anywhere. Standard library only."""
import argparse
import html
import json
import re
import subprocess
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "docs" / "tasks.json"
CACHE = {}


def cached(key, ttl, fn):
    t, v = CACHE.get(key, (0, None))
    if time.time() - t > ttl:
        try:
            v = fn()
        except Exception as e:
            v = {"error": str(e)[:80]}
        CACHE[key] = (time.time(), v)
    return v


def get_json(url):
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.loads(r.read())


def ago(ts):
    if not ts:
        return "-"
    m = (time.time() - ts) / 60
    return f"{m:.0f} min ago" if m < 90 else f"{m / 60:.1f} h ago"


def grep_count(pattern, files):
    if not files:
        return 0
    r = subprocess.run(["grep", "-c", "-h", "-F", pattern] + [str(f) for f in files], capture_output=True, text=True)
    return sum(int(x) for x in r.stdout.split() if x.isdigit())


def designer(d):
    logs = ROOT / "results" / "arena" / d["arena"] / "logs"
    tr = sorted(logs.glob("builder_transcript_*.jsonl"), key=lambda f: f.stat().st_mtime)
    out = {"alive_ts": tr[-1].stat().st_mtime if tr else None}
    sp = cached(("spent", d["port"]), 15, lambda: get_json(f"http://127.0.0.1:{d['port']}/spent"))
    out["calls"] = f"{sp.get('model_calls_used', '?')} / {sp.get('model_calls_used', 0) + sp.get('model_calls_left', 0)}" if "error" not in sp else "no answer from the server"
    for name, key in (("score", "score.jsonl"), ("ask", "ask.jsonl")):
        f = logs / key
        out[name + "_ts"] = f.stat().st_mtime if f.exists() else None
    out["done_lines"] = cached(("done", d["arena"]), 30, lambda: grep_count("BUILDER DONE", [logs / "server.log"]))
    out["notice"] = cached(("notice", d["arena"]), 60, lambda: grep_count(d.get("notice_marker", "\0"), tr[-1:])) if d.get("notice_marker") else None
    return out


def watch(w):
    f = ROOT / w["file"]
    if not f.exists():
        return "no file yet", False
    if w.get("done") is None:
        return f"done ({ago(f.stat().st_mtime)})", True
    done = cached(("watch", w["file"], w["done"]), 30, lambda: bool(re.search(w["done"], f.read_text(errors="replace")[-200000:])))
    return ("done" if done is True else "in progress") + f" (last updated {ago(f.stat().st_mtime)})", done is True


CSS = """
:root{--bg:#f6f5f1;--card:#fff;--ink:#1f2328;--mute:#6b7280;--line:#e3e1da;--you:#b4530a;--me:#1d5fa8;--run:#3b7a57;--done:#8a8f98;--warn:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--card:#1f2228;--ink:#e6e8eb;--mute:#9aa1ab;--line:#2c3038;--you:#f0a35e;--me:#7db4f0;--run:#7fc79b;--done:#7b828c;--warn:#ff8a7a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Hiragino Sans","Noto Sans JP",sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 60px}h1{font-size:20px;margin:0 0 2px}.sub{color:var(--mute);font-size:13px;margin-bottom:18px}
h2{font-size:15px;margin:26px 0 8px;display:flex;align-items:center;gap:8px}h2 .n{font-weight:400;color:var(--mute);font-size:13px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:8px;padding:10px 12px}
.card .t{font-weight:600}.card .d{color:var(--mute);font-size:13.5px;margin-top:3px;white-space:pre-wrap}
.card .f{font-size:12.5px;color:var(--mute);margin-top:6px;font-family:ui-monospace,Menlo,monospace;word-break:break-all}
.tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:999px;border:1px solid var(--c);color:var(--c);margin-left:6px;white-space:nowrap;font-weight:500}
.live{font-size:13.5px;margin-top:6px}.live b{font-weight:600}.warn{color:var(--warn)}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:14px}
td,th{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{font-size:12.5px;color:var(--mute);font-weight:500}
tr:last-child td{border-bottom:0}details{margin-top:26px}summary{cursor:pointer;font-weight:600;font-size:15px}.donelist{color:var(--mute);font-size:13.5px;margin:8px 0 0 18px;padding:0}
"""
STATUS = {"todo": "to do", "doing": "in progress", "waiting": "waiting for results", "blocked": "on hold", "done": "done"}


def card(t, color):
    e = html.escape
    live = ""
    if t.get("watch"):
        txt, _ = watch(t["watch"])
        live = f'<div class="live">Status: <b>{e(txt)}</b></div>'
    files = f'<div class="f">{e(t["file"])}</div>' if t.get("file") else ""
    return (f'<div class="card" style="--c:var({color})"><div class="t">{(e(t["id"]) + " ") if t.get("id") else ""}{e(t["title"])}<span class="tag">{e(STATUS.get(t.get("status", "todo"), t.get("status", "")))}</span></div>'
            f'<div class="d">{e(t.get("detail", ""))}</div>{live}{files}</div>')


def page():
    e = html.escape
    try:
        T = json.loads(TASKS.read_text())
    except Exception as ex:
        return f"<pre>docs/tasks.json cannot be read: {e(str(ex))}</pre>"
    out = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><meta http-equiv=refresh content=30>"
           f"<title>Helios tasks</title><style>{CSS}</style><main><h1>Helios task board</h1>"
           f"<div class=sub>Shown {time.strftime('%m/%d %H:%M:%S')} (auto-refresh every 30 s) | task list updated {e(T.get('updated', '?'))} | {e(T.get('note', ''))}</div>"]
    for key, title, color in (("you", "Waiting for your decision", "--you"), ("claude", "In progress by Claude", "--me")):
        items = [t for t in T.get(key, []) if t.get("status") != "done"]
        out.append(f'<h2><span class=dot style="background:var({color})"></span>{title}<span class=n>{len(items)} items</span></h2>')
        out.append('<div class=grid>' + "".join(card(t, color) for t in items) + '</div>' if items else '<div class=sub>None right now.</div>')
    out.append('<h2><span class=dot style="background:var(--run)"></span>Running in the background</h2>')
    ds = T.get("designers", [])
    if ds:
        rows = ""
        for d in ds:
            s = designer(d)
            alive = s["alive_ts"] and time.time() - s["alive_ts"] < 1800
            notice = "-" if s["notice"] is None else ("read" if s["notice"] else '<span class=warn>not read</span>')
            rows += (f"<tr><td><b>{e(d['label'])}</b><br><span style='color:var(--mute);font-size:12.5px'>{e(d.get('detail', ''))}</span></td>"
                     f"<td>{'active' if alive else '<span class=warn>no activity for 30 min or more</span>'}<br><span style='color:var(--mute);font-size:12.5px'>transcript updated {ago(s['alive_ts'])}</span></td>"
                     f"<td>{e(s['calls'])}<br><span style='color:var(--mute);font-size:12.5px'>last call {ago(s['ask_ts'])}</span></td><td>{ago(s['score_ts'])}</td>"
                     f"<td>{s['done_lines']} / {d.get('done_needed', '?')}</td><td>{notice}</td></tr>")
        relay = cached("relay", 15, lambda: get_json("http://127.0.0.1:8770/"))
        out.append("<table><tr><th>Designer</th><th>State</th><th>Model calls (used / cap)</th><th>Last score</th><th>Lines of stopping by itself</th><th>Latest notice</th></tr>" + rows + "</table>"
                   f"<div class=sub style='margin-top:6px'>Mapping relay: {relay.get('running', '?')} running, {relay.get('done', '?')} done</div>")
    run = [t for t in T.get("running", []) if t.get("status") != "done"]
    out.append('<div class=grid>' + "".join(card(t, "--run") for t in run) + '</div>')
    done = [t for k in ("you", "claude", "running") for t in T.get(k, []) if t.get("status") == "done"] + T.get("done", [])
    out.append(f"<details><summary>Done today ({len(done)} items)</summary><ul class=donelist>" + "".join(f"<li>{e(t['title'])}{' — ' + e(t['detail']) if t.get('detail') else ''}</li>" for t in done) + "</ul></details>")
    return "".join(out) + "</main></html>"


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        b = page().encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    print(f"task board on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
