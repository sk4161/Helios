#!/usr/bin/env python3
"""Pre-commit check (called by .githooks/pre-commit; enable once per clone with `git config core.hooksPath .githooks`).
Refuses a commit whose staged changes ADD: an e-mail address, a token or private key, an address of the form IP:port,
an ABCI account name, a data / image / weight file outside docs/figures/, or a file above 3 MB. More patterns (one regular
expression per line) can be kept outside the repository in .git/info/private_patterns.
  python3 scripts/dev/privacy_check.py        (exit 1 + the list of places = refused;  git commit --no-verify skips it)"""
import re
import subprocess
import sys
from pathlib import Path


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, errors="replace").stdout


TOP = Path(git("rev-parse", "--show-toplevel").strip())
ALLOW_MAIL = {"noreply@anthropic.com", "git@github.com"}
RULES = [
    ("e-mail address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|jp|edu|io|ai|de|uk|fr|cn|gov|info|co)\b")),
    ("address IP:port", re.compile(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}\b")),
    ("ABCI account name", re.compile(r"\bac[a-z]\d{5}[a-z]{2}\b")),
    ("token or key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}|\bsk-[A-Za-z0-9]{32,}|\bghp_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{30,}|\bAKIA[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]
f = TOP / ".git" / "info" / "private_patterns"
if f.exists():
    RULES += [("private pattern", re.compile(l.strip())) for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]
DATA_EXT = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".npz", ".npy", ".db", ".zip", ".tar", ".gz", ".pth", ".pt", ".ckpt", ".bin", ".pkl", ".ply", ".mp4", ".safetensors"}
bad = []
for name in [n for n in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if n]:
    p = Path(name)
    if p.suffix.lower() in DATA_EXT and not name.startswith("docs/figures/"):
        bad.append(f"{name}: data / image / weight file")
    if (TOP / p).is_file() and (TOP / p).stat().st_size > 3_000_000:
        bad.append(f"{name}: {(TOP / p).stat().st_size / 1e6:.1f} MB")
cur, ln = None, 0
for line in git("diff", "--cached", "-U0", "--no-color").splitlines():
    if line.startswith("+++ "):
        cur = line[6:] if line.startswith("+++ b/") else None
    elif line.startswith("@@"):
        m = re.search(r"\+(\d+)", line); ln = int(m.group(1)) - 1 if m else 0
    elif line.startswith("+") and cur and cur != "scripts/dev/privacy_check.py":
        ln += 1
        for what, rx in RULES:
            for m in rx.finditer(line[1:]):
                if what == "e-mail address" and m.group(0) in ALLOW_MAIL:
                    continue
                bad.append(f"{cur}:{ln}: {what} ({m.group(0)[:6]}...)")
if bad:
    print("privacy check: commit refused\n  " + "\n  ".join(bad[:40]), file=sys.stderr)
    sys.exit(1)
