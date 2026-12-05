"""Rebuild docs/notebook/INDEX.md: one line per paragraph of the lab notebook (file, first words), so that a topic can be
found with one grep before anything is re-derived.   .venv/bin/python scripts/dev/notebook_index.py
The notebook is one file per day (docs/notebook/YYYY-MM-DD.md) plus pipeline.md; a paragraph is one line of text.
Add new paragraphs at the END of the day's file, starting with a few words that say what the paragraph is about."""
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "docs" / "notebook"
out = ["# Lab notebook: index", "",
       "One line per paragraph (file: first words). Search here or `grep -n KEYWORD docs/notebook/*.md`; read the paragraph itself, not this line.", ""]
for f in sorted(p for p in D.glob("*.md") if p.name != "INDEX.md"):
    paras = [l for l in f.read_text().split("\n") if l.strip() and not l.startswith("# ")]
    out += [f"## {f.name} ({len(paras)} paragraphs, {sum(map(len, paras)) // 1000}k characters)", ""]
    out += [f"- {l[:170].rstrip()}{' ...' if len(l) > 170 else ''}" for l in paras] + [""]
(D / "INDEX.md").write_text("\n".join(out)); print("index:", sum(1 for l in out if l.startswith("- ")), "paragraphs")
