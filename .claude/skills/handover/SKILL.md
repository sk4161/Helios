---
name: handover
description: Close a block of work in Helios so that the next session (or the same one after a usage limit or context compaction) can continue - rewrite docs/STATE.md, append the lab notebook, save durable feedback, commit and push. Use at the end of a work block, before a usage limit, when the user asks for the state of things, or when asked to write up what was learned.
---

# Handover (retrospective)

Context compaction and usage limits drop what was only said in conversation; methods that already failed get tried again.

1. `date '+%F %T'` first. Every time written down comes from a clock or a log, never from impression.
2. `docs/STATE.md` - REWRITE (do not append): what runs on its own (PID / job id, log file, the line that marks its end),
   what is owed to the user, the next steps in order, what is uncommitted. Keep it under ~80 lines.
3. `docs/notebook/<date>.md` - APPEND paragraphs (one paragraph = one line of text), each starting with a few words that
   name its subject: results with the command or table file that produced them; what FAILED and why (the most consulted
   kind of entry); decisions with the user's own words and the time; rules fixed before results. Then
   `python3 scripts/dev/notebook_index.py`.
4. A rule or role that changed -> `docs/PLAN.md` (only what the user decided). A hard rule or a pitfall that cost hours ->
   CLAUDE.md, in one or two lines, and a deny rule or hook if it must never happen again.
5. Did the same procedure for the second time -> a skill in `.claude/skills/` or `.agents/skills/` (its pitfalls section
   is the valuable part).
6. Durable preferences of the user: Antigravity (`agy`) has no external memory directory, so carry durable rules directly
   into the tracked documents by steps 4 and 5 (rule or role -> `docs/PLAN.md`; pitfall or working agreement -> `CLAUDE.md`
   / `AGENTS.md`; procedure -> a skill; fact -> notebook). If running in Claude Code with external memory, keep no
   conversation excerpts there and flush it into the tracked documents at handover.
7. `docs/tasks.json`: update what finished, what is running, and what waits for the user (with its decision id).
8. Commit by topic and push (the pre-commit hook checks for private strings; still look). Nothing from `data/`, `logs/`,
   `results/` except the small tables.
