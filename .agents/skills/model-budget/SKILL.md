---
name: model-budget
description: Spend as little model usage as the task allows in Antigravity - new session per work block, never poll, check quota with agy usage, use subagent tiers (runner=flash, reviewer=pro, builder=pro brief-only; repository code is always written in Claude Code with Opus), and follow the shared experiment-call rules (no Fable inside experiments unless asked, Astra token reporting). Use before starting a subagent, choosing a model or effort, launching model calls inside an experiment, or planning a large batch of calls.
---

# Models, effort and quota (Antigravity counterpart)

Shared experiment-call rules (Fable, Astra / Codex) are defined in `.claude/skills/model-budget/SKILL.md` (single source of truth) and apply identically here. Only what differs inside Antigravity (`agy`) is listed below.

## Antigravity sessions and quota

- Start a new session per work block (`/new` or fresh `agy`) instead of carrying a huge context. Never poll; rely on background task / subagent notifications. Keep tool output short.
- Check remaining Antigravity quota with `agy usage` (five-hour and weekly limits).
- Inspect available models with `agy models`; set session model/effort with `--model` / `--effort` (or `/model` / `/effort` in the TUI). Give one sentence of reason before raising to a heavier model or higher effort.
- Antigravity's Google login renews automatically and is separate from Claude Code logins (`.claude/skills/claude-logins/SKILL.md` applies only when launching Claude Code subprocesses such as `scripts/dev/agent_bg.sh`).

## Subagents in Antigravity (`.agents/agents/`)

- Antigravity custom subagent frontmatter accepts only model tiers (`inherit`, `flash`, `pro`), not explicit model IDs (`claude-opus-5-5-medium` is silently ignored by `agy`).
- `runner` (`model: flash`): mechanical execution (copying, launching, collecting) only.
- `reviewer` (`model: pro`, read-only): independent correctness checks; Neon is approved by the user as a reviewer (`CLAUDE.md`).
- `builder` (`model: pro`): by user decision (2026-12-04), repository code is always written by Claude Opus inside Claude Code (never from Antigravity, even if `agy` is started with Opus). `builder` always prepares an executable brief for a Claude Code `builder` (`scripts/dev/agent_bg.sh NAME BRIEF_FILE builder` or an interactive Claude Code session) instead of editing repository code directly.
- Antigravity subagent frontmatter has no `maxTurns` field; bound subagent scope in the prompt and report what each subagent spent.
