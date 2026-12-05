# Instructions for Antigravity (`agy`, Gemini Neon)

Antigravity (`agy`, Gemini Neon) on the user's local WSL2 machine (`~/Helios`) is the primary orchestrator of this
project. Shared project rules live in `CLAUDE.md`, inlined below via `@[label](path)` (if your client does not expand
includes, read `CLAUDE.md` in full first).

@[Project instructions](CLAUDE.md)

---

## Antigravity (`agy` / Neon) Harness Details

- **Skills**: `.agents/skills.json` loads shared skills from `.claude/skills/` without copying them, except `model-budget`
  and `neon` which use Antigravity counterparts under `.agents/skills/`. Antigravity also loads `.agents/skills/wsl-local-hub`
  and `.agents/skills/mdx-jobs`.
- **Hooks (`.agents/hooks.json`)**:
  - **Safety & path guard (`.agents/hooks/guard_pretool.py`)**: fail-closed `PreToolUse` hook applying
    `.claude/hooks/guard_bash.py` and the `permissions.deny` rules of `.claude/settings.json`.
  - **Clock (`.agents/hooks/clock_adapter.py`)**: injects `[clock]` lines via `PreInvocation` and logs timings to
    `logs/time/agy_turns.jsonl` / `agy_bash.jsonl`. Query past runs with `python3 .agents/hooks/clock_adapter.py past PATTERN`.
- **Permissions**: `.agents/permissions.deny.json` mirrors shell-safety and `frozen/` deny rules in Antigravity CLI syntax.
  Never enable auto-approve modes without the user's explicit choice.
- **Code ownership (user, 2026-12-04)**: Repository code (`tools/`, `helios/`, `scripts/`) is written by Claude Opus
  inside Claude Code (`scripts/dev/agent_bg.sh NAME BRIEF_FILE builder`). Documents, `paper/`, notes, skills, configs,
  and running existing scripts are Antigravity's directly.
- **Subagents (`.agents/agents/`)**: `runner` (`flash`), `reviewer` (`pro`, read-only), `builder` (`pro`, brief-only).
- **Local WSL2 hub & compute domains**: Follow `docs/wsl_local_hub.md` (`wsl-local-hub` skill) and `.agents/skills/mdx-jobs/SKILL.md`.
