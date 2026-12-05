---
name: neon
description: Request an independent review or second opinion when working inside Antigravity - either a clean-context Neon review through scripts/dev/neon.sh on masked files, or a cross-model review from Claude Opus or Astra (Codex). Use when the user types /neon, or asks for an independent Neon review or second opinion on code, a method, a result, or figures.
---

# Independent reviews from inside Antigravity (counterpart to `.claude/skills/neon/SKILL.md`)

In Claude Code, `.claude/skills/neon/SKILL.md` invokes Gemini 4 Neon from outside via `scripts/dev/neon.sh`. Inside Antigravity you may already be running Gemini 4 Neon, so choose the right review path:

- **Fresh, context-isolated Neon review** (no conversation history, only explicitly listed files inside `bwrap`): `scripts/dev/neon.sh "PROMPT" [FILE|DIR ...]` (`EFFORT=low|medium|high|xhigh`, default `high`) still works from Antigravity. Use it when you want a bias-free review on masked copies without your current conversation context. Run it in the background (`NEON_TIMEOUT`, default 540 s).
- **Cross-model review** (when you are already running Neon and want an independent model):
  - Claude Opus read-only reviewer: prepare a brief and run via Claude Code (`scripts/dev/agent_bg.sh NAME BRIEF_FILE reviewer`, see `claude-logins` skill) or ask the user to run it in Claude Code.
  - Astra (Codex CLI): follow the read-only `codex exec` invocation in `CLAUDE.md` and report calls and tokens.
- **Same-session Antigravity reviewer**: invoke the read-only `.agents/agents/reviewer.md` subagent (`invoke_subagent` with `TypeName: "reviewer"`) for an isolated context without conversation history.

## Privacy and review rules (shared with `.claude/skills/neon/SKILL.md`)

- Anything passed to `scripts/dev/neon.sh` or Codex goes to an outside service: pass masked copies only, checked by a search; never send e-mail addresses, tokens, internal addresses, account names, or dataset contents.
- Follow the review structure in `.claude/skills/neon/SKILL.md`: pass the code under review plus imports and spec, state no premise or conclusion of ours, verify each finding in the code before reporting it, and save durable reviews to `docs/reviews/DATE_neon_TOPIC.md` with the prompt and effort.
- Check Antigravity quota with `agy usage`. Do not list login renewal as a user task unless an actual call failed due to authentication.
