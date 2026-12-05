---
name: model-budget
description: Spend as little model usage as the task allows - new session per work block, never poll, effort medium, subagents runner (Sonnet, low) / builder (Opus, medium) / reviewer (Opus, high), no Fable inside experiments unless the user asks, Astra (Codex) runs on the ChatGPT-plan quota and its call and token counts are reported. Use before starting a subagent, choosing a model or effort, launching model calls inside an experiment, or planning a large batch of calls.
---

# Models, effort and quota

Cost is context size x number of requests; effort acts on output tokens only.

## Sessions and subagents

- A new work block starts in a new session instead of carrying a large context. Never poll. Keep tool output short.
- Session effort medium; `ultrathink` in a prompt for one hard turn.
- Subagents (`.claude/agents/`): `runner` (Sonnet, low) for mechanical batch work, `builder` (Opus, medium) for one
  specified tool with its proof, `reviewer` (Opus, high) for an independent check. An unnamed subagent runs on Opus.
  A stronger model or a higher effort needs one sentence of reason.

## Fable

- Model calls inside experiments do not use Fable unless the user explicitly asks for it.
- When listing options, show Fable as an optional one, with its cost.

## Astra (Codex CLI)

- It runs under the user's ChatGPT plan; the CLI reports token usage but not the remaining limit. Report the number of
  calls and tokens with every result.
- Before a large sweep, ask the user to check the remaining plan usage.
- Its reasoning effort comes from `~/.codex/config.toml` unless a call sets it (`-c model_reasoning_effort='"medium"'`):
  set it per call and write it down with the result.
- When Astra's queue is what holds the work up, ask early for a higher concurrency instead of waiting.

## In this project

- Model calls inside experiments do not use Fable unless the user explicitly asks for it.
- Repository code is written by Claude Opus inside Claude Code (`scripts/dev/agent_bg.sh NAME BRIEF_FILE builder`, using `DLD_AGENT_LOGIN="$HOME/.claude"` if `~/.claude-nii` is expired).
