---
name: claude-logins
description: Which Claude Code logins exist on the lab workstation and how to route calls to the second one. Use when model calls risk the usage limit of the main login, or when a script needs to choose an account.
---

# Claude logins on this machine

- Default login: `~/.claude`. A second configuration of the same organisation account: `~/.claude-nii`.
- The user's personal account is logged in as `~/.claude-gmail`. Route a call to it with
  `CLAUDE_CONFIG_DIR=~/.claude-gmail claude ...`.
- Use the second login when calls would exhaust the limit of the main one; keep reporting what was spent.
- Never put an account's e-mail address into requests, logs or tracked files.

In this project: `--agent opus_gmail` routes agent calls to the personal login (`MODEL_MAP` in `scripts/common.py`;
`agent_call.claude_account` sets `CLAUDE_CONFIG_DIR`).
