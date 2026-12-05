---
name: neon
description: Ask Google's Gemini 4 Neon from Claude Code through the Antigravity CLI (agy) - a question, or a review of code, a method, a result or pictures. Use when the user types /neon, or asks for a review, an answer or a second opinion from Neon, Gemini or Antigravity.
---

# Ask Gemini 4 Neon

`scripts/dev/neon.sh "PROMPT" [FILE|DIR ...]` prints the answer (`EFFORT=low|medium|high|xhigh`, default high).

- Neon sees nothing of this conversation and only the files named (of a directory: its git-tracked files). Call it
  through the script, never `agy` directly: `agy` reads and writes anywhere in the home directory without asking.
- Everything passed goes to Google: no e-mail addresses, tokens, internal addresses, account names or dataset contents.
- Run it in the background: a short question takes 10-30 s, a review minutes (`NEON_TIMEOUT`, default 540 s).
- Quota: `agy usage` (a five-hour and a weekly limit).
- The login renews itself. Signing in is never listed as a task or an open point for the user; it is mentioned only when
  a call has actually failed because of the login.

## Reviews

- Pass the code under review AND what it imports, plus the document that says what it should do.
- Say what to look for and the form of the answer (at most N findings, each with file, line and a failing case). Do not
  give our conclusion or a premise of ours; ask what the thing can and cannot do.
- Check each finding in the code before reporting it: say which are confirmed, which are wrong, which are unchecked.
- A review worth keeping goes to `docs/reviews/DATE_neon_TOPIC.md`, with the prompt and the effort.
