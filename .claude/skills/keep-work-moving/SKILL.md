---
name: keep-work-moving
description: How work is kept moving for this user - advance the TODO without being asked, start the next step in the same turn a job finishes, and spread waiting work over every free GPU / host / ABCI / mdx instead of running it one after another. Use when a background job finishes, before waiting more than ~20 minutes on anything, when choosing what to do next, and when the user asks why something is slow.
---

# Keep the work moving

## Advance without being asked

- When a background job finishes, do not only report it: process the result and start the next step in the same turn.
- Chain follow-up stages in scripts (a waiter that launches the next stage) so that nothing waits for a human turn.
- Do not end a turn while unblocked items remain on the TODO. Items that need the user's decision are listed once, not
  asked again.
- Still confirm first for what costs money beyond what was agreed, touches accounts, or is hard to undo.
- The TODO lives in a file and is kept current, so that the answer to "what is next?" is already written.

## Spread waiting work

Before waiting on anything longer than about 20 minutes, check:

1. Is another GPU, host, ABCI, or mdx node free for it?
2. Can the job be split (per-item output files, shards)?
3. Is the thing being waited for really a precondition of the next step?
4. Is a default - a CPU build, a concurrency cap, the queue order - the actual bottleneck?

Say in one line what cannot be run in parallel and why. When asked "why is this slow", give the causes with numbers and
name my own share plainly.

Mistakes of this kind that were made: work queued on one GPU while others were idle; jobs for items already dropped
still in the queue; a step kept waiting for results it did not need; a CPU-only default never questioned.

## The TODO queue (user, 2026-12-02)

- The queue is the `claude` list of `docs/tasks.json`. Each item has a `status` (`todo` / `running` / `blocked` / `done`);
  a blocked one names what it waits for in `blocked_by` (a task, or a decision id of the user).
- When a task finishes or the user answers: record and report the result, update the status, start what is no longer
  blocked, add the follow-ups. A turn does not end with startable items left in `todo`.
- Do not ask for a decision that the next steps do not depend on.

## A started job is checked once, and its failure must be loud (user, 2026-12-02)

- Anything longer than about 20 s runs in the background (`WaitMsBeforeAsync: 500` in Antigravity, `IsDaemon: true` for
  daemons; `run_in_background` in Claude Code). Several steps go through `scripts/dev/bg.sh NAME 'steps'`: a failed step
  stops the chain and the task ends as FAILED with the log's tail.
- For code changes from Antigravity, write a brief and launch Claude Opus via `scripts/dev/agent_bg.sh NAME BRIEF_FILE builder`.
- Look once at the first output, when it should exist; only then report the job as running. This is not polling.
- A waiter ends by itself when nothing moves any more and when its deadline passes. An estimate given to the user is
  checked again once it has passed.
- Report each result when it is ready, marked as partial, instead of waiting for the slowest one.
