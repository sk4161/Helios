---
name: time-reporting
description: Rule for every duration and every estimate given to the user - a reported duration is computed from timestamps (never from impression), an estimate separates my own work (minutes) from compute and waiting (a measured rate and the arithmetic). Use whenever saying how long something took or will take.
---

# Durations and estimates

- A reported duration is computed from timestamps: `date`, log lines, file times, `ps -o lstart`, the time stamps of the
  session record. If it was not checked, say "not measured".
- An estimate has two parts. (1) My own work: its size (files, tool calls), converted
  with the measured speed in the `[clock]` line that a hook adds - never by how long a person would take.
  (2) Compute and waiting - give the measured rate behind it (items per second, minutes per run, queue length) and the
  arithmetic. Earlier runs: `python3 .agents/hooks/clock_adapter.py past PATTERN` (searches both Antigravity and Claude
  Code logs; in Claude Code `python3 .claude/hooks/clock.py past PATTERN` also works).
- Bound runaway work by explicit scope / turns rather than an arbitrary wall clock: stopping a multi-file change halfway
  costs more than it saves.
- State causes separately from coincidences: do not credit a change with an effect before anything has used the change.
