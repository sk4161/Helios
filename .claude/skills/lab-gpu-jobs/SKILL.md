---
name: lab-gpu-jobs
description: Run GPU or CPU batch work on the lab machines (kashiwa100/200, liat hosts) for Helios - picking free GPUs, lock-directory workers, waiting without polling. Use before launching anything on a lab GPU, when something is slow and could be spread out, or when a background job must be watched or stopped.
---

# Lab machines

1. Look first: check GPU availability (`nvidia-smi` or the lab monitor script on Domain A); never disturb another user's job.
2. Spread waiting work across free lab GPUs, ABCI (`abci-jobs` skill), and mdx (`mdx-jobs` skill) by default. Estimate total runtime from a measured rate before launching.

## Hosts

- **Domain A (shared `/home`, worker copy at `~/Helios_abci` with `BestWishYsh/` 129 GB and `.venv`)**:
  - `kashiwa100`: 4x H100 96 GB, 128 cores.
  - `kashiwa200`: 8x H200 144 GB, 32 cores (GPU 7 is broken: never use GPU 7; pin CPU threads; ask the user before long runs).
  - `liat100`: 4x TITAN RTX 24 GB.
  - `liat300`: 8x A100 40 GB, 64 cores. `liat301`: 2x A100 40 GB. `liat302`: 4x A100 80 GB, 64 cores.
- **Domain B (independent `/home`, requires rsync)**: `liat200`/`201` (V100), `liat400`, `liat401`, `liat402`/`403` (RTX 5090).

## Operational rules

- Run remote jobs detached: `( nohup setsid CMD > logs/NAME.log 2>&1 < /dev/null & )`. Read the first lines and inspect after the first real step before reporting it as running.
- Never `pkill -f X` or `kill $(pgrep -f X)` (blocked by hook): read the PID in one command, kill in the next.
- Never `git pull` on `kashiwa100:~/Helios_abci` while an experiment is running from that tree.
- CPU work on shared hosts: one thread per process; max parallel processes = measured idle cores (`vmstat 2 3`, idle % x cores) minus 10.
