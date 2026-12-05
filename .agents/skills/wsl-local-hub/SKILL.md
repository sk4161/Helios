---
name: wsl-local-hub
description: Operate from the local WSL2 workstation as the centralized control plane (Neon / agy hub) for Helios while treating kashiwa100/200, liat*, ABCI, and mdx (llm-jp) as remote compute workers over SSH/rsync. Use whenever running inside WSL2, before starting an experiment from there, when failing over from kashiwa100, or when dispatching remote jobs.
---

# Working from WSL2 (Control-Plane Hub)

Read `docs/wsl_local_hub.md` (single source of truth) before the first remote command of a session.

1. **Detect where you are running first**: check `hostname`. On WSL2 (`~/Helios`) there are no checkpoints (`BestWishYsh/`), no `.venv`, and no bulk video outputs (`output_helios/`); GPU generation and evaluation run over SSH on compute domains.
2. **Gateway failover for Domain A**: probe `kashiwa100`, `liat300`, `liat302`, `liat301` in order (`ssh -o BatchMode=yes -o ConnectTimeout=5 "$h" true`) — they share one `/home`, where the active worker copy with checkpoints/outputs is `~/Helios_abci`.
3. **Sync cleanly**: commit and push from WSL2 (`~/Helios`), then `ssh $GW 'cd ~/Helios_abci && git pull --ff-only'` — never `git pull` on Domain A while an experiment runs from that tree.
4. **Run remote compute detached**: `( nohup setsid CMD > logs/NAME.log 2>&1 < /dev/null & )` on lab hosts, PBS `qsub` on ABCI (`abci-jobs` skill), or Slurm `sbatch` on `mdx` (`mdx-jobs` skill). Look once at the first log lines and once after the first real step.
5. **Check occupancy before launching**:
   - Lab GPUs: `ssh $GW 'nvidia-smi'` or the lab GPU monitor script (never disturb another user's job).
   - mdx Slurm: `ssh -o BatchMode=yes mdx 'sinfo -s; squeue -u $USER'`
   - ABCI: one gate caller at a time, at most once every 2 minutes (`scripts/dev/abci_gate.sh`).
6. **Privacy & code ownership**: keep large videos/checkpoints off WSL2 and out of git; repository code is written by Claude Opus in Claude Code (`scripts/dev/agent_bg.sh NAME BRIEF_FILE builder`).
