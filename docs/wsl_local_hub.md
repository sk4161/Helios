# Working from the Local WSL2 Machine (Control-Plane Hub)

Antigravity (`agy`, Gemini Neon) orchestrates the project and writing locally in **WSL2 (`~/Helios`)**, while Claude
Code (`claude`, Opus) writes repository code. Lab machines, ABCI, and mdx act purely as remote compute workers reached
over SSH and `rsync`.

> **Why WSL2 instead of native Windows?**
> ABCI requires OpenSSH `ControlMaster` connection multiplexing (`scripts/dev/abci_gate.sh`), which native Windows
> OpenSSH does not support. `rsync`, `bash`, `fcntl` locking (`.agents/hooks/clock_adapter.py`), and
> `.githooks/pre-commit` work natively in WSL2.

## 1. Architecture: One Control Plane, Four Compute Domains

| Role | Host(s) | Storage | Notes |
|---|---|---|---|
| **Control plane (hub)** | Local PC (WSL2 Linux FS `~/Helios`) | Local SSD (git source of truth, `paper/`, `docs/`, `AGENTS.md`, `CLAUDE.md`, `prompts_mgb*`, compact `results_summary/`) | No `BestWishYsh/`, no `.venv`, no bulk `output_helios/` videos. |
| **Compute Domain A** | `kashiwa100`, `kashiwa200`, `liat100`, `liat300`, `liat301`, `liat302` | Shared lab `/home` (`~/Helios_abci`: 149 GB total incl. `BestWishYsh/` 129 GB, `cache_flow_fish_i2v/` 12 GB, `.venv/` 5.8 GB, `output_helios/` 1.8 GB) | Gateway failover: probe `kashiwa100`, `liat300`, `liat302`, `liat301` in order. Legacy `~/Helios` (363 MB, 246 deleted tracked files) is obsolete. |
| **Compute Domain B** | `liat200`, `liat201`, `liat400`, `liat401`, `liat402`, `liat403` | Independent second `/home` | Requires rsyncing code + checkpoints if used. |
| **Compute Domain C** | `abci` (PBS: `rt_HF` 8xH200, `rt_HG`, `rt_HC`, `R9920261000`) | ABCI `$HOME/Helios` (currently empty; old `/groups/gcg51557/experiments/0173/egovision/Helios` was migrated to `kashiwa100:~/Helios_abci` on 2026-10-22) | Job names `0173_helios_*`, `-P gcg51557`, 2-minute SSH gate (`scripts/dev/abci_gate.sh`). |
| **Compute Domain D** | `mdx` / `llm-jp` (Slurm: `gpu` / `gpu-burst`, 19 x 8xA100 40GB) | Lustre `/model/$USER/Helios/` (protect NFS `/home` 100/150 GiB quota) | Follow `.agents/skills/mdx-jobs/SKILL.md`. Verify VRAM fit for 14B models on A100 40GB. |

In WSL2, only lightweight helpers run locally with `python3`: `scripts/dev/notebook_index.py`, `board_server.py`,
`privacy_check.py`, `.agents/hooks/clock_adapter.py`, `.agents/hooks/guard_pretool.py`. All GPU generation, SAM2/RAFT/
MEMFOF/CoTracker/V-JEPA evaluation, and `.venv/bin/python tools/...` run on a compute domain over SSH.

## 2. Core Rules

1. **One place edits.** Edit code/paper/docs from WSL2 (`~/Helios`), commit and push to `origin/feat/progressive-pruning`,
   then update Domain A before running anything there:
   `ssh $GW 'cd ~/Helios_abci && git pull --ff-only'`
   (Never `git pull` on Domain A while an experiment runs from that working tree.)
2. **Pull only lightweight summaries back to WSL2**:
   ```bash
   rsync -az --include='*.json' --include='*.png' --include='*.md' --include='*.csv' --exclude='*' \
     kashiwa100:~/Helios_abci/output_helios/ ~/Helios/results_summary/
   ```
3. **Run remote compute detached**:
   - Lab hosts: `ssh $GW 'cd ~/Helios_abci && ( nohup setsid CMD > logs/NAME.log 2>&1 < /dev/null & )'`
   - ABCI: PBS `qsub` (`abci-jobs` skill)
   - mdx: Slurm `sbatch` (`mdx-jobs` skill)
4. **One ABCI SSH gate caller at a time.** Never poll ABCI concurrently from WSL2 and a lab host; avoid `du -sh` inside
   `abci_gate.sh`.
5. **Keep the repo inside WSL2 Linux FS (`~/Helios`)**, never under `/mnt/c/...`.

## 3. One-Time Verification

Run `cd ~/Helios && bash scripts/dev/wsl_setup.sh` and fix anything marked `MISSING`.

## 4. Web Pages

- Task board (local in WSL2): `python3 scripts/dev/board_server.py`, then `http://localhost:8780`
