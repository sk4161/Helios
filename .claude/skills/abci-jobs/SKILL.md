---
name: abci-jobs
description: Submit, watch and collect batch jobs on ABCI (PBS, 8-GPU H200 nodes, reservation queue and rt_HF) for Helios. Use when work should go to ABCI, when a qsub / qstat / job script is needed, or when results must be copied back from ABCI.
---

# ABCI jobs

The user wants ABCI used actively, reserved nodes included. Their rules are not negotiable:

- Job names MUST start with `0173_` (a job without the prefix was killed 8 s after its start, exit status 271).
- Charge `-P gcg51557`. Keep project data under ABCI `$HOME/Helios` unless the user specifies a group path.
- Never touch a job we did not submit. Never write the ABCI account name into a tracked file: use `$HOME` / `~`.
- Keep ssh sparse: one connection, at most one command every 2 minutes. Every status / submit command goes through `scripts/dev/abci_gate.sh "cmd"` (one caller at a time across WSL2 and lab hosts).
- Jobs spend the user's ABCI points: before a large submission report the node type and the hours.

## Queues

- General: `rt_HF` (full node, 8x H200), `rt_HG` (1 GPU, 16 cores), `rt_HC` (CPU).
- Reservation queue: `R9920261000` (shared with another group; ask the user if a submit is refused).
- Job output lands in `-o`, as `<jobid>.OU`.

## Submit to both queues, keep whichever starts

```bash
qsub -P gcg51557 -q R9920261000 -v RTYPE=rt_HF -l select=1:ngpus=8 -l walltime=02:00:00 -N 0173_helios_<what>_R -j oe -o logs/ job.sh
qsub -P gcg51557 -q rt_HF                      -l select=1:ngpus=8 -l walltime=02:00:00 -N 0173_helios_<what>_F -j oe -o logs/ job.sh
```

The job script starts with `mkdir <dir>/started_<TAG> || exit 0` (use a fresh tag per submission), so the second copy exits immediately.

## Pitfalls

- `qstat` truncates job names: watch by job ID, never by name.
- Avoid `du -sh` on large ABCI Lustre directories inside `abci_gate.sh` (it stalls the shared lock for minutes).
- Run a 1-prompt smoke test on the target node type before a large batch, and size walltime from measured per-scene rate + 50% margin.
- Note (2026-12-05): Previous ABCI Helios files (`/groups/gcg51557/experiments/0173/egovision/Helios`) were already migrated to `kashiwa100:~/Helios_abci` on 2026-10-22; re-stage `BestWishYsh/` directly from `kashiwa100` to ABCI `$HOME/Helios` when launching new ABCI runs.
