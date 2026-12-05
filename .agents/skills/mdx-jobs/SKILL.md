---
name: mdx-jobs
description: Submit, monitor, and collect Slurm GPU batch jobs on the llm-jp mdx cluster (19 nodes x 8 NVIDIA A100 40GB) from the local WSL2 hub for Helios. Use whenever running or scheduling work on mdx / llm-jp, writing sbatch scripts, checking Slurm queues or /home quota, or syncing code, checkpoints, and results with mdx.
---

# mdx (llm-jp) Slurm Jobs

The `llm-jp` mdx cluster is **Compute Domain D**: an independent Slurm GPU cluster accessed passwordlessly via `ssh mdx` (alias for `llm-jp`, login node `llm-jp-noble-login`). Unlike ABCI, mdx does **not** enforce a 2-minute SSH gate, but it has strict Slurm, naming, and storage rules.

## Non-Negotiable Rules

1. **Eligibility & etiquette**: Use only for eligible project work under the cluster's research rules; follow the cluster's experiment-management guidelines and never touch another user's jobs. Never send confidential office data to mdx.
2. **Always use Slurm (`sbatch`) for compute**: Never run GPU/heavy CPU compute by direct SSH to compute nodes or on the login node.
3. **Valid job names**: Slurm enforces the experiment-management job-name format (`NNNN_<name>`, e.g., `0173_helios-smoke`, `0173_helios-eval`). Invalid names are rejected at `sbatch` or subject to termination.
4. **Per-GPU CPU and memory caps**: Request at most **16 CPUs** and **48 GiB RAM per GPU** (e.g., for 4 GPUs: `--cpus-per-task=64 --mem=192G`).
5. **Protect `/home` quota (100 GiB soft / 150 GiB hard)**: Check with `quota -s`. Put environments, synced code snapshots, checkpoints (`BestWishYsh/`), outputs, and caches (`UV_CACHE_DIR`, `HF_HOME`) on Lustre under `/model/$USER/Helios/` (never `/home`).
6. **Privacy**: Never write account names, internal IPs, or e-mail addresses into tracked files; always use `$USER` / `~`.

## Cluster Specs & QoS

- **Partition**: `gpu` (default) — 19 nodes (`llm-jp-noble-gpu[00-18]`), each `8 x NVIDIA A100 40GB`, `144 CPUs`, `420 GB RAM`.
- **QoS `gpu` (default)**: Max **32 GPUs / 4 nodes** concurrently per user across all running jobs.
- **QoS `gpu-burst` (`--qos=gpu-burst`)**: Can exceed the 32 GPU / 4 node cap using idle GPUs, **but is preemptible**. Use only for short or checkpointed jobs.
- **Storage**: `/home` NFS (100 GiB soft / 150 GiB hard); `/model` Lustre HDD (`1777`, use `/model/$USER/Helios/`).

## Environment & Lmod Modules

- CUDA: `module load cuda/12.8/12.8.2` or `module load cuda/13.0/13.0.3`
- Python: `module load python/3.12/3.12.13`
- Note: Check VRAM fit before scheduling Helios 14B on A100 40GB (offloading or H100/H200 on Domain A / ABCI may be required for full-model generation without CPU offload).

## Sync & Submit Workflow (from WSL2)

```bash
ssh -o BatchMode=yes mdx 'mkdir -p /model/$USER/Helios/repo /model/$USER/Helios/runs'
MDX_ROOT=$(ssh -o BatchMode=yes mdx 'echo /model/$USER/Helios')
rsync -az --exclude .venv --exclude BestWishYsh --exclude output_helios --exclude logs --exclude .git \
  ~/Helios/ "mdx:${MDX_ROOT}/repo/"
```

Transfer large checkpoints directly from Domain A (`kashiwa100:~/Helios_abci/BestWishYsh`) to `mdx:${MDX_ROOT}/`, never via the local PC.
