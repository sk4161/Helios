# Helios — Progressive Group Selection for Distilled Video Diffusion

Fork of `PKU-YuanGroup/Helios` (`sk4161/Helios`, active branch `feat/progressive-pruning`) studying progressive group
selection and pruning for choosing diverse subject motions from distilled video diffusion models at near-zero overhead.

This file holds only what every session must know; the rest is looked up:

- `docs/STATE.md` — what is running, where files live across machines, and what comes next. Read it first.
- `docs/PLAN.md` — research question, working claims, evaluation protocol, open user decisions.
- `docs/wsl_local_hub.md` — local WSL2 control-plane hub architecture and remote compute domains.
- `docs/notebook/` — lab notebook, one file per day, `INDEX.md` = one line per paragraph.
- `paper/` — manuscript drafts (`paper/draft_intro_related.md`) and writing assets.
- `results_summary/` — compact JSON/PNG result summaries synced from `output_helios/` on compute workers.
- `.claude/skills/` and `.agents/skills/` — procedures and pitfalls (WSL2 hub, lab GPUs, ABCI, mdx, handover, model budget, reviews).

## Code & pipeline map

- Control plane runs locally in WSL2 (`~/Helios`, git source of truth, no checkpoints or `.venv`).
- Active compute worker copy on Domain A: `kashiwa100:~/Helios_abci` (shared lab `/home`, holds `BestWishYsh/` 129 GB,
  `cache_flow_fish_i2v/` 12 GB, `.venv/`, `output_helios/`).
- Core modified pipeline: `helios/diffusers_version/pipeline_helios_diffusers.py` (chunk-wise / stage pause & resume,
  preview capture, denoise timers).
- Selection & evaluation scripts under `tools/`:
  - Generation & progressive pruning: `gen_n_videos.py`, `progressive_pruning.py`, `progressive_x0.py`,
    `select_diverse_videos.py`, `select_mm_exact.py`, `select_qip_progressive.py`, `scaling_select.py`,
    `ablate_select.py`, `qip_solver.py`.
  - Motion & subject descriptors: `motion_terms.py`, `axes_descriptors.py`, `axes_analysis.py`,
    `dump_mm_descriptors.py`, `sam2_common.py`, `mask_with_sam2.py`.
  - Diversity & estimator-independent eval: `eval_diversity.py`, `eval_diversity_perceptual.py`,
    `eval_motion_diversity.py`, `eval_subject_perceptual.py`, `eval_vjepa_diversity.py`, `eval_motion_alt.py`.
- Prompts: `prompts_mgb/` (8 scenes), `prompts_mgb50/` (50 scenes).
- Pre-commit hook: `git config core.hooksPath .githooks` once per clone (`scripts/dev/privacy_check.py`).

## Hard rules: evaluation & reporting

- Every number cited in `paper/` or a report must trace to a file under `results_summary/` (or `output_helios/`) and the
  command that produced it.
- Keep comparisons like-for-like (same prompt set, same pool size, same backbone/step budget, same evaluator).
- A new metric or descriptor is checked on an obvious success and an obvious failure before being trusted.
- Report estimator-independent checks (e.g. `eval_motion_alt.py` with MEMFOF & CoTracker, V-JEPA, subject perceptual)
  alongside in-loop metrics so selection does not merely overfit the scoring proxy.
- Never lower the target venue on the user's behalf; do a web search before answering questions about related work or the
  state of the field (`research-conduct` skill).

## Hard rules: privacy, shared machines, money

- Never commit, and never send to an outside service: e-mail addresses, tokens, internal monitor URLs, ABCI/mdx/lab
  account names, raw datasets, or confidential office data. Check `scripts/dev/privacy_check.py` before pushing.
- Before deleting or overwriting any directory or large output, inspect the target and confirm when destructive.
- Lab GPUs: check GPU occupancy (`nvidia-smi` or the lab monitor) first; never disturb another user's job.
  `kashiwa200` GPU 7 is broken; `kashiwa200` has 32 cores for 8 GPUs (no CPU-heavy batches).
- ABCI: job names start with `0173_` (e.g. `0173_helios_*`), `-P gcg51557`, data under ABCI `$HOME/Helios`, at most one
  SSH command every 2 minutes (`scripts/dev/abci_gate.sh`, one caller across WSL2 and lab hosts), never touch another
  user's job, never run `du -sh` inside `abci_gate.sh`.
- mdx (`llm-jp`, `mdx-jobs` skill): Slurm `sbatch` only, valid job names (`0173_helios-*`), max 16 CPUs and 48 GiB RAM
  per GPU, store envs/code/checkpoints/outputs on Lustre `/model/$USER/Helios/` (protect 100/150 GiB `/home` quota).
- Downloaded code/checkpoints: own directory outside git, `python -I`, never plain unpickle (`allow_pickle=True` forbidden).

## Models, effort, and code ownership

- Start a new session per work block (`docs/STATE.md` and `docs/notebook/` carry state). Never poll in a loop.
- **Orchestrator**: Antigravity (`agy`, Gemini Neon) in WSL2 (`~/Helios`). Writes documents, `paper/`, notes, skills,
  configs, task board, and runs/monitors existing scripts.
- **Repository code**: Python code (`tools/`, `helios/`, `scripts/`) is written by Claude Opus inside Claude Code
  (`scripts/dev/agent_bg.sh NAME BRIEF_FILE builder`, using `DLD_AGENT_LOGIN="$HOME/.claude"` if `~/.claude-nii` is
  expired; user rule, 2026-12-04). Antigravity `builder` prepares executable briefs only.
- **Subagents**: in Antigravity (`.agents/agents/`), `runner` (`flash`), `reviewer` (`pro`, read-only), `builder`
  (`pro`, brief-only). No Fable inside experiments unless asked. Report Astra (Codex) call and token counts.

## Gotchas

- Never `pkill -f X` or `kill $(pgrep -f X)` (blocked by hook): read PID in one command, kill in the next.
- Never run `git pull` on `kashiwa100:~/Helios_abci` while an experiment runs from that tree.
- Remote work runs detached (`( nohup setsid CMD > logs/NAME.log 2>&1 < /dev/null & )`, PBS `qsub`, or Slurm `sbatch`).
- After starting any job, check its first log lines and inspect again after its first real step before reporting it runs.
- Keep `AGENTS.md` + `CLAUDE.md` below 19,000 bytes (Antigravity truncates rule files over 24,000 bytes).

## Working agreements with the user

- Reply in Japanese, conclusion first, in plain words; clickable `file://` markdown links; pictures as links with a
  one-sentence description. Everything INSIDE the repository is written in English (except existing Japanese notes in
  `paper/draft_intro_related.md` until translated for submission).
- Explain any internal jargon on first use; one idea per sentence; state achievements against baselines before gaps.
- Durations come from timestamps (`date`, log lines); estimates separate own work (`[clock]` measured speed) from
  compute (`python3 .agents/hooks/clock_adapter.py past PATTERN`) — never human time.
- Commit and push at natural break points without asking, split by topic (autonomous git flow confirmed 2026-12-04/05).
  Force pushes and history rewrites need the user's word.
- Run the `handover` routine (`docs/STATE.md`, `docs/notebook/<date>.md`, `python3 scripts/dev/notebook_index.py`,
  `docs/tasks.json`, commit & push) at the end of every work block or finished experiment.
