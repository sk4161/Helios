# State (rewritten 2026-12-05 16:12)

Read `CLAUDE.md` first, then this file. Hub architecture: `docs/wsl_local_hub.md`. Lab notebook:
`docs/notebook/2026-12-05.md` (`docs/notebook/INDEX.md`). Plan & open decisions: `docs/PLAN.md`. Task board:
`docs/tasks.json`.

## Where the project stands

- **Consolidated into local WSL2 control-plane hub (`~/Helios`, branch `feat/progressive-pruning`)** on 2026-12-05,
  matching the `agentic-sfm` / `visllm` workflow.
- **Git & code state**:
  - Pulled all 6 previously unpushed commits (`5f9afda..df0e248`, 2026-07-08 to 2026-07-22) from
    `kashiwa100:~/Helios_abci` into `~/Helios` on `feat/progressive-pruning`, plus the uncommitted 6-line RAFT
    low-resolution upsampling fix in `tools/axes_descriptors.py`, `paper/draft_intro_related.md`, `prompts_mgb/`,
    `prompts_mgb50/`, and 30 lightweight JSON/PNG summaries into `results_summary/`.
  - Pushed to `origin/feat/progressive-pruning` so GitHub, WSL2 (`~/Helios`), and Domain A (`kashiwa100:~/Helios_abci`)
    share one single source of truth.
- **ABCI state (verified 2026-12-05 16:07 via `abci_gate.sh`)**:
  - **No Helios directory remains on ABCI** (neither in ABCI `$HOME` nor in `/groups/gcg51557/experiments/0173/egovision/Helios`).
    All ABCI Helios files and checkpoints were migrated to `kashiwa100:~/Helios_abci` (149 GB) on 2026-10-22.
  - 0 active PBS jobs for Helios.
- **Domain A (`kashiwa100`) state**:
  - `kashiwa100:~/Helios_abci` (149 GB): active compute worker holding `BestWishYsh/` (129 GB), `cache_flow_fish_i2v/`
    (12 GB), `.venv/` (5.8 GB), `output_helios/` (1.8 GB), `sam2/`, `MotionModes/`.
  - `kashiwa100:~/Helios` (363 MB): obsolete working copy with 246 deleted tracked files (awaiting user decision **D1**
    before removal).
- **Writing state**:
  - `paper/draft_intro_related.md` (178 lines, 1,645 words, dated 2026-07-08): working title *Progressive Group Selection
    for Distilled Video Diffusion: Choosing Diverse Subject Motions at Near-Zero Overhead*. Contains Intro + Related
    Work draft in Markdown with `\cite{...}` and `[TODO]` placeholders; no LaTeX project or Method/Experiments sections
    written yet.
- **Latest measured numbers (`results_summary/`)**:
  - **50-scene benchmark (`mgb50_summary.json`, n=50)**: V-JEPA random `2.330` vs naive `3.107` (50/50 wins) vs
    progressive `3.066` (44/50 wins); DS random `2.427` vs naive `2.992` (46/50) vs prog `2.831` (40/50); LP random
    `2.469` vs naive `2.909` (50/50) vs prog `2.822` (48/50).
  - **Estimator-independent motion check (`motion_alt_summary.json`, 2026-07-22)**: MEMFOF random `2.409` vs naive
    `3.212` vs `prog` `3.106` vs `gi4` `3.183` vs `progx0` `3.224` vs **`proggen` `3.342`**; CoTracker random `2.392`
    vs naive `3.277` vs `prog` `3.091` vs `gi4` `3.316` vs `progx0` `3.280` vs **`proggen` `3.342`**.
  - **Pool scaling (`scaling_summary.json`)**: V-JEPA rises monotonically from `2.323` (random) -> `2.621` (N=8) ->
    `2.750` (N=16) -> `3.043` (N=32) -> `3.381` (N=64) -> `3.585` (N=128); solver time 0.13–5.25 s.

## Running right now

- Nothing running for Helios on lab hosts, ABCI, or mdx.

## Next, in order

1. **Confirm cleanup & repo plan with the user (D1–D3 in `docs/PLAN.md`)**:
   - **D1**: Remove obsolete `kashiwa100:~/Helios` (363 MB, 246 deleted files) and keep `kashiwa100:~/Helios_abci` as the
     sole Domain A worker copy.
   - **D2**: Target venue, paper structure, and writing plan (whether to build a LaTeX `paper/` project here and
     complete Method + Experiments sections from the 2026-07-22 `proggen` / `progx0` / `mgb50` results).
   - **D3**: Which remaining experiments (if any) are needed before writing (e.g., full `mgb50` run of `proggen` /
     `progx0`, human study, or second video diffusion backbone).
2. **Start a fresh Antigravity session inside `~/Helios`** to continue Helios research & writing cleanly without
   carrying `visllm` context.

## With the user

- **Open decisions**: **D1** (delete obsolete `kashiwa100:~/Helios`), **D2** (target venue & LaTeX writing setup), **D3**
  (remaining experiments before paper draft).
