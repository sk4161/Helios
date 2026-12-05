# Plan — Helios: Progressive Group Selection for Distilled Video Diffusion

Last updated: 2026-12-05 (initial WSL2 hub consolidation; decisions D1–D3 pending user confirmation).

## 1. Research Question

When distilled video diffusion models generate a clip in seconds, how can we select a small set of samples (e.g. $k=4$)
out of a larger candidate pool ($N=32..128$) that covers **distinct subject motions** (rather than background, lighting,
or camera jitter) at **near-zero wall-clock overhead** by pruning candidates progressively during denoising?

Working title (`paper/draft_intro_related.md`):
*Progressive Group Selection for Distilled Video Diffusion: Choosing Diverse Subject Motions at Near-Zero Overhead*

## 2. Current Evidence Inventory (`results_summary/`)

| Experiment | Summary file | Key result |
|---|---|---|
| 50-scene MotionBench (`mgb50`) | `results_summary/mgb50_summary.json` | V-JEPA: random `2.330`, naive `3.107` (50/50 wins), prog `3.066` (44/50); DS: `2.427` / `2.992` / `2.831`; LP: `2.469` / `2.909` / `2.822`. |
| Estimator-independent motion eval (2026-07-22) | `results_summary/motion_alt_summary.json` | MEMFOF: random `2.409`, naive `3.212`, `progx0` `3.224`, **`proggen` `3.342`**; CoTracker: random `2.392`, naive `3.277`, `progx0` `3.280`, **`proggen` `3.342`**. |
| Pool-size scaling ($N=8..128$) | `results_summary/scaling_summary.json`, `scaling_curve.png` | V-JEPA scales `2.323` -> `3.585` (`N=128`); QIP solver 0.13–5.25 s. |
| Intermediate-stage preview fidelity | `results_summary/axes_fidelity.json`, `axes_fidelity.png`, `checkpoint_fidelity.png` | Binary motion-distance rank correlation reaches `r=0.829` by frame 49 and `r=0.914` by frame 65 (`overlap4=0.781`). |

## 3. Open Decisions for the User

- **D1**: Delete the obsolete `kashiwa100:~/Helios` directory (363 MB, 246 deleted tracked files) and keep
  `kashiwa100:~/Helios_abci` (149 GB) as the sole Domain A worker?
- **D2**: Target venue / deadline and writing setup (e.g., convert `paper/draft_intro_related.md` into a LaTeX template
  under `paper/` and draft Method + Experiments)?
- **D3**: Remaining experiments needed before submission (e.g., `proggen` / `progx0` across all 50 `mgb50` scenes,
  wall-clock breakdown table, visual quality / user study, or second distilled backbone)?
