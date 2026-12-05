# Draft: Introduction & Related Work

Working title: **Progressive Group Selection for Distilled Video Diffusion: Choosing Diverse Subject Motions at Near-Zero Overhead**

(移植前提の Markdown。`\cite{...}` はプレースホルダ。数値は 2026-07-08 時点の実測。
`[TODO]` は走行中実験の結果で更新する箇所。)

---

## 1. Introduction

Video diffusion models have crossed a practical threshold: with distillation, a
minute-scale sampling process has collapsed to a few denoising steps, and a single
high-resolution clip is now generated in seconds \cite{dmd2, selfforcing, helios}.
This shifts the bottleneck of interactive video creation. When one video costs minutes,
the question is *how to make that one video good*; when it costs seconds, the question
becomes *which few videos, out of the many one could afford, should be shown to the
user*. A single text or image prompt legitimately admits many futures — a pigeon may
turn its head, preen, or startle — and a creator exploring options is served best by a
small set of samples that covers *distinct subject behaviors*, not by near-duplicates.

Selecting such a set is harder than it looks, for two reasons. First, **what to score**:
frame-level appearance distances reward differences in backgrounds, lighting, or camera
jitter — factors that either do not matter to the user or actively corrupt the notion of
"different behavior." What distinguishes useful video variants is the *subject's
motion*, which is entangled in optical flow with ego-motion of the camera and is
invisible to image-level features. Second, **when to score**: diversity of a group can
only be judged after the candidates exist, but generating a large candidate pool to
completion erases the speed advantage that distillation just bought. Prior work on
group-level inference for *image* diffusion \cite{groupinference} resolves the second
problem elegantly — score intermediate denoising predictions, prune the pool
progressively — but its transfer to video is not obvious: video generation has *three*
distinct progress axes along which an intermediate "preview" can be cheap — elapsed
frames (temporal), spatial resolution, and denoising timesteps — and, as we show, they
are far from equally informative.

We address both problems for distilled video diffusion. Our method generates a pool of
$N$ candidates *chunk by chunk* and selects $k{=}4$ by maximizing a group objective
$\max_S \sum_{i \in S} E^o_i + \lambda \sum_{i<j \in S} D_{ij}$, solved exactly as a
quadratic integer program following \cite{groupinference}. The unary term $E^o$ is the
subject's motion energy — foreground displacement integrated over a temporal horizon,
after *physically removing camera motion* by background-anchored homography warping
\cite{idt, ransac} — and the pairwise term $D$ combines a flow-space motion difference
adapted from MotionModes \cite{motionmodes} with a patch-level DINO appearance distance
\cite{dinov2, groupinference}, weighted evenly. Subject masks come off-the-shelf from
GroundingDINO + SAM2 \cite{gdino, sam2}. Crucially, selection happens *progressively*:
candidates are scored on 33-, 65-, and 97-frame prefixes and pruned
$N{\to}N/2{\to}N/4{\to}4$, so most of the pool is never generated to full length.

Which axis to prune along is an empirical question, and we answer it with a
fidelity analysis in the spirit of \cite{groupinference}'s Fig. 3: for each cheap view
of the pool (a frame prefix; a pyramid-stage low-resolution preview; a mid-stage
$x_0$ prediction), we measure how well its scores and its selected group agree with
full-signal selection. The result is unambiguous — and, for the resolution axis,
opposite to the image-domain finding. Score fidelity grows smoothly along the temporal
axis (rank correlation $\rho \approx 0.7$ at one third of the video, $\approx 0.9$ at
two thirds), while quarter-resolution pyramid previews are *uninformative even at full
length* (overlap with the reference selection at chance level), and half-resolution
previews remain weaker than merely watching one third of the full-resolution video.
Subject-motion diversity, unlike image-level group structure, lives in temporal extent
— coarse pyramid stages are re-denoised by later stages and do not yet commit to the
motion detail that our objective measures. The pure timestep axis is nearly degenerate
in a distilled model (two steps per stage leave a single interior point), and that
point is *nearly free*: the $x_0$ prediction after the first of the two final-stage
steps reproduces full-signal scoring almost exactly ($\rho \approx 0.97$, selection
overlap $0.84$ at full length) — the distilled model commits its content one step
before it finishes.
This analysis justifies temporal-progressive pruning as *the* pruning scheme for this
model class, and it doubles as a caution for porting image-domain group inference to
video verbatim.

We validate on 50 scenes built from MovieGen Video Bench prompts \cite{moviegen}, each
with a 32-candidate pool. Against the random-selection expectation (exact over all
$\binom{32}{4}$ subsets), full-information selection improves held-out V-JEPA2
\cite{vjepa2} group diversity (RBF Vendi score \cite{vendi}) by **+33.2%** with a
**50/50 per-scene win rate** ($p \approx 10^{-15}$, Wilcoxon); subject-masked DreamSim
and LPIPS diversities \cite{dreamsim, lpips} improve by +23.3% and +17.8%. Progressive
pruning retains nearly all of this gain (+31.5% V-JEPA2; statistically
indistinguishable from full information, $p = 0.56$) while scoring most candidates only
on prefixes. Selection quality *scales* with pool size and does not saturate in our range: with
nested pools $N \in \{8,\dots,128\}$ (16 scenes), V-JEPA2 group diversity rises
monotonically from +13.1% ($N{=}8$) to **+54.5%** ($N{=}128$) over the random-@4
expectation, each doubling beyond $N{=}16$ individually significant; subject-masked
metrics rise more slowly (+33.8% / +29.4% at $N{=}128$). Scoring overhead stays a
small fraction of generation (3.2 s vs 15.3 s per candidate; pairwise 2.6 ms, solver
$\le$ 5 s at $N{=}128$), so the compute-optimal choice is governed by generation
throughput alone. We further document a negative
result that sharpens the setting: on a distilled backbone, the classical inference-time
knobs — more denoising steps, classifier-free guidance — do not improve quality and act
only as alternative random draws, making *sample count* the sole effective scaling axis
and group selection the natural way to spend it.

**Contributions.**
1. A subject-centric group-selection objective for video: camera-compensated,
   mask-restricted motion energy and pairwise motion difference, assembled from
   prior-validated components \cite{motionmodes, groupinference, idt} without new
   heuristics, solved exactly as a QIP.
2. Progressive temporal pruning for candidate pools of a distilled chunk-wise video
   model, with an axis-fidelity analysis (temporal / resolution / timestep) showing
   that — contrary to the image domain — only the temporal axis supports pruning.
3. A 50-scene evaluation with held-out metrics showing large, consistent diversity
   gains over random selection at a fraction of full-pool compute, plus evidence that
   steps/CFG scaling is degenerate for distilled video models.

---

## 2. Related Work

### 2.1 Inference-time scaling and group-level inference for diffusion

Inference-time scaling allocates extra sampling compute to improve outputs, classically
via best-of-$N$ reranking with a reward or verifier \cite{inferencescaling, videoreward}.
These methods optimize *per-sample quality*; the returned set collapses toward the
reward mode and offers no coverage guarantee. Closest to us, group inference
\cite{groupinference} reformulates image generation as selecting a *group*: a pool of
partially denoised candidates is scored with unary (quality/consistency) and pairwise
(DINO diversity) terms, a QIP selects the group, and the pool is pruned progressively
along the denoising trajectory. We adopt their solver and their progressive philosophy,
but depart in the two places where video changes the problem: the pairwise signal
(subject motion in compensated flow space, rather than image features alone) and the
pruning axis (temporal prefixes, which have no image analogue; we show the denoising /
resolution axes that work for images carry almost no decision-relevant information in a
pyramid-distilled video model). Particle guidance and related coupled-sampling methods
\cite{particleguidance, dpp} instead modify the sampling dynamics of a batch to repel
samples; they presuppose meaningful guidance gradients over many steps and, as we show,
have no purchase on a 2-step distilled sampler.

### 2.2 Diverse and controllable motion generation

MotionModes \cite{motionmodes} is the closest work on *motion* diversity: it explores
distinct object motions in an image-to-video model by optimizing flow-space energies
during sampling. We inherit its core quantities — foreground motion energy relative to
background, and a magnitude/direction pairwise flow difference — but repurpose them
from *guidance losses* (wrapped in softplus/thresholds to shape gradients) to *raw
physical scores* for post-hoc selection, which removes per-sample optimization cost and
the associated distribution shift, and lets an exact solver replace gradient descent.
Camera compensation by background-model subtraction has a long history in action
recognition; we follow the improved-dense-trajectories recipe \cite{idt} — RANSAC
homography on background matches, warp, and re-estimate flow \cite{raft} — with the
background defined by a tracked subject mask \cite{gdino, sam2} rather than heuristics.

### 2.3 Fast video diffusion

Step-distillation (DMD and successors \cite{dmd, dmd2}) and causal/chunk-wise
formulations \cite{selfforcing, causvid} have made second-scale video generation
practical; Helios \cite{helios} combines a resolution-pyramid sampler with DMD-style
distillation and chunk-wise autoregression, which is the backbone we build on. This
model class reshapes the inference-scaling landscape: guidance is baked in at
distillation time, steps are few and fixed, and quality is insensitive to both (we
verify this empirically). What distillation leaves open — and what our method exploits —
is throughput: many candidates per unit time, i.e., scaling the *pool*, with selection
deciding what reaches the user. Concurrently, the chunk-wise structure gives a natural
temporal checkpoint for pruning that image models lack.

### 2.4 Measuring group diversity

Evaluating a *set* of generations requires set-level metrics: we report the Vendi score
\cite{vendi} (effective number of distinct samples) over RBF kernels on three
representations — V-JEPA2 video embeddings \cite{vjepa2}, which encode temporal
dynamics and are held out from our objective; and subject-masked DreamSim
\cite{dreamsim} and LPIPS \cite{lpips}, which isolate the tracked subject before
measuring perceptual distance. We deliberately avoid DINO-based evaluation, since DINO
features enter our selection objective; held-out evaluators guard against the metric
circularity noted in prior selection work `[cite where noted, or drop the clause]`.

---

### メモ（本文外）

- **数値の出どころ**: 50シーン集計 = `output_helios/mgb50_summary.json`;
  3軸忠実度 = `output_helios/axes_fidelity.{png,json}`; N/A プローブ = pigeon 4 シード
  (steps 4-4-4 / CFG 1.5, MAE・目視).
- **[TODO] 更新予定**: (a) x0mid の忠実度 2 点 (8 シーン, job 2022466),
  (b) N=8..128 スケーリング曲線と compute-vs-quality (16 シーン, jobs 2022461/62),
  (c) intro の "fraction of full-pool compute" を実測タイミング表で裏付け。
- **未執筆で必要**: 引用キーの実体化 (bib), Fig.1 (method overview), Fig.3 相当
  (axes_fidelity), 表 (50-scene main results), scaling 図。
- 会場様式・匿名化は未定のため未反映。
