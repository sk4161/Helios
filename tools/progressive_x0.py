"""Real progressive pruning with generation savings, optionally deciding at the x0 point.

Two arms, same code path (fair timing comparison):
  --x0_score (default) : each checkpoint chunk PAUSES one step before the final full-res
                         stage finishes; scoring/pruning runs on the x0 prediction; only
                         survivors execute the remaining step (pruned candidates skip it).
  --finish_before_score: chunks are fully generated before scoring (temporal-only pruning,
                         the setting validated by select_qip_progressive).

Scoring per checkpoint mirrors select_qip_progressive: SAM2 mask + warp-compensated RAFT
flow on the stitched prefix video, Eo unary (dim-normalized), D = w_ed*Ed + w_app*DINO,
gurobi QIP. Chunk resume keeps per-seed autoregressive state so earlier chunks are never
re-generated. Wall-clock per phase is written to timing.json.
"""
import argparse, itertools, json, os, sys, time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
from diffusers.models import AutoencoderKLWan  # noqa: E402
from diffusers.utils import load_image  # noqa: E402
from helios.diffusers_version.pipeline_helios_diffusers import HeliosPipeline  # noqa: E402
from helios.diffusers_version.scheduling_helios_diffusers import HeliosScheduler  # noqa: E402
from helios.diffusers_version.transformer_helios_diffusers import HeliosTransformer3DModel  # noqa: E402
from helios.modules.helios_kernels import (  # noqa: E402
    replace_all_norms_with_flash_norms, replace_rmsnorm_with_fp32, replace_rope_with_flash_rope,
)
from select_diverse_videos import compute_flow_raft, compute_horizon_displacement  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # noqa: E402
from qip_solver import solve_qip  # noqa: E402
from motion_terms import (  # noqa: E402
    compensated_flow_warp, dino_frame_features, dino_patch_distance_matrix, motion_binary,
    motion_unary,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--gdino_text", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model", default="BestWishYsh/Helios-Distilled")
    ap.add_argument("--num_seeds", type=int, default=32)
    ap.add_argument("--seed_base", type=int, default=0)
    ap.add_argument("--prune_schedule", type=int, nargs="+", default=[16, 8, 4])
    ap.add_argument("--pyramid_steps", type=int, nargs="+", default=[2, 2, 2])
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--num_frames", type=int, default=99)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--w_ed", type=float, default=0.5)
    ap.add_argument("--w_app", type=float, default=0.5)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--x0_score", action="store_true", default=True)
    g.add_argument("--finish_before_score", dest="x0_score", action="store_false",
                   help="fully generate each chunk before scoring (temporal-only pruning)")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.output_dir if os.path.isabs(args.output_dir) else _ROOT / args.output_dir)
    tmp_dir = out_dir / "tmp"; tmp_dir.mkdir(parents=True, exist_ok=True)

    # ---- Helios (eager, same config as gen_n_videos / the candidate pools) ----
    dtype = torch.bfloat16
    transformer = HeliosTransformer3DModel.from_pretrained(args.model, subfolder="transformer", torch_dtype=dtype)
    transformer = replace_rmsnorm_with_fp32(transformer)
    transformer = replace_all_norms_with_flash_norms(transformer)
    replace_rope_with_flash_rope()
    try:
        transformer.set_attention_backend("_flash_3_hub")
    except Exception:
        try:
            transformer.set_attention_backend("flash_hub")
        except Exception as e:
            # both hub kernels need HF Hub access (version resolution) — fall back to the
            # default (local SDPA/flash) backend so the run never depends on the network
            print(f"[attn] hub kernels unavailable ({type(e).__name__}); using default backend")
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    scheduler = HeliosScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = HeliosPipeline.from_pretrained(args.model, transformer=transformer, vae=vae,
                                          scheduler=scheduler, torch_dtype=dtype).to(device)
    image = load_image(args.image_path).resize((args.width, args.height))

    # ---- scoring models ----
    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
    bbox = best_box(*detect_boxes_with_gdino(load_image(args.image_path), args.gdino_text,
                                             "IDEA-Research/grounding-dino-tiny", device)[:2])
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)
    from transformers import AutoModel
    m_dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    common = dict(prompt=args.prompt, negative_prompt=None, height=args.height, width=args.width,
                  num_frames=args.num_frames, guidance_scale=1.0, is_enable_stage2=True,
                  pyramid_num_inference_steps_list=args.pyramid_steps, is_amplify_first_chunk=True,
                  num_latent_frames_per_chunk=9, history_sizes=[16, 2, 1], keep_first_frame=True,
                  output_type="np", return_dict=False, num_chunks=1, return_state=True)
    seeds = [args.seed_base + i for i in range(args.num_seeds)]
    gens = {s: torch.Generator(device=device).manual_seed(s) for s in seeds}
    states, videos = {}, {}
    alive = list(seeds)
    timers, survivors = {}, {"initial": list(seeds), "x0_score": args.x0_score}

    def gen_chunk(s, pause):
        kw = dict(common, pause_final_stage=pause, generator=gens[s])
        if states.get(s) is None:
            return pipe(image=image, image_noise_sigma_min=0.111, image_noise_sigma_max=0.135, **kw)
        return pipe(image=None, resume_state=states[s], **kw)

    def score(cands, K):
        Eo, disps, combs, feats = [], [], [], []
        for s in cands:
            frames = videos[s]                               # uint8 [T,3,H,W]
            mp4 = tmp_dir / f"seed{s}.mp4"
            pp.write_mp4(frames, str(mp4))
            m = pp.sam2_track(predictor, str(mp4), bbox, device)
            f = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                                  compute_dtype=torch.bfloat16)
            f = compensated_flow_warp(raft, frames, m, device, flow1=f).to(device)
            H, W = f.shape[-2:]
            dim = torch.tensor([W, H], dtype=f.dtype, device=device).view(2, 1, 1, 1)
            disp, vis = compute_horizon_displacement(f, args.horizon)
            fg = pp._resize_mask(pp._reduce_or(m.to(device), args.horizon),
                                 disp.shape[-2], disp.shape[-1])
            comb = fg & vis; bg = (~fg) & vis
            eo, _, _ = motion_unary(disp / dim, comb, bg)
            fc = frames.shape[0]
            cidx = torch.linspace(0, fc - 1, 8).round().long().tolist()
            feats.append(dino_frame_features(frames[cidx], m_dino, device))
            Eo.append(eo); disps.append(disp); combs.append(comb)
        n = len(cands)
        Ed = np.zeros((n, n))
        for a, b in itertools.combinations(range(n), 2):
            Ed[a, b] = Ed[b, a] = motion_binary(disps[a], disps[b], combs[a] & combs[b])
        D = args.w_ed * Ed + args.w_app * dino_patch_distance_matrix(feats)
        keep, how = solve_qip(np.array(Eo), D, K, args.lam)
        del disps
        torch.cuda.empty_cache()
        return [cands[i] for i in keep], how

    for ci, K in enumerate(args.prune_schedule):
        pp.sync(); t0 = time.perf_counter(); dn = 0.0
        for s in alive:
            v, st = gen_chunk(s, pause=args.x0_score)
            dn += pipe.last_denoise_s
            states[s] = st; videos[s] = pp.frames_to_uint8(v)
        pp.sync(); timers[f"gen_ckpt{ci}"] = round(time.perf_counter() - t0, 2)
        timers[f"denoise_ckpt{ci}"] = round(dn, 2)

        t0 = time.perf_counter()
        alive, how = score(alive, K)
        pp.sync(); timers[f"score_ckpt{ci}"] = round(time.perf_counter() - t0, 2)

        if args.x0_score:                    # survivors finish the paused step; pruned never do
            t0 = time.perf_counter(); dn = 0.0
            for s in alive:
                v, st = gen_chunk(s, pause=False)
                dn += pipe.last_denoise_s
                states[s] = st; videos[s] = pp.frames_to_uint8(v)
            pp.sync(); timers[f"finish_ckpt{ci}"] = round(time.perf_counter() - t0, 2)
            timers[f"denoise_finish_ckpt{ci}"] = round(dn, 2)

        for s in list(states):
            if s not in alive:
                states.pop(s); videos.pop(s, None)
        survivors[f"after_ckpt{ci}_f{videos[alive[0]].shape[0]}"] = list(alive)
        print(f"  ckpt{ci}: ->{K} ({how})  keep {alive}  "
              f"[gen {timers[f'gen_ckpt{ci}']}s, score {timers[f'score_ckpt{ci}']}s"
              + (f", finish {timers[f'finish_ckpt{ci}']}s]" if args.x0_score else "]"))

    for rank, s in enumerate(alive):
        pp.write_mp4(videos[s], str(out_dir / f"rank{rank}_seed{s}.mp4"))
    survivors["final"] = list(alive)
    timers["total_s"] = round(sum(v for v in timers.values()), 2)
    (out_dir / "survivors.json").write_text(json.dumps(
        {**survivors, "lambda": args.lam, "w_ed": args.w_ed, "w_app": args.w_app,
         "horizon": args.horizon}, indent=2))
    (out_dir / "timing.json").write_text(json.dumps(timers, indent=2))
    print(f"[final] {alive}\n[timing] {timers}")


if __name__ == "__main__":
    main()
