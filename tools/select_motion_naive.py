"""Naive selection with the redesigned motion objective (camera-compensated subject motion).

Given a directory of candidate videos, pick top-k via QIP where:
  unary u_i = w_o * minmax(Eo) + w_s * (1 - minmax(Es))     (Eo=subject motion, Es=smoothness loss)
  binary D[i,j] = motion_binary(disp_i, disp_j, mask_i & mask_j)   (camera-comp horizon disp)
All flow is RAFT (pixel units), camera ego-motion removed via background-median translation,
then integrated with compute_horizon_displacement. CLIP unary is dropped (per design).
"""
import argparse, glob, itertools, json, os, re, shutil, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
from select_diverse_videos import compute_flow_raft, compute_horizon_displacement, qip_greedy  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import progressive_pruning as pp  # sam2_track, _reduce_or, _resize_mask, _minmax, patch_vos_compile_mode, clip_embed  # noqa: E402
from motion_terms import (  # noqa: E402
    appearance_distance_matrix, camera_compensate, compensated_flow_warp, dino_frame_features,
    dino_patch_distance_matrix, hybrid_binary, motion_binary, motion_unary,
)
from diffusers.utils import load_image  # noqa: E402

SEED_RE = re.compile(r"seed(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--video_glob", default="seed*.mp4")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lambda_score", type=float, default=1.5,
                    help="group-inference default (their 64->4 configs use 1.5)")
    ap.add_argument("--w_o", type=float, default=0.5)
    ap.add_argument("--w_s", type=float, default=0.25)
    ap.add_argument("--w_dir", type=float, default=0.25,
                    help="weight on the Es direction-consistency term (MotionModes)")
    ap.add_argument("--w_motion", type=float, default=0.5, help="binary D weight on subject-motion diversity")
    ap.add_argument("--w_appear", type=float, default=0.5, help="binary D weight on appearance (CLIP) diversity")
    # Fixed scale constants (prior-work convention: raw scores + fixed normalization, NO
    # pool-relative min-max — group-inference feeds raw scores to its QIP; MotionModes uses a
    # fixed max_magnitude). Pool-independent => same ruler for naive and progressive.
    ap.add_argument("--eo_scale", type=float, default=5.0, help="fixed Eo scale (px)")
    ap.add_argument("--es_scale", type=float, default=2.5, help="fixed Es scale")
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--clip_frames", type=int, default=8)
    ap.add_argument("--appearance", default="clip", choices=["clip", "dino"],
                    help="appearance-diversity term: clip = global CLIP embedding cosine; dino = "
                         "group-inference-style DINOv2 patch-aligned distance (finer, layout-aware)")
    ap.add_argument("--camera_model", default="homography", choices=["median", "affine", "homography"],
                    help="camera model for the subtract path (and the warp path's fit)")
    ap.add_argument("--compensation", default="warp", choices=["subtract", "warp"],
                    help="warp = IDT-style: warp frame t+1 by the bg homography and re-run RAFT "
                         "(most accurate); subtract = subtract the model-predicted camera flow")
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    vdir = Path(args.video_dir if os.path.isabs(args.video_dir) else _ROOT / args.video_dir)
    paths = sorted(glob.glob(str(vdir / args.video_glob)))
    assert len(paths) >= args.k, f"need >={args.k} videos, found {len(paths)}"
    seeds = [int(SEED_RE.search(Path(p).stem).group(1)) if SEED_RE.search(Path(p).stem) else i
             for i, p in enumerate(paths)]
    print(f"[pool] {len(paths)} candidates from {vdir}")

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
    bbox = best_box(*detect_boxes_with_gdino(load_image(args.image_path), args.gdino_text,
                                             "IDEA-Research/grounding-dino-tiny", device)[:2])
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)

    # appearance model for the binary D's appearance-diversity term
    if args.appearance == "dino":
        from transformers import AutoModel
        m_app = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    else:
        from transformers import CLIPModel
        m_clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
        CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    disps, combs, Eo, Es, Edir, bg_pre, bg_post, appear = [], [], [], [], [], [], [], []
    for p in paths:
        buf = PyVideoReader(str(p), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()       # [T,3,H,W] uint8
        T = frames.shape[0]
        cidx = torch.linspace(0, T - 1, min(args.clip_frames, T)).round().long().tolist()
        if args.appearance == "dino":
            appear.append(dino_frame_features(frames[cidx], m_app, device))   # [k, P, C] patch feats
        else:
            a = pp.clip_embed(frames[cidx], m_clip, None, CLIP_MEAN, CLIP_STD, device).mean(0, keepdim=True)
            appear.append(F.normalize(a, dim=-1))                             # [1, D] full-frame appearance
        masks = pp.sam2_track(predictor, str(p), bbox, device)                # [T,H,W] bool cpu
        flow = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                                 compute_dtype=torch.bfloat16).to(device)     # [2,T-1,H,W]
        # camera-compensation diagnostic: background residual magnitude before/after
        fgf = pp._resize_mask(masks.to(device), flow.shape[-2], flow.shape[-1])
        bgm = ~(fgf[:-1] | fgf[1:]) if fgf.shape[0] == flow.shape[1] + 1 else ~fgf[:flow.shape[1]]
        mag0 = flow.pow(2).sum(0).sqrt()
        if args.compensation == "warp":
            flow_cc = compensated_flow_warp(raft, frames, masks, device, flow1=flow.cpu()).to(device)
        else:
            flow_cc = camera_compensate(flow, masks, model=args.camera_model)
        mag1 = flow_cc.pow(2).sum(0).sqrt()
        bg_pre.append(float(mag0[bgm].mean().item())); bg_post.append(float(mag1[bgm].mean().item()))

        h = min(args.horizon, flow_cc.shape[1])
        disp, vis = compute_horizon_displacement(flow_cc.to(device), h)        # [2,T-h,H,W],[T-h,H,W]
        fg_red = pp._resize_mask(pp._reduce_or(masks.to(device), h), disp.shape[-2], disp.shape[-1])
        comb = fg_red & vis                                                    # fg & visible (binary D)
        bg_comb = (~fg_red) & vis                                              # bg & visible (Eo bg term)
        eo, es, edir = motion_unary(disp, comb, bg_comb)
        disps.append(disp); combs.append(comb); Eo.append(eo); Es.append(es); Edir.append(edir)
        print(f"  seed{SEED_RE.search(Path(p).stem).group(1) if SEED_RE.search(Path(p).stem) else '?'}: "
              f"Eo={eo:.3f} Es={es:.4f} bg_mag {bg_pre[-1]:.3f}->{bg_post[-1]:.3f}")

    # Prior-work convention: RAW scores, fixed constants; magnitudes are image-dim normalized
    # inside motion_binary (Motion-I2V units, max_magnitude=1.0).
    N = len(paths)
    motD = np.zeros((N, N))
    for i, j in itertools.combinations(range(N), 2):
        motD[i, j] = motD[j, i] = motion_binary(disps[i], disps[j], combs[i] & combs[j])
    if args.appearance == "dino":
        appD = dino_patch_distance_matrix(appear)                              # NxN patch-aligned (1-cos)
    else:
        appD = appearance_distance_matrix(torch.cat(appear, 0))                # NxN (1 - CLIP cos)
    D = hybrid_binary(motD, appD, args.w_motion, args.w_appear)               # raw weighted sum

    Eo = np.array(Eo); Es = np.array(Es); Edir = np.array(Edir)
    u = args.w_o * np.clip(Eo / args.eo_scale, 0, None) \
        + args.w_s * np.clip(1.0 - Es / args.es_scale, 0, 1) \
        + args.w_dir * (1.0 - Edir)                                            # aligned motion -> higher
    np.savez(str(out_dir / "descriptors.npz"), Eo=Eo, Es=Es, Edir=Edir,
             motD=motD, appD=appD, seeds=np.array(seeds))
    keep = sorted(qip_greedy(u, D, args.k, args.lambda_score))
    kept_seeds = [seeds[i] for i in keep]
    print(f"\n[select] kept idx={keep} seeds={kept_seeds}")

    for rank, i in enumerate(keep):
        shutil.copy(paths[i], str(out_dir / f"rank{rank}_seed{seeds[i]}.mp4"))
    (out_dir / "selection.json").write_text(json.dumps({
        "video_dir": str(vdir), "n": N, "k": args.k, "kept_seeds": kept_seeds,
        "weights": {"w_o": args.w_o, "w_s": args.w_s, "w_motion": args.w_motion,
                    "w_appear": args.w_appear, "lambda": args.lambda_score},
        "per_video": [{"seed": seeds[i], "Eo": round(float(Eo[i]), 4), "Es": round(float(Es[i]), 5),
                       "u": round(float(u[i]), 4), "bg_pre": round(bg_pre[i], 4),
                       "bg_post": round(bg_post[i], 4), "kept": i in keep} for i in range(N)],
    }, indent=2))
    print(f"[done] wrote {out_dir}/selection.json + {len(keep)} videos")
    print(f"[bg residual] mean pre={np.mean(bg_pre):.3f} -> post={np.mean(bg_post):.3f} "
          f"(post should be ~0 if camera compensation works)")


if __name__ == "__main__":
    main()
