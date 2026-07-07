"""PSEUDO-progressive selection (no regeneration) with the camera-compensated motion objective.

Progressive pruning only ever looks at the first `frame_count` frames of each survivor at each
checkpoint, and a survivor's later frames are identical to its full generated video. So we can
reproduce a progressive schedule on ALREADY-GENERATED full videos by truncating frames per
checkpoint -- no regeneration needed. SAM2 track + RAFT flow + camera-compensation are computed
once per video (full length) and sliced at each checkpoint.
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
import progressive_pruning as pp  # noqa: E402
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
    ap.add_argument("--prune_schedule", type=int, nargs="+", default=[48, 12, 4])
    ap.add_argument("--frame_counts", type=int, nargs="+", default=[33, 65, 97])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lambda_score", type=float, default=1.5)
    ap.add_argument("--w_o", type=float, default=0.5)
    ap.add_argument("--w_s", type=float, default=0.25)
    ap.add_argument("--w_dir", type=float, default=0.25)
    ap.add_argument("--w_motion", type=float, default=0.5)
    ap.add_argument("--w_appear", type=float, default=0.5)
    # Fixed scales (prior-work convention: raw scores, no pool-relative min-max). Being
    # pool-independent, the ruler is identical at every checkpoint AND identical to naive's —
    # and realizable in TRUE progressive (constants known before generation).
    ap.add_argument("--eo_scale", type=float, default=5.0)
    ap.add_argument("--es_scale", type=float, default=2.5)
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--clip_frames", type=int, default=8)
    ap.add_argument("--camera_model", default="homography", choices=["median", "affine", "homography"])
    ap.add_argument("--compensation", default="warp", choices=["subtract", "warp"])
    ap.add_argument("--appearance", default="clip", choices=["clip", "dino"])
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    assert len(args.prune_schedule) == len(args.frame_counts)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    vdir = Path(args.video_dir if os.path.isabs(args.video_dir) else _ROOT / args.video_dir)
    paths = sorted(glob.glob(str(vdir / args.video_glob)))
    seeds = [int(SEED_RE.search(Path(p).stem).group(1)) for p in paths]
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

    if args.appearance == "dino":
        from transformers import AutoModel
        m_app = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    else:
        from transformers import CLIPModel
        m_clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
        CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    # precompute full-length masks + camera-compensated flow + appearance embedding per video
    masks_full, flow_full, appear = [], [], []
    for p in paths:
        buf = PyVideoReader(str(p), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
        T = frames.shape[0]
        cidx = torch.linspace(0, T - 1, min(args.clip_frames, T)).round().long().tolist()
        if args.appearance == "dino":
            appear.append(dino_frame_features(frames[cidx], m_app, device))   # [k,P,C]
        else:
            a = pp.clip_embed(frames[cidx], m_clip, None, CLIP_MEAN, CLIP_STD, device).mean(0, keepdim=True)
            appear.append(F.normalize(a, dim=-1))                             # [1,D] full-frame appearance
        m = pp.sam2_track(predictor, str(p), bbox, device)                    # [T,H,W] cpu
        f = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                              compute_dtype=torch.bfloat16)                   # [2,T-1,H,W] cpu
        if args.compensation == "warp":
            f = compensated_flow_warp(raft, frames, m, device, flow1=f)
        else:
            f = camera_compensate(f.to(device), m, model=args.camera_model).cpu()
        masks_full.append(m); flow_full.append(f)
    print(f"[precompute] tracked+flow+clip {len(paths)} videos")

    def stage(idx_list, fc, h):
        """compute disp/comb/bg/Eo/Es for videos in idx_list truncated to fc frames."""
        disps, combs, Eo, Es, Edir = [], [], [], [], []
        for i in idx_list:
            f = flow_full[i][:, :fc - 1].to(device)
            m = masks_full[i][:fc].to(device)
            hh = min(h, f.shape[1])
            disp, vis = compute_horizon_displacement(f, hh)
            fg = pp._resize_mask(pp._reduce_or(m, hh), disp.shape[-2], disp.shape[-1])
            comb = fg & vis; bg = (~fg) & vis
            eo, es, edir = motion_unary(disp, comb, bg)
            disps.append(disp); combs.append(comb); Eo.append(eo); Es.append(es); Edir.append(edir)
        return disps, combs, np.array(Eo), np.array(Es), np.array(Edir)

    alive = list(range(len(paths)))
    survivors = {"initial": [seeds[i] for i in alive]}
    for ci, (fc, K) in enumerate(zip(args.frame_counts, args.prune_schedule)):
        disps, combs, Eo, Es, Edir = stage(alive, fc, args.horizon)
        n = len(alive); motD = np.zeros((n, n))
        for a, b in itertools.combinations(range(n), 2):
            motD[a, b] = motD[b, a] = motion_binary(disps[a], disps[b], combs[a] & combs[b])
        if args.appearance == "dino":
            appD = dino_patch_distance_matrix([appear[i] for i in alive])
        else:
            appD = appearance_distance_matrix(torch.cat([appear[i] for i in alive], 0))
        D = hybrid_binary(motD, appD, args.w_motion, args.w_appear)
        u = args.w_o * np.clip(Eo / args.eo_scale, 0, None) \
            + args.w_s * np.clip(1.0 - Es / args.es_scale, 0, 1) \
            + args.w_dir * (1.0 - Edir)
        keep = sorted(qip_greedy(u, D, K, args.lambda_score))
        alive = [alive[i] for i in keep]
        survivors[f"after_ckpt{ci}_f{fc}"] = [seeds[i] for i in alive]
        print(f"  ckpt{ci} f{fc}: {n}->{len(alive)} keep seeds {[seeds[i] for i in alive]}")

    for rank, i in enumerate(alive):
        shutil.copy(paths[i], str(out_dir / f"rank{rank}_seed{seeds[i]}.mp4"))
    survivors["final"] = [seeds[i] for i in alive]
    (out_dir / "survivors.json").write_text(json.dumps(survivors, indent=2))
    print(f"[done] final seeds {[seeds[i] for i in alive]} -> {out_dir}")


if __name__ == "__main__":
    main()
