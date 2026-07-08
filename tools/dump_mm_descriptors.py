"""Dump MotionModes-verbatim selection descriptors for a video pool.

Per video: SAM2 mask, RAFT flow with homography-warp camera compensation, horizon-integrated
displacement for h in {4, 8}. Stores, per horizon:
  Eo{h}: fg-bg mean displacement magnitude in DIM-NORMALIZED units (u/W, v/H — Motion-I2V
         convention, same unit system motion_binary uses internally)
  D{h}:  pairwise raw combined_diff matrix (motion_binary: alpha 0.01 / beta 0.99 /
         max_magnitude 1.0 / zero-flow handling, dim-normalized internally)
The npz feeds the exhaustive MotionModes-loss selector (select_mm_exact.py).
"""
import argparse, glob, itertools, os, re, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
from select_diverse_videos import compute_flow_raft, compute_horizon_displacement  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # noqa: E402
from motion_terms import (  # noqa: E402
    compensated_flow_warp, dino_frame_features, dino_patch_distance_matrix, motion_binary,
    motion_unary,
)
from diffusers.utils import load_image  # noqa: E402

SEED_RE = re.compile(r"seed(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    vdir = Path(args.video_dir if os.path.isabs(args.video_dir) else _ROOT / args.video_dir)
    paths = sorted(glob.glob(str(vdir / "seed*.mp4")))
    seeds = [int(SEED_RE.search(Path(p).stem).group(1)) for p in paths]
    print(f"[pool] {len(paths)} videos")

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

    import time as _time
    _t_pv = _time.perf_counter()
    per_h = {h: {"disp": [], "comb": [], "Eo": []} for h in args.horizons}
    appear = []
    for p in paths:
        buf = PyVideoReader(str(p), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
        T = frames.shape[0]
        cidx = torch.linspace(0, T - 1, min(8, T)).round().long().tolist()
        appear.append(dino_frame_features(frames[cidx], m_dino, device))
        m = pp.sam2_track(predictor, str(p), bbox, device)
        flow = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                                 compute_dtype=torch.bfloat16)
        flow = compensated_flow_warp(raft, frames, m, device, flow1=flow).to(device)
        H, W = flow.shape[-2:]
        dim = torch.tensor([W, H], dtype=flow.dtype, device=device).view(2, 1, 1, 1)
        for h in args.horizons:
            disp, vis = compute_horizon_displacement(flow, h)
            fg = pp._resize_mask(pp._reduce_or(m.to(device), h), disp.shape[-2], disp.shape[-1])
            comb = fg & vis; bg = (~fg) & vis
            eo_dim, _, _ = motion_unary(disp / dim, comb, bg)   # dim-normalized units
            per_h[h]["disp"].append(disp); per_h[h]["comb"].append(comb); per_h[h]["Eo"].append(eo_dim)
        print(f"  seed{seeds[len(per_h[args.horizons[0]]['Eo'])-1]}: "
              + " ".join(f"Eo{h}={per_h[h]['Eo'][-1]:.5f}" for h in args.horizons))

    per_video_s = _time.perf_counter() - _t_pv
    _t_pw = _time.perf_counter()
    out = {"seeds": np.array(seeds), "appD": dino_patch_distance_matrix(appear)}
    N = len(paths)
    for h in args.horizons:
        D = np.zeros((N, N))
        ds, cs = per_h[h]["disp"], per_h[h]["comb"]
        for i, j in itertools.combinations(range(N), 2):
            D[i, j] = D[j, i] = motion_binary(ds[i], ds[j], cs[i] & cs[j])
        out[f"Eo{h}"] = np.array(per_h[h]["Eo"]); out[f"D{h}"] = D
    pairwise_s = _time.perf_counter() - _t_pw
    np.savez(args.out, **out)
    import json
    Path(str(args.out) + ".timing.json").write_text(json.dumps({
        "n_videos": N, "per_video_total_s": round(per_video_s, 2),
        "per_video_mean_s": round(per_video_s / max(N, 1), 3),
        "pairwise_total_s": round(pairwise_s, 2), "n_pairs": N * (N - 1) // 2,
    }, indent=2))
    print(f"[timing] per-video {per_video_s:.1f}s ({per_video_s/max(N,1):.2f}s/video), "
          f"pairwise {pairwise_s:.1f}s for {N*(N-1)//2} pairs")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
