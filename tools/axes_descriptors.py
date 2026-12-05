"""Descriptors for the 3-axis pruning-fidelity analysis (Fig.3-right analog).

Given a pool directory (final videos OR pyramid-stage preview videos at reduced resolution),
computes selection descriptors (Eo, Ed, DINO appD) for MULTIPLE frame prefixes in one pass:
flow / SAM2 masks are computed once per video at full length, then sliced per prefix.
The GDINO seed box is detected on the full-res conditioning image and auto-scaled to the
pool's video resolution (so quarter/half-res previews work unchanged).

Output npz keys per prefix P: Eo_P, Ed_P, App_P (+ seeds).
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
    ap.add_argument("--prefixes", type=int, nargs="+", default=[17, 33, 49, 65, 81, 97])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--gdino_text", required=True)
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    vdir = Path(args.video_dir if os.path.isabs(args.video_dir) else _ROOT / args.video_dir)
    paths = sorted(glob.glob(str(vdir / "seed*.mp4")))
    seeds = [int(SEED_RE.search(Path(p).stem).group(1)) for p in paths]
    print(f"[pool] {len(paths)} videos from {vdir}")

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
    ref = load_image(args.image_path)
    boxes, scores, _ = detect_boxes_with_gdino(ref, args.gdino_text,
                                               "IDEA-Research/grounding-dino-tiny", device)
    bbox_full = best_box(boxes, scores)
    # auto-scale bbox from conditioning-image coords to this pool's video resolution
    probe = PyVideoReader(paths[0], threads=0).decode()
    vH, vW = probe.shape[1], probe.shape[2]
    sx, sy = vW / ref.width, vH / ref.height
    bbox = [bbox_full[0] * sx, bbox_full[1] * sy, bbox_full[2] * sx, bbox_full[3] * sy]
    print(f"[bbox] video {vW}x{vH}, scale ({sx:.2f},{sy:.2f}) -> {['%.1f' % b for b in bbox]}")

    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)
    from transformers import AutoModel
    m_dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    # precompute per video (full length, once)
    flow_full, masks_full, frames_all = [], [], []
    for p in paths:
        buf = PyVideoReader(str(p), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
        m = pp.sam2_track(predictor, str(p), bbox, device)
        # torchvision RAFT needs both sides >= 128 px; bilinearly upsample low-res
        # previews (adds no information, so preview fidelity is still what's measured)
        if min(frames.shape[-2:]) < 128:
            frames = torch.nn.functional.interpolate(
                frames.float(), scale_factor=2, mode="bilinear", align_corners=False
            ).round_().clamp_(0, 255).to(torch.uint8)
        f = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                              compute_dtype=torch.bfloat16)
        f = compensated_flow_warp(raft, frames, m, device, flow1=f)
        flow_full.append(f); masks_full.append(m); frames_all.append(frames)
    print(f"[precompute] done")

    out = {"seeds": np.array(seeds)}
    N = len(paths)
    T_avail = min(fl.shape[1] + 1 for fl in flow_full)
    for fc in args.prefixes:
        fc = min(fc, T_avail)
        Eo, disps, combs, feats = [], [], [], []
        for i in range(N):
            f = flow_full[i][:, :fc - 1].to(device)
            m = masks_full[i][:fc].to(device)
            H, W = f.shape[-2:]
            dim = torch.tensor([W, H], dtype=f.dtype, device=device).view(2, 1, 1, 1)
            disp, vis = compute_horizon_displacement(f, min(args.horizon, f.shape[1]))
            fg = pp._resize_mask(pp._reduce_or(m, min(args.horizon, f.shape[1])),
                                 disp.shape[-2], disp.shape[-1])
            comb = fg & vis; bg = (~fg) & vis
            eo, _, _ = motion_unary(disp / dim, comb, bg)
            cidx = torch.linspace(0, fc - 1, 8).round().long().tolist()
            feats.append(dino_frame_features(frames_all[i][cidx], m_dino, device))
            Eo.append(eo); disps.append(disp); combs.append(comb)
        Ed = np.zeros((N, N))
        for a, b in itertools.combinations(range(N), 2):
            Ed[a, b] = Ed[b, a] = motion_binary(disps[a], disps[b], combs[a] & combs[b])
        out[f"Eo_{fc}"] = np.array(Eo)
        out[f"Ed_{fc}"] = Ed
        out[f"App_{fc}"] = dino_patch_distance_matrix(feats)
        print(f"  prefix {fc}: done")
        del disps
        torch.cuda.empty_cache()
    np.savez(args.out, **out)
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
