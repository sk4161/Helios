"""MASKED (subject-only) motion diversity of video sets — matches the QIP selection objective
and human perception of "how differently the subject moves".

Per video: SAM2-track the subject -> mask; RAFT flow; horizon displacement; combined mask =
reduce_or(mask, horizon) & visibility. Pairwise = pairwise_distance(disp_i, disp_j, mask_i&mask_j)
(the same masked-motion distance the pipeline's QIP D uses). Set diversity = mean pairwise.
Also RBF-Vendi (global sigma from the random set) = effective number of motion-distinct videos.
"""
import argparse
import glob
import itertools
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
from select_diverse_videos import compute_flow_raft, compute_horizon_displacement, pairwise_distance  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # sam2_track, _reduce_or, _resize_mask, patch_vos_compile_mode  # noqa: E402
from diffusers.utils import load_image  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402


def _vendi_rbf(D, sigma):
    K = np.exp(-(D ** 2) / (2 * sigma ** 2)); np.fill_diagonal(K, 1.0)
    n = K.shape[0]; ev = np.linalg.eigvalsh(K / n).clip(min=0); ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB")
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--down_hw", type=int, nargs=2, default=[96, 160])
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    ap.add_argument("--out", default="output_helios/motion_diversity.json")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
    img = load_image(args.image_path)
    bbox = best_box(*detect_boxes_with_gdino(img, args.gdino_text, "IDEA-Research/grounding-dino-tiny", device)[:2])

    # build SAM2 (shadow-path fix)
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)

    Hf, Wf = args.down_hw

    def motion_descriptor(path):
        fr = torch.from_numpy(PyVideoReader(str(path), threads=0).decode()).permute(0, 3, 1, 2).contiguous()
        masks = pp.sam2_track(predictor, str(path), bbox, device)         # [T,H,W] bool
        flow = compute_flow_raft(raft, fr, device, batch=8, num_flow_updates=8, compute_dtype=torch.bfloat16)
        h = min(args.horizon, flow.shape[1])
        disp, vis = compute_horizon_displacement(flow.to(device), h)      # disp [2,T-h,H,W], vis [T-h,H,W]
        comb = pp._resize_mask(pp._reduce_or(masks.to(device), h), disp.shape[-2], disp.shape[-1]) & vis
        # downsample for a cheap, consistent pairwise metric
        disp_d = F.interpolate(disp, size=(Hf, Wf), mode="bilinear", align_corners=False).cpu()
        comb_d = F.interpolate(comb.float().unsqueeze(1), size=(Hf, Wf), mode="nearest").squeeze(1).bool().cpu()
        return disp_d, comb_d

    sets = {}
    for spec in args.set:
        name, gpat = spec.split("=", 1)
        paths = sorted(glob.glob(gpat if os.path.isabs(gpat) else str(_ROOT / gpat)))
        if len(paths) < 2:
            print(f"[skip] {name}"); continue
        descs = [motion_descriptor(p) for p in paths]
        n = len(paths)
        D = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            di, ci = descs[i]; dj, cj = descs[j]
            D[i, j] = D[j, i] = pairwise_distance(di, dj, ci & cj)
        sets[name] = {"n": n, "D": D}
        print(f"  {name}: tracked {n} videos")

    def off(M):
        n = M.shape[0]; return M[~np.eye(n, dtype=bool)]
    ref = sets.get("random") or next(iter(sets.values()))
    sig = float(np.median(off(ref["D"]))) or 1e-6
    print(f"[global RBF sigma] motion={sig:.4f}")

    results = {"_rbf_sigma_motion": round(sig, 4)}
    for name, s in sets.items():
        D, n = s["D"], s["n"]
        rec = {"n": n, "motion_div": round(float(np.mean(off(D))), 4),
               "motion_vendi": round(_vendi_rbf(D, sig), 3)}
        if n > 4:
            subs = [_vendi_rbf(D[np.ix_(c, c)], sig) for c in itertools.combinations(range(n), 4)]
            rec["motion_vendi@4"] = round(float(np.mean(subs)), 3)
        results[name] = rec
        print(f"{name:<18} motion_div={rec['motion_div']:<8} "
              f"motion_vendi={rec.get('motion_vendi@4', rec['motion_vendi'])}")

    Path(args.out if os.path.isabs(args.out) else str(_ROOT / args.out)).write_text(json.dumps(results, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
