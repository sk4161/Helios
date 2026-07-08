"""Subject-only perceptual diversity: DreamSim / LPIPS / Vendi on the SAM2-masked, bbox-cropped
fish (background removed) — independent of the QIP objective AND free of the shared-background
confound that washes out full-frame DreamSim/LPIPS.

Per video: SAM2-track -> per-frame mask; for each sampled frame crop to the mask bbox (pad),
optionally zero the background, resize. Then the same metrics as eval_diversity_perceptual:
  DreamSim div (mean pairwise 1-cos of mean-frame embeddings), LPIPS div (mean pairwise),
  Vendi (RBF kernel, global sigma from the random set).
"""
import argparse, glob, itertools, json, os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # sam2_track, patch_vos_compile_mode  # noqa: E402
from diffusers.utils import load_image  # noqa: E402


def _vendi_from_K(K):
    n = K.shape[0]; ev = np.linalg.eigvalsh(K / n).clip(min=0); ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


def vendi_rbf(D, sigma):
    K = np.exp(-(D ** 2) / (2 * sigma ** 2)); np.fill_diagonal(K, 1.0); return _vendi_from_K(K)


def four_subsets(n, cap=100_000, seed=0):
    """All 4-subsets when feasible, else a seeded 100k sample (large pools)."""
    import math
    if math.comb(n, 4) <= cap:
        yield from itertools.combinations(range(n), 4)
    else:
        rng = np.random.default_rng(seed)
        for _ in range(cap):
            yield tuple(rng.choice(n, 4, replace=False))


def crop_subject(frame, mask, pad=0.12, black_bg=True, min_px=64):
    """frame [H,W,3] uint8, mask [H,W] bool -> PIL subject crop (bg zeroed, bbox-cropped)."""
    if mask.sum() < min_px:
        return Image.fromarray(frame)                       # fallback: whole frame
    ys, xs = np.where(mask)
    H, W = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph, pw = int((y1 - y0) * pad) + 2, int((x1 - x0) * pad) + 2
    y0, y1 = max(0, y0 - ph), min(H, y1 + ph); x0, x1 = max(0, x0 - pw), min(W, x1 + pw)
    f = frame.copy()
    if black_bg:
        f = f * mask[..., None]
    return Image.fromarray(f[y0:y1, x0:x1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--lpips_size", type=int, default=256)
    ap.add_argument("--no_black_bg", action="store_true", help="keep local background inside the crop")
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    ap.add_argument("--out", default="output_helios/subject_perceptual.json")
    args = ap.parse_args()
    device = "cuda"

    import lpips as lpips_lib
    from dreamsim import dreamsim
    ds_model, ds_pre = dreamsim(pretrained=True, device=device, cache_dir=os.path.expanduser("~/.cache/dreamsim"))
    lp = lpips_lib.LPIPS(net="alex").to(device).eval()
    bbox = best_box(*detect_boxes_with_gdino(load_image(args.image_path), args.gdino_text,
                                             "IDEA-Research/grounding-dino-tiny", device)[:2])
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)

    @torch.inference_mode()
    def video_repr(path):
        buf = PyVideoReader(str(path), threads=0).decode()         # [T,H,W,3]
        masks = pp.sam2_track(predictor, str(path), bbox, device)  # [T,H,W] bool cpu
        T = buf.shape[0]
        idx = np.linspace(0, T - 1, min(args.frames, T)).round().astype(int)
        crops = [crop_subject(buf[i], masks[i].numpy(), black_bg=not args.no_black_bg) for i in idx]
        ds_in = torch.cat([ds_pre(c) for c in crops], 0).to(device)
        emb = F.normalize(ds_model.embed(ds_in).mean(0), dim=-1)
        lps = torch.stack([F.interpolate(
            (torch.from_numpy(np.array(c.resize((args.lpips_size, args.lpips_size)))).permute(2, 0, 1)
             .float().to(device) / 255.0).unsqueeze(0), size=(args.lpips_size, args.lpips_size),
            mode="bilinear", align_corners=False).squeeze(0) for c in crops], 0) * 2 - 1
        return emb, lps

    sets = {}
    for spec in args.set:
        name, gpat = spec.split("=", 1)
        paths = sorted(glob.glob(gpat if os.path.isabs(gpat) else str(_ROOT / gpat)))
        if len(paths) < 2:
            print(f"[skip] {name}"); continue
        embs, lps = zip(*[video_repr(p) for p in paths])
        n = len(paths); D_ds = np.zeros((n, n)); D_lp = np.zeros((n, n))
        with torch.inference_mode():
            for i, j in itertools.combinations(range(n), 2):
                D_ds[i, j] = D_ds[j, i] = 1.0 - float((embs[i] @ embs[j]).item())
                D_lp[i, j] = D_lp[j, i] = float(lp(lps[i], lps[j]).mean().item())
        sets[name] = {"n": n, "D_ds": D_ds, "D_lp": D_lp}
        print(f"  {name}: {n} videos")

    def off(M):
        n = M.shape[0]; return M[~np.eye(n, dtype=bool)]
    ref = sets.get("random") or next(iter(sets.values()))
    sds = float(np.median(off(ref["D_ds"]))) or 1e-6
    slp = float(np.median(off(ref["D_lp"]))) or 1e-6
    print(f"[global RBF sigma] dreamsim={sds:.4f} lpips={slp:.4f}\n")

    results = {"_rbf_sigma": {"dreamsim": round(sds, 5), "lpips": round(slp, 5)},
               "_black_bg": not args.no_black_bg}
    for name, s in sets.items():
        n, Dd, Dl = s["n"], s["D_ds"], s["D_lp"]
        rec = {"n": n, "dreamsim_div": round(float(np.mean(off(Dd))), 4),
               "lpips_div": round(float(np.mean(off(Dl))), 4),
               "vendi_ds": round(vendi_rbf(Dd, sds), 3), "vendi_lp": round(vendi_rbf(Dl, slp), 3)}
        if n > 4:
            subs = list(four_subsets(n))
            rec["vendi_ds@4"] = round(float(np.mean([vendi_rbf(Dd[np.ix_(c, c)], sds) for c in subs])), 3)
            rec["vendi_lp@4"] = round(float(np.mean([vendi_rbf(Dl[np.ix_(c, c)], slp) for c in subs])), 3)
        results[name] = rec
        print(f"{name:<18} dreamsim={rec['dreamsim_div']:<8} lpips={rec['lpips_div']:<8} "
              f"vendi_ds={rec.get('vendi_ds@4', rec['vendi_ds'])}  vendi_lp={rec.get('vendi_lp@4', rec['vendi_lp'])}")

    Path(args.out if os.path.isabs(args.out) else str(_ROOT / args.out)).write_text(json.dumps(results, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
