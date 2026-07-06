"""Perceptual DIVERSITY of 4-video sets: DreamSim, LPIPS, and Vendi Score.

Per video: sample `--frames` frames uniformly.
  - DreamSim div : mean over video-pairs of (1 - cos(dreamsim_emb_i, dreamsim_emb_j)),
                   where dreamsim_emb is the L2-normalized mean of per-frame DreamSim embeddings.
  - LPIPS div    : mean over video-pairs of (mean over aligned frames LPIPS(frame_i, frame_j)).
  - Vendi score  : effective number of distinct videos = exp(Shannon entropy of the eigenvalues
                   of K/n), K = cosine-similarity Gram matrix of the per-video DreamSim embeddings
                   (PSD, K_ii=1). Range [1, n]. For a >4 'random' pool we also report the mean
                   Vendi over all 4-subsets, so it's comparable to the n=4 pruned sets.
All metrics: larger = more diverse.
"""
import argparse
import glob
import itertools
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402


def _vendi_from_K(K: np.ndarray) -> float:
    """K: n x n PSD similarity, K_ii=1. Vendi = exp(entropy(eigs(K/n))). Range [1, n]."""
    n = K.shape[0]
    ev = np.linalg.eigvalsh(K / n).clip(min=0)
    ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


def vendi_cos(embs: torch.Tensor) -> float:
    """Cosine-Gram Vendi (degenerate when off-diagonal similarities are uniformly high)."""
    x = F.normalize(embs.float(), dim=-1).cpu().numpy()
    return _vendi_from_K(x @ x.T)


def vendi_rbf(D: np.ndarray, sigma: float) -> float:
    """RBF-kernel Vendi from a distance matrix D and a GLOBAL bandwidth sigma."""
    K = np.exp(-(D ** 2) / (2 * sigma ** 2))
    np.fill_diagonal(K, 1.0)
    return _vendi_from_K(K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--lpips_size", type=int, default=256)
    ap.add_argument("--out", default="output_helios/diversity_perceptual.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    import lpips as lpips_lib
    from dreamsim import dreamsim
    ds_model, ds_pre = dreamsim(pretrained=True, device=device,
                                cache_dir=os.path.expanduser("~/.cache/dreamsim"))
    lp = lpips_lib.LPIPS(net="alex").to(device).eval()

    def load_frames(path, k):
        buf = PyVideoReader(str(path), threads=0).decode()  # [T,H,W,3] uint8
        T = buf.shape[0]
        idx = np.linspace(0, T - 1, min(k, T)).round().astype(int)
        return buf[idx]                                       # [k,H,W,3] uint8

    @torch.inference_mode()
    def video_repr(path):
        fr = load_frames(path, args.frames)
        # DreamSim per-frame embeddings -> mean -> L2 norm
        ds_in = torch.cat([ds_pre(Image.fromarray(f)) for f in fr], 0).to(device)  # [k,3,224,224]
        emb = ds_model.embed(ds_in).mean(0)                  # [D]
        # LPIPS frames: [-1,1], resized
        t = torch.from_numpy(fr).permute(0, 3, 1, 2).float().to(device) / 255.0
        t = F.interpolate(t, size=(args.lpips_size, args.lpips_size), mode="bilinear", align_corners=False)
        t = t * 2 - 1
        return F.normalize(emb, dim=-1), t                    # ([D], [k,3,S,S])

    # ---- pass 1: per-set pairwise DreamSim & LPIPS distance matrices ----
    sets = {}
    for spec in args.set:
        name, gpat = spec.split("=", 1)
        paths = sorted(glob.glob(gpat if os.path.isabs(gpat) else str(_ROOT / gpat)))
        if len(paths) < 2:
            print(f"[skip] {name}: <2 videos"); continue
        embs, lps = [], []
        for p in paths:
            e, t = video_repr(p)
            embs.append(e); lps.append(t)
        n = len(paths)
        E = torch.stack(embs, 0)
        D_ds = np.zeros((n, n)); D_lp = np.zeros((n, n))
        with torch.inference_mode():
            for i, j in itertools.combinations(range(n), 2):
                d_ds = 1.0 - float((embs[i] @ embs[j]).item())
                d_lp = float(lp(lps[i], lps[j]).mean().item())
                D_ds[i, j] = D_ds[j, i] = d_ds
                D_lp[i, j] = D_lp[j, i] = d_lp
        sets[name] = {"paths": paths, "n": n, "E": E, "D_ds": D_ds, "D_lp": D_lp}

    # ---- global RBF bandwidths from the `random` set's off-diagonal distances (median) ----
    def off_diag(M):
        n = M.shape[0]; return M[~np.eye(n, dtype=bool)]
    ref = sets.get("random") or next(iter(sets.values()))
    sig_ds = float(np.median(off_diag(ref["D_ds"]))) or 1e-6
    sig_lp = float(np.median(off_diag(ref["D_lp"]))) or 1e-6
    print(f"[global RBF sigma] dreamsim={sig_ds:.4f}  lpips={sig_lp:.4f}  (from '{('random' if 'random' in sets else 'first')}')\n")

    # ---- pass 2: diversity metrics ----
    results = {"_rbf_sigma": {"dreamsim": round(sig_ds, 5), "lpips": round(sig_lp, 5)}}
    for name, s in sets.items():
        n, D_ds, D_lp = s["n"], s["D_ds"], s["D_lp"]
        rec = {
            "n": n,
            "dreamsim_div": round(float(np.mean(off_diag(D_ds))) / 1, 4),
            "lpips_div": round(float(np.mean(off_diag(D_lp))), 4),
            "vendi_cos": round(vendi_cos(s["E"]), 3),                 # degenerate ref
            "vendi_ds_rbf": round(vendi_rbf(D_ds, sig_ds), 3),       # DreamSim RBF Vendi
            "vendi_lp_rbf": round(vendi_rbf(D_lp, sig_lp), 3),       # LPIPS RBF Vendi
        }
        if n > 4:   # comparable n=4 reference: mean Vendi over all 4-subsets
            subs_ds = [vendi_rbf(D_ds[np.ix_(c, c)], sig_ds) for c in itertools.combinations(range(n), 4)]
            subs_lp = [vendi_rbf(D_lp[np.ix_(c, c)], sig_lp) for c in itertools.combinations(range(n), 4)]
            rec["vendi_ds_rbf@4"] = round(float(np.mean(subs_ds)), 3)
            rec["vendi_lp_rbf@4"] = round(float(np.mean(subs_lp)), 3)
        results[name] = rec
        print(f"{name:<18} dreamsim={rec['dreamsim_div']:<7} lpips={rec['lpips_div']:<7} "
              f"vendi_ds_rbf={rec.get('vendi_ds_rbf@4', rec['vendi_ds_rbf'])}  "
              f"vendi_lp_rbf={rec.get('vendi_lp_rbf@4', rec['vendi_lp_rbf'])}  (cos={rec['vendi_cos']})")

    Path(args.out if os.path.isabs(args.out) else str(_ROOT / args.out)).write_text(
        json.dumps(results, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
