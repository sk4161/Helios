"""Video-level (temporal-aware) diversity via V-JEPA2.

Each video -> one V-JEPA2 embedding (encodes frame-to-frame dynamics, not just averaged
appearance) -> mean-pool patch tokens -> L2 normalize. Diversity:
  vjepa_div  : mean over pairs of (1 - cos(emb_i, emb_j))
  vjepa_vendi: RBF-kernel Vendi (global sigma from the random set) = effective # distinct videos.
Independent of the QIP objective and of frame-averaged appearance metrics.
"""
import argparse, glob, itertools, json, os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402
from transformers import AutoVideoProcessor, VJEPA2Model  # noqa: E402


def vendi_rbf(D, sigma):
    K = np.exp(-(D ** 2) / (2 * sigma ** 2)); np.fill_diagonal(K, 1.0)
    n = K.shape[0]; ev = np.linalg.eigvalsh(K / n).clip(min=0); ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


def four_subsets(n, cap=100_000, seed=0):
    """All 4-subsets when feasible, else a seeded 100k sample (large pools)."""
    import math
    if math.comb(n, 4) <= cap:
        yield from itertools.combinations(range(n), 4)
    else:
        rng = np.random.default_rng(seed)
        for _ in range(cap):
            yield tuple(rng.choice(n, 4, replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--nframes", type=int, default=64)
    ap.add_argument("--out", default="output_helios/vjepa_diversity.json")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    proc = AutoVideoProcessor.from_pretrained(args.model)
    model = VJEPA2Model.from_pretrained(args.model, torch_dtype=torch.float32).to(device).eval()

    @torch.inference_mode()
    def embed(path):
        buf = PyVideoReader(str(path), threads=0).decode()      # [T,H,W,3] uint8
        T = buf.shape[0]
        idx = np.linspace(0, T - 1, args.nframes).round().astype(int)   # sample 64 frames
        vid = buf[idx]                                           # [64,H,W,3]
        inp = proc(list(vid), return_tensors="pt")
        key = "pixel_values_videos" if "pixel_values_videos" in inp else "pixel_values"
        out = model(**{key: inp[key].to(device)})
        emb = out.last_hidden_state.mean(1).squeeze(0)          # mean over patch tokens -> [D]
        return F.normalize(emb.float(), dim=-1)

    sets = {}
    for spec in args.set:
        name, gpat = spec.split("=", 1)
        paths = sorted(glob.glob(gpat if os.path.isabs(gpat) else str(_ROOT / gpat)))
        if len(paths) < 2:
            print(f"[skip] {name}"); continue
        E = [embed(p) for p in paths]
        n = len(paths); D = np.zeros((n, n))
        for i, j in itertools.combinations(range(n), 2):
            D[i, j] = D[j, i] = 1.0 - float((E[i] @ E[j]).item())
        sets[name] = {"n": n, "D": D}
        print(f"  {name}: {n} videos embedded")

    def off(M):
        n = M.shape[0]; return M[~np.eye(n, dtype=bool)]
    ref = sets.get("random") or next(iter(sets.values()))
    sig = float(np.median(off(ref["D"]))) or 1e-6
    print(f"[global RBF sigma] vjepa={sig:.4f}\n")

    results = {"_rbf_sigma_vjepa": round(sig, 4)}
    for name, s in sets.items():
        D, n = s["D"], s["n"]
        rec = {"n": n, "vjepa_div": round(float(np.mean(off(D))), 4),
               "vjepa_vendi": round(vendi_rbf(D, sig), 3)}
        if n > 4:
            rec["vjepa_vendi@4"] = round(float(np.mean(
                [vendi_rbf(D[np.ix_(c, c)], sig) for c in four_subsets(n)])), 3)
        results[name] = rec
        print(f"{name:<18} vjepa_div={rec['vjepa_div']:<8} vjepa_vendi={rec.get('vjepa_vendi@4', rec['vjepa_vendi'])}")

    Path(args.out if os.path.isabs(args.out) else str(_ROOT / args.out)).write_text(json.dumps(results, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
