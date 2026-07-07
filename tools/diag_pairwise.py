"""Print the V-JEPA2 pairwise cosine-distance matrix of each given 4-video set.

Usage: diag_pairwise.py --set NAME=GLOB [--set ...]
Shows why mean-pairwise div and RBF-Vendi can rank sets differently (Vendi collapses
when one pair is close even if the mean distance is high).
"""
import argparse, glob, os
import numpy as np, torch, torch.nn.functional as F
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from video_reader import PyVideoReader
from transformers import AutoVideoProcessor, VJEPA2Model

ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB")
ap.add_argument("--sigma", type=float, default=0.0226, help="global RBF sigma (from random pool)")
args = ap.parse_args()

mid = "facebook/vjepa2-vitl-fpc64-256"
proc = AutoVideoProcessor.from_pretrained(mid)
model = VJEPA2Model.from_pretrained(mid, torch_dtype=torch.float32).to("cuda").eval()


@torch.inference_mode()
def emb(p):
    b = PyVideoReader(p, threads=0).decode(); T = b.shape[0]
    idx = np.linspace(0, T - 1, 64).round().astype(int)
    inp = proc(list(b[idx]), return_tensors="pt")
    o = model(pixel_values_videos=inp["pixel_values_videos"].to("cuda"))
    return F.normalize(o.last_hidden_state.mean(1).squeeze(0).float(), dim=-1)


def vendi_rbf(D, s):
    K = np.exp(-(D ** 2) / (2 * s ** 2)); np.fill_diagonal(K, 1.0)
    n = K.shape[0]; ev = np.linalg.eigvalsh(K / n).clip(min=0); ev = ev[ev > 1e-12]
    return float(np.exp(-(ev * np.log(ev)).sum()))


for spec in args.set:
    name, gpat = spec.split("=", 1)
    ps = sorted(glob.glob(gpat))
    E = torch.stack([emb(p) for p in ps])
    C = (E @ E.T).cpu().numpy(); D = 1 - C
    iu = np.triu_indices(len(ps), 1)
    print(f"\n=== {name}: {[p.split('/')[-1] for p in ps]} ===")
    print("pairwise (1-cos):", ["%.4f" % D[i, j] for i, j in zip(*iu)])
    print(f"mean={D[iu].mean():.4f}  min={D[iu].min():.4f}  max={D[iu].max():.4f}  "
          f"vendi(rbf,s={args.sigma})={vendi_rbf(D, args.sigma):.3f}")
print("\nDIAG PW DONE")
