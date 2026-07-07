"""FINAL selection method: group-inference QIP with MotionModes motion terms, solved exactly.

    maximize over |S|=k :   sum_{i in S} Eo_i  +  lam * sum_{i<j in S} D_ij
    D_ij = w_ed * Ed_ij + w_app * DINO_ij

  Eo   : MotionModes object-motion unary (fg-bg mean displacement, camera-warp-compensated,
         horizon-integrated, dim-normalized units)
  Ed   : MotionModes pairwise motion-diversity (alpha 0.01 / beta 0.99, zero-flow handling)
  DINO : group-inference appearance diversity (dinov2-base patch-aligned 1-cos)
  lam  : 1.5 (group-inference default; selection is stable over lam in [0.2, 10] on our data)
  w    : 0.5/0.5 (no prior counterpart exists — both parents use a single-term binary — so even)
Exact enumeration (C(N,k) feasible for k=4, N<=~100): no greedy approximation.
Descriptors come from dump_mm_descriptors.py.
"""
import argparse, itertools, json, shutil
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptors", required=True, help="npz from dump_mm_descriptors.py")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--w_ed", type=float, default=0.5)
    ap.add_argument("--w_app", type=float, default=0.5)
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    d = np.load(args.descriptors)
    Eo, Ed, App, seeds = d[f"Eo{args.horizon}"], d[f"D{args.horizon}"], d["appD"], d["seeds"]
    N = len(Eo)
    D = args.w_ed * Ed + args.w_app * App
    combos = np.array(list(itertools.combinations(range(N), args.k)))
    F = Eo[combos].sum(1) + args.lam * np.triu(
        D[combos[:, :, None], combos[:, None, :]], 1).sum((1, 2))
    S = combos[int(np.argmax(F))]
    sel = sorted(int(seeds[i]) for i in S)
    print(f"exact optimum over {len(combos)} sets: seeds {sel}  objective={F.max():.4f}")

    if args.video_dir and args.output_dir:
        out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
        for rank, s in enumerate(sel):
            shutil.copy(str(Path(args.video_dir) / f"seed{s}.mp4"), str(out / f"rank{rank}_seed{s}.mp4"))
        (out / "selection.json").write_text(json.dumps({
            "kept_seeds": sel, "lambda": args.lam, "w_ed": args.w_ed, "w_app": args.w_app,
            "horizon": args.horizon,
            "objective": "max sum(Eo) + lam*sum(w_ed*Ed + w_app*DINO), exact"}, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
