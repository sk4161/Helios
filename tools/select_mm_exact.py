"""EXACT MotionModes-verbatim selection by exhaustive enumeration (CPU).

Objective (all functions/constants verbatim from MotionModes combined_optical_flow_loss):
  minimize over |S|=k :
    sum_{i in S} [ 2.5 * softplus(1/(0.01 + Eo_i) - 40)                (motion_reg, thresh=40)
                 + 3.0 * softplus(1/(0.1 + mean_{j in S\\i} d_ij) - 1) ] (diff_loss)
Units: dim-normalized (Motion-I2V). Ec handled by physical camera compensation upstream;
Es dropped (their lowest-weighted term; top-2-terms design). C(64,4)=635k -> exact, no greedy.
"""
import argparse, itertools, json, shutil
from pathlib import Path
import numpy as np


def softplus(x):
    return np.logaddexp(0.0, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptors", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--video_dir", default=None, help="if set, copy the selected mp4s here")
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()
    d = np.load(args.descriptors)
    Eo, D, seeds = d[f"Eo{args.horizon}"], d[f"D{args.horizon}"], d["seeds"]
    N = len(Eo)

    L_eo = 2.5 * softplus(1.0 / (0.01 + Eo) - 40.0)                     # [N]
    combos = np.array(list(itertools.combinations(range(N), args.k)))   # [M,k]
    M, k = combos.shape
    # for each member i of S: mean distance to the other k-1 members
    Dsub = D[combos[:, :, None], combos[:, None, :]]                    # [M,k,k]
    mean_d = Dsub.sum(2) / (k - 1)                                      # [M,k]
    L_diff = 3.0 * softplus(1.0 / (0.1 + mean_d) - 1.0)                 # [M,k]
    F = L_eo[combos].sum(1) + L_diff.sum(1)                             # [M]
    best = int(np.argmin(F))
    S = combos[best]
    sel = sorted(int(seeds[i]) for i in S)
    print(f"exact optimum over {M} sets (h={args.horizon}): seeds {sel}  loss={F[best]:.4f}")
    order = np.argsort(F)[:5]
    for r, o in enumerate(order):
        print(f"  top{r+1}: {sorted(int(seeds[i]) for i in combos[o])}  loss={F[o]:.4f}")

    if args.video_dir and args.output_dir:
        out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
        for rank, i in enumerate(sorted(S, key=lambda i: -Eo[i])):
            shutil.copy(str(Path(args.video_dir) / f"seed{int(seeds[i])}.mp4"),
                        str(out / f"rank{rank}_seed{int(seeds[i])}.mp4"))
        (out / "selection.json").write_text(json.dumps(
            {"kept_seeds": sel, "loss": float(F[best]), "horizon": args.horizon,
             "objective": "MotionModes-verbatim (2.5*motion_reg + 3.0*diff_loss), exact"}, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
