"""Candidate-scaling experiment: select 4 from nested pools N in {8,16,32,64,128}.

Uses a precomputed descriptor npz (Eo{h}/D{h}/appD over the FULL pool, seed-sorted) and
solves the final QIP objective restricted to the first N seeds (nested subsets, so every
N sees the same candidates plus more). Selected videos are copied to <out>/selN{N}/rank*.
Solver wall-time per N is recorded to <out>/scaling_times.json.
"""
import argparse, json, shutil, sys, time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))

import numpy as np  # noqa: E402
from qip_solver import solve_qip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptors", required=True)
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--pool_sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--w_ed", type=float, default=0.5)
    ap.add_argument("--w_app", type=float, default=0.5)
    args = ap.parse_args()

    d = np.load(args.descriptors)
    Eo, Ed, App, seeds = (d[f"Eo{args.horizon}"], d[f"D{args.horizon}"], d["appD"],
                          d["seeds"].tolist())
    order = np.argsort(seeds)          # nested prefixes are defined over seed order 0..N-1
    Eo, Ed, App = Eo[order], Ed[np.ix_(order, order)], App[np.ix_(order, order)]
    seeds = [seeds[i] for i in order]
    D = args.w_ed * Ed + args.w_app * App
    vdir = Path(args.video_dir if Path(args.video_dir).is_absolute() else _ROOT / args.video_dir)
    out = Path(args.output_dir if Path(args.output_dir).is_absolute() else _ROOT / args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    times, picks = {}, {}
    for N in args.pool_sizes:
        if N > len(seeds):
            print(f"[skip] N={N} > pool {len(seeds)}"); continue
        t0 = time.perf_counter()
        idx, how = solve_qip(Eo[:N], D[:N, :N], 4, args.lam)
        dt = time.perf_counter() - t0
        sel = [seeds[i] for i in idx]
        times[f"N{N}"] = {"solver_s": round(dt, 3), "how": how}
        picks[f"N{N}"] = sel
        sub = out / f"selN{N}"; sub.mkdir(exist_ok=True)
        for r, s in enumerate(sel):
            shutil.copy2(vdir / f"seed{s}.mp4", sub / f"rank{r}_seed{s}.mp4")
        print(f"N={N:>3}: seeds {sel}  ({how}, {dt:.2f}s)")

    (out / "scaling_times.json").write_text(json.dumps(
        {"solver": times, "picks": picks, "lambda": args.lam,
         "w_ed": args.w_ed, "w_app": args.w_app, "horizon": args.horizon}, indent=2))
    print(f"wrote {out}/scaling_times.json")


if __name__ == "__main__":
    main()
