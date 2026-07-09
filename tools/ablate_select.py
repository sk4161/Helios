"""Selection ablations over an existing descriptor npz (first 32 seeds of the pool).

  gi4    — appearance-only selection: the group-inference diversity term alone
           (DINO patch distance, no motion unary/binary). Isolates our motion terms.
  rprog  — random early pruning: 32 -> 8 chosen uniformly (seeded rng), then the FULL
           objective selects 4 among the 8 at full length. Isolates informed pruning.

Outputs <out>/gi4/rank*.mp4 and <out>/rprog/rank*.mp4 + ablate.json.
"""
import argparse, json, shutil, sys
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
    ap.add_argument("--max_seeds", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--w_ed", type=float, default=0.5)
    ap.add_argument("--w_app", type=float, default=0.5)
    ap.add_argument("--rprog_survivors", type=int, default=8)
    ap.add_argument("--rng_seed", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.descriptors)
    Eo, Ed, App, seeds = (d[f"Eo{args.horizon}"], d[f"D{args.horizon}"], d["appD"],
                          d["seeds"].tolist())
    keep = [i for i, s in enumerate(seeds) if s < args.max_seeds]
    Eo, Ed, App = Eo[keep], Ed[np.ix_(keep, keep)], App[np.ix_(keep, keep)]
    seeds = [seeds[i] for i in keep]
    D = args.w_ed * Ed + args.w_app * App
    vdir = Path(args.video_dir if Path(args.video_dir).is_absolute() else _ROOT / args.video_dir)
    out = Path(args.output_dir if Path(args.output_dir).is_absolute() else _ROOT / args.output_dir)

    res = {}
    # gi4: diversity-only (DINO), no motion terms, uniform unary
    idx, how = solve_qip(np.zeros(len(seeds)), App, 4, args.lam)
    res["gi4"] = {"seeds": [seeds[i] for i in idx], "how": how}
    # rprog: random 32->8 (seeded), then full objective on the survivors
    rng = np.random.default_rng(args.rng_seed)
    surv = sorted(rng.choice(len(seeds), args.rprog_survivors, replace=False).tolist())
    idx2, how2 = solve_qip(Eo[surv], D[np.ix_(surv, surv)], 4, args.lam)
    res["rprog"] = {"seeds": [seeds[surv[i]] for i in idx2], "how": how2,
                    "random_survivors": [seeds[i] for i in surv]}

    for name, rec in res.items():
        sub = out / name; sub.mkdir(parents=True, exist_ok=True)
        for r, s in enumerate(rec["seeds"]):
            shutil.copy2(vdir / f"seed{s}.mp4", sub / f"rank{r}_seed{s}.mp4")
        print(f"{name}: seeds {rec['seeds']} ({rec['how']})")
    (out / "ablate.json").write_text(json.dumps(
        {**res, "lambda": args.lam, "w_ed": args.w_ed, "w_app": args.w_app,
         "horizon": args.horizon, "rng_seed": args.rng_seed}, indent=2))


if __name__ == "__main__":
    main()
