"""Fig.3-right analog: pruning-decision fidelity along the 3 axes (temporal / stage=res+steps).

Inputs per scene: axes_final.npz (prefixes 17..97), axes_s0.npz / axes_s1.npz (prefixes 33,97).
Reference = descriptors on the FINAL full-length videos (Eo_97/Ed_97/App_97 of axes_final).
For every cheaper view V:
  unary fidelity  = Spearman( Eo_V , Eo_ref )                (per-candidate ranking)
  binary fidelity = Spearman( offdiag(D_V) , offdiag(D_ref)) (pairwise-distance ranking)
  overlap@4       = |QIP_select(V) ∩ QIP_select(ref)| / 4    (gurobi, lam=1.5, 0.5/0.5)
Aggregates mean±std across scenes and renders a two-panel figure.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
from qip_solver import solve_qip  # noqa: E402

LAM, W_ED, W_APP = 1.5, 0.5, 0.5


def D_of(z, p):
    return W_ED * z[f"Ed_{p}"] + W_APP * z[f"App_{p}"]


def fidelity(z_view, p_view, z_ref, p_ref):
    Eo_v, Eo_r = z_view[f"Eo_{p_view}"], z_ref[f"Eo_{p_ref}"]
    D_v, D_r = D_of(z_view, p_view), D_of(z_ref, p_ref)
    off = ~np.eye(len(Eo_v), dtype=bool)
    r_u = spearmanr(Eo_v, Eo_r).statistic
    r_b = spearmanr(D_v[off], D_r[off]).statistic
    S_v, _ = solve_qip(Eo_v, D_v, 4, LAM)
    S_r, _ = solve_qip(Eo_r, D_r, 4, LAM)
    ov = len(set(S_v) & set(S_r)) / 4.0
    return r_u, r_b, ov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["woman", "pigeon", "astronaut", "boy_bike",
                                                    "rally_car", "parrot", "tow_truck", "kangaroo"])
    ap.add_argument("--root", default="output_helios/mgb")
    ap.add_argument("--out_json", default="output_helios/axes_fidelity.json")
    ap.add_argument("--out_png", default="output_helios/axes_fidelity.png")
    args = ap.parse_args()

    # views: (label, file, prefix, x for temporal panel [frames], panel)
    TEMPORAL = [("final@17", "axes_final", 17), ("final@33", "axes_final", 33),
                ("final@49", "axes_final", 49), ("final@65", "axes_final", 65),
                ("final@81", "axes_final", 81), ("final@97", "axes_final", 97)]
    STAGE = [("s0@33", "axes_s0", 33), ("s1@33", "axes_s1", 33), ("x0@33", "axes_x0", 33),
             ("final@33", "axes_final", 33),
             ("s0@97", "axes_s0", 97), ("s1@97", "axes_s1", 97), ("x0@97", "axes_x0", 97),
             ("final@97", "axes_final", 97)]

    res = {}
    for label, f, p in {**{t[0]: t for t in TEMPORAL}, **{s[0]: s for s in STAGE}}.values():
        vals = []
        for sc in args.scenes:
            base = Path(args.root) / sc
            try:
                z_ref = np.load(base / "axes_final.npz")
                z_v = np.load(base / f"{f}.npz")
                vals.append(fidelity(z_v, p, z_ref, 97))
            except Exception as e:
                print(f"[skip] {sc}/{label}: {e}")
        if vals:
            a = np.array(vals)
            res[label] = {"r_unary": [round(float(a[:, 0].mean()), 3), round(float(a[:, 0].std()), 3)],
                          "r_binary": [round(float(a[:, 1].mean()), 3), round(float(a[:, 1].std()), 3)],
                          "overlap4": [round(float(a[:, 2].mean()), 3), round(float(a[:, 2].std()), 3)],
                          "n_scenes": len(vals)}
            print(f"{label:<10} r_u={res[label]['r_unary']}  r_b={res[label]['r_binary']}  "
                  f"ov@4={res[label]['overlap4']}")

    Path(args.out_json).write_text(json.dumps(res, indent=2))

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = [17, 33, 49, 65, 81, 97]
    for key, marker in [("r_unary", "o"), ("r_binary", "s"), ("overlap4", "^")]:
        m = [res[f"final@{x}"][key][0] for x in xs if f"final@{x}" in res]
        e = [res[f"final@{x}"][key][1] for x in xs if f"final@{x}" in res]
        axes[0].errorbar(xs[:len(m)], m, yerr=e, marker=marker, capsize=3, label=key)
    axes[0].set_xlabel("frames seen (final-res video prefix)"); axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Temporal axis"); axes[0].legend(); axes[0].grid(alpha=0.3)

    order = ["s0@33", "s1@33", "x0@33", "final@33", "s0@97", "s1@97", "x0@97", "final@97"]
    ticks = [o for o in order if o in res]
    xpos = np.arange(len(ticks))
    for key, marker in [("r_unary", "o"), ("r_binary", "s"), ("overlap4", "^")]:
        m = [res[t][key][0] for t in ticks]
        e = [res[t][key][1] for t in ticks]
        axes[1].errorbar(xpos, m, yerr=e, marker=marker, capsize=3, label=key)
    axes[1].set_xticks(xpos); axes[1].set_xticklabels(ticks, rotation=30)
    axes[1].set_ylim(0, 1.05); axes[1].set_title("Pyramid-stage axis (res+steps) × prefix")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    for ax in axes:
        ax.set_ylabel("fidelity vs full-signal scores")
    fig.suptitle("Pruning-decision fidelity from cheap previews (8 scenes, mean±std)")
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    print(f"wrote {args.out_png} / {args.out_json}")


if __name__ == "__main__":
    main()
