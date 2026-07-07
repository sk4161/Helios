"""Sensitivity sweep of the selection constants — CPU-only, runs on precomputed descriptors.

Loads descriptors.npz (Eo/Es/Edir raw values, motD/appD raw matrices) dumped by
select_motion_naive.py and re-runs the QIP over a grid of (lambda, w_o/w_s, w_dir,
eo_scale, es_scale). Reports every distinct selected set and which knob flips it —
i.e., whether the reported selection depends on the weakly-justified constants.
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
from select_diverse_videos import qip_greedy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--descriptors", required=True, help="path to descriptors.npz")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = np.load(args.descriptors)
    Eo, Es, Edir, motD, appD, seeds = d["Eo"], d["Es"], d["Edir"], d["motD"], d["appD"], d["seeds"]

    # defaults and ±2x (or on/off) perturbations, one axis at a time + full grid
    GRID = {
        "lam":      [0.75, 1.5, 3.0],
        "w_o_s":    [(0.25, 0.75), (0.5, 0.5), (0.75, 0.25)],
        "w_dir":    [0.0, 0.1, 0.3],
        "eo_scale": [2.5, 5.0, 10.0],
        "es_scale": [1.25, 2.5, 5.0],
        "w_mot_app": [(0.25, 0.75), (0.5, 0.5), (0.75, 0.25)],
    }
    DEFAULT = dict(lam=1.5, w_o_s=(0.5, 0.5), w_dir=0.1, eo_scale=5.0, es_scale=2.5,
                   w_mot_app=(0.5, 0.5))

    def select(cfg):
        w_o, w_s = cfg["w_o_s"]; w_m, w_a = cfg["w_mot_app"]
        u = w_o * np.clip(Eo / cfg["eo_scale"], 0, None) \
            + w_s * np.clip(1.0 - Es / cfg["es_scale"], 0, 1) \
            + cfg["w_dir"] * (1.0 - Edir)
        D = w_m * motD + w_a * appD
        return tuple(sorted(int(seeds[i]) for i in qip_greedy(u, D, args.k, cfg["lam"])))

    base_sel = select(DEFAULT)
    print(f"default selection: {list(base_sel)}\n")

    # one-at-a-time sensitivity
    print("=== one-at-a-time (vs default) ===")
    flips = {}
    for key, values in GRID.items():
        for v in values:
            if v == DEFAULT[key]:
                continue
            cfg = dict(DEFAULT); cfg[key] = v
            sel = select(cfg)
            same = sel == base_sel
            print(f"  {key}={v}: {'SAME' if same else f'FLIP -> {list(sel)}'}")
            if not same:
                flips.setdefault(key, []).append({"value": str(v), "selection": list(sel)})

    # full grid stability
    keys = list(GRID.keys())
    combos = list(itertools.product(*[GRID[k] for k in keys]))
    sels = {}
    for combo in combos:
        cfg = dict(zip(keys, combo))
        sels.setdefault(select(cfg), []).append(cfg)
    agree = len(sels.get(base_sel, [])) / len(combos)
    print(f"\n=== full grid ({len(combos)} configs) ===")
    print(f"agree with default: {100*agree:.1f}%   distinct selections: {len(sels)}")
    for sel, cfgs in sorted(sels.items(), key=lambda kv: -len(kv[1]))[:8]:
        print(f"  {list(sel)}: {len(cfgs)} configs ({100*len(cfgs)/len(combos):.1f}%)")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "default_selection": list(base_sel), "grid_agreement": round(agree, 4),
            "n_distinct": len(sels), "one_at_a_time_flips": flips,
            "top_selections": [{"selection": list(s), "n_configs": len(c)}
                               for s, c in sorted(sels.items(), key=lambda kv: -len(kv[1]))[:8]],
        }, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
