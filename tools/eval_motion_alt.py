"""Held-out MOTION diversity evaluation with two RAFT-independent estimators.

  memfof   : multi-frame optical flow (MEMFOF) -> homography camera compensation ->
             horizon-4 displacement -> pairwise motion_binary (same functional form as the
             objective, different flow family).
  cotracker: CoTracker3 point tracks seeded on a grid in frame 0 (shared across the pool,
             same conditioning frame) -> background-median camera compensation ->
             pairwise mean trajectory L2 over subject points (no optical flow at all).

Per scene: featurize each unique video once (pool first-32 + any extra arm videos),
then report RBF-Vendi@4 per arm (random = sampled 4-subset expectation over the pool).
"""
import argparse, glob, itertools, json, os, re, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
sys.path.insert(0, str(_ROOT / "memfof"))
from video_reader import PyVideoReader  # noqa: E402
from select_diverse_videos import compute_horizon_displacement  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # noqa: E402
from motion_terms import camera_compensate, motion_binary  # noqa: E402
from eval_vjepa_diversity import vendi_rbf, four_subsets  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

SEED_RE = re.compile(r"seed(\d+)")


@torch.inference_mode()
def memfof_flow(model, frames_u8, device):
    """frames_u8 [T,3,H,W] -> forward flow [2,T-1,H,W] (sliding 3-frame window, demo-style)."""
    frames = [frames_u8[i:i + 1].float().to(device) for i in range(frames_u8.shape[0])]
    fmap_cache = [None] * 3
    window = [frames[0]]
    flows = []
    for f in frames:
        window.append(f)
        if len(window) != 3:
            continue
        out = model(torch.stack(window, dim=1), fmap_cache=fmap_cache)
        flows.append(out["flow"][-1][:, 1][0])          # [2,H,W] forward flow
        fmap_cache = out["fmap_cache"]; fmap_cache.pop(0); fmap_cache.append(None)
        window.pop(0)
    return torch.stack(flows, dim=1)                    # [2,T-1,H,W]


@torch.inference_mode()
def cotracker_tracks(model, frames_u8, grid_size, device):
    """frames_u8 [T,3,H,W] -> tracks [T,N,2] (px), vis [T,N] for a regular grid."""
    video = frames_u8.float().unsqueeze(0).to(device)   # [1,T,3,H,W]
    tracks, vis = model(video, grid_size=grid_size)     # [1,T,N,2], [1,T,N]
    return tracks[0].cpu(), vis[0].cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True, help="output_helios/mgb50/<scene>")
    ap.add_argument("--gdino_text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--grid_size", type=int, default=24)
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    SC = Path(args.scene_dir if os.path.isabs(args.scene_dir) else _ROOT / args.scene_dir)

    # ---- collect videos: pool first-32 + per-arm extras (progx0/proggen have own videos)
    pool = {int(SEED_RE.search(Path(p).stem).group(1)): p
            for p in glob.glob(str(SC / "pool/seed*.mp4"))
            if int(SEED_RE.search(Path(p).stem).group(1)) < 32}
    def arm_ranks(d):
        ps = sorted(glob.glob(str(SC / d / "rank*_seed*.mp4")))
        return [(int(SEED_RE.search(Path(p).stem).group(1)), p) for p in ps]
    arms_pool = {"naive": "naive", "prog": "prog", "gi4": "ablate/gi4",
                 "rprog": "ablate/rprog", "oneshot": "ablate/oneshot"}
    arms_own = {"progx0": "progx0", "proggen": "proggen"}
    videos = {f"p{s}": p for s, p in pool.items()}
    arm_keys = {}
    for a, d in arms_pool.items():
        arm_keys[a] = [f"p{s}" for s, _ in arm_ranks(d)]
    for a, d in arms_own.items():
        rk = arm_ranks(d)
        arm_keys[a] = [f"{a}{s}" for s, _ in rk]
        videos.update({f"{a}{s}": p for s, p in rk})
    print(f"[pool] {len(pool)} pool + {len(videos)-len(pool)} arm videos; arms: "
          + ", ".join(f"{a}:{len(v)}" for a, v in arm_keys.items()))

    # ---- models (all cached; HF_HUB_OFFLINE=1)
    from memfof.model import MEMFOF
    m_flow = MEMFOF.from_pretrained("egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH").eval().to(device)
    from huggingface_hub import hf_hub_download
    from cotracker.predictor import CoTrackerPredictor
    m_trk = CoTrackerPredictor(checkpoint=hf_hub_download("facebook/cotracker3", "scaled_offline.pth")).to(device)
    ref = load_image(str(SC / "first.png"))
    bbox = best_box(*detect_boxes_with_gdino(ref, args.gdino_text,
                                             "IDEA-Research/grounding-dino-tiny", device)[:2])
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)

    # ---- featurize each unique video once
    disps, combs, trajs = {}, {}, {}
    fg_grid = None
    for key, path in videos.items():
        buf = PyVideoReader(str(path), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
        T, _, H, W = frames.shape
        mask = pp.sam2_track(predictor, str(path), bbox, device)          # [T,H,W] bool
        # --- memfof branch
        fl = memfof_flow(m_flow, frames, device)
        fl = camera_compensate(fl, mask, model="homography")
        disp, vis = compute_horizon_displacement(fl.to(device), args.horizon)
        fg = pp._resize_mask(pp._reduce_or(mask.to(device), args.horizon),
                             disp.shape[-2], disp.shape[-1])
        disps[key] = disp / torch.tensor([W, H], dtype=disp.dtype, device=device).view(2, 1, 1, 1)
        combs[key] = fg & vis
        # --- cotracker branch (grid shared per scene: same conditioning frame 0)
        tr, vi = cotracker_tracks(m_trk, frames, args.grid_size, device)  # [T,N,2],[T,N]
        if fg_grid is None:
            pts0 = tr[0].round().long()                                   # [N,2] (x,y)
            m0 = mask[0]
            fg_grid = m0[pts0[:, 1].clamp(0, H - 1), pts0[:, 0].clamp(0, W - 1)].numpy()
            print(f"[grid] {int(fg_grid.sum())}/{len(fg_grid)} points on subject")
        d = tr - tr[0:1]                                                  # displacement from t0
        cam = d[:, ~torch.from_numpy(fg_grid), :].median(dim=1, keepdim=True).values
        d_fg = (d[:, torch.from_numpy(fg_grid), :] - cam) / torch.tensor([W, H]).float()
        trajs[key] = d_fg                                                 # [T,Nfg,2]
        del fl, tr
        torch.cuda.empty_cache()
    print("[featurize] done")

    # ---- pairwise distances over the union of needed keys
    keys = sorted(videos)
    kidx = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    D_f, D_t = np.zeros((n, n)), np.zeros((n, n))
    for a, b in itertools.combinations(range(n), 2):
        ka, kb = keys[a], keys[b]
        # displacement-field L2 (same functional space as the tracker distance): the
        # objective's mag/dir form saturates on subtract-compensated flow residuals
        m = combs[ka] & combs[kb]                           # [F,h,w]
        if m.any():
            diff = (disps[ka] - disps[kb]).norm(dim=0)      # [F,h,w]
            D_f[a, b] = D_f[b, a] = float(diff[m].mean())
        D_t[a, b] = D_t[b, a] = float((trajs[ka] - trajs[kb]).norm(dim=-1).mean())
    pool_idx = [kidx[f"p{s}"] for s in sorted(pool)]

    out = {}
    for name, D in [("memfof", D_f), ("cotracker", D_t)]:
        Dp = D[np.ix_(pool_idx, pool_idx)]
        off = ~np.eye(len(pool_idx), dtype=bool)
        sig = float(np.median(Dp[off])) or 1e-6
        rec = {"_sigma": round(sig, 5),
               "random": round(float(np.mean([vendi_rbf(Dp[np.ix_(c, c)], sig)
                                              for c in four_subsets(len(pool_idx))])), 3)}
        for a, ks in arm_keys.items():
            if len(ks) != 4:
                continue
            idx = [kidx[k] for k in ks]
            rec[a] = round(vendi_rbf(D[np.ix_(idx, idx)], sig), 3)
        out[name] = rec
        print(name, rec)
    Path(args.out if os.path.isabs(args.out) else _ROOT / args.out).write_text(json.dumps(out, indent=2))
    print("[done] wrote", args.out)


if __name__ == "__main__":
    main()
