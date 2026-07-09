"""Progressive version of the FINAL selection objective (pseudo: truncates full videos).

Same objective at every checkpoint (no pool-relative anything, constants fixed):
    maximize  sum(Eo) + 1.5 * sum(0.5*Ed + 0.5*DINO)
Descriptors are recomputed per checkpoint on the frame PREFIX each stage would have seen
(flow/masks computed once full-length, then sliced; DINO frames sampled within the prefix).
Solver: exact enumeration when C(n,k) is small enough (the final stage), multi-restart
greedy otherwise (intermediate stages, where exhaustive search is combinatorially infeasible).
"""
import argparse, glob, itertools, json, math, os, re, shutil, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from video_reader import PyVideoReader  # noqa: E402

sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
from select_diverse_videos import compute_flow_raft, compute_horizon_displacement, qip_greedy  # noqa: E402
from sam2_common import best_box, detect_boxes_with_gdino  # noqa: E402
import progressive_pruning as pp  # noqa: E402
from qip_solver import solve_qip  # noqa: E402
from motion_terms import (  # noqa: E402
    compensated_flow_warp, dino_frame_features, dino_patch_distance_matrix, motion_binary,
    motion_unary,
)
from diffusers.utils import load_image  # noqa: E402

SEED_RE = re.compile(r"seed(\d+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--prune_schedule", type=int, nargs="+", default=[48, 12, 4])
    ap.add_argument("--frame_counts", type=int, nargs="+", default=[33, 65, 97])
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.5)
    ap.add_argument("--w_ed", type=float, default=0.5)
    ap.add_argument("--w_app", type=float, default=0.5)
    ap.add_argument("--image_path", default="output_helios/fish_i2v_first_frame.png")
    ap.add_argument("--gdino_text", default="a fish.")
    ap.add_argument("--sam2_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--sam2_ckpt", default=str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"))
    ap.add_argument("--max_seeds", type=int, default=None,
                    help="restrict the pool to seeds < max_seeds (for extended pools)")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    vdir = Path(args.video_dir if os.path.isabs(args.video_dir) else _ROOT / args.video_dir)
    paths = sorted(glob.glob(str(vdir / "seed*.mp4")))
    seeds = [int(SEED_RE.search(Path(p).stem).group(1)) for p in paths]
    if args.max_seeds is not None:
        keep = [i for i, s in enumerate(seeds) if s < args.max_seeds]
        paths = [paths[i] for i in keep]; seeds = [seeds[i] for i in keep]
    print(f"[pool] {len(paths)} videos")

    raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
    bbox = best_box(*detect_boxes_with_gdino(load_image(args.image_path), args.gdino_text,
                                             "IDEA-Research/grounding-dino-tiny", device)[:2])
    saved, cwd = list(sys.path), os.getcwd()
    os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
    pp.patch_vos_compile_mode()
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device, vos_optimized=True)
    sys.path[:] = saved; os.chdir(cwd)
    from transformers import AutoModel
    m_dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    # full-length flow (camera-compensated) + masks + frames, computed ONCE
    flow_full, masks_full, frames_all = [], [], []
    for p in paths:
        buf = PyVideoReader(str(p), threads=0).decode()
        frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
        m = pp.sam2_track(predictor, str(p), bbox, device)
        f = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                              compute_dtype=torch.bfloat16)
        f = compensated_flow_warp(raft, frames, m, device, flow1=f)
        flow_full.append(f); masks_full.append(m); frames_all.append(frames)
    print(f"[precompute] done ({len(paths)} videos)")

    alive = list(range(len(paths)))
    survivors = {"initial": [seeds[i] for i in alive]}
    for ci, (fc, K) in enumerate(zip(args.frame_counts, args.prune_schedule)):
        # per-checkpoint descriptors on the PREFIX [:fc]
        Eo, disps, combs, feats = [], [], [], []
        for i in alive:
            f = flow_full[i][:, :fc - 1].to(device)
            m = masks_full[i][:fc].to(device)
            H, W = f.shape[-2:]
            dim = torch.tensor([W, H], dtype=f.dtype, device=device).view(2, 1, 1, 1)
            disp, vis = compute_horizon_displacement(f, args.horizon)
            fg = pp._resize_mask(pp._reduce_or(m, args.horizon), disp.shape[-2], disp.shape[-1])
            comb = fg & vis; bg = (~fg) & vis
            eo, _, _ = motion_unary(disp / dim, comb, bg)
            cidx = torch.linspace(0, fc - 1, 8).round().long().tolist()
            feats.append(dino_frame_features(frames_all[i][cidx], m_dino, device))
            Eo.append(eo); disps.append(disp); combs.append(comb)
        n = len(alive)
        Ed = np.zeros((n, n))
        for a, b in itertools.combinations(range(n), 2):
            Ed[a, b] = Ed[b, a] = motion_binary(disps[a], disps[b], combs[a] & combs[b])
        App = dino_patch_distance_matrix(feats)
        D = args.w_ed * Ed + args.w_app * App
        keep, how = solve_qip(np.array(Eo), D, K, args.lam)
        alive = [alive[i] for i in keep]
        survivors[f"after_ckpt{ci}_f{fc}"] = [seeds[i] for i in alive]
        print(f"  ckpt{ci} f{fc}: {n}->{K} ({how})  keep {[seeds[i] for i in alive]}")
        del disps
        torch.cuda.empty_cache()

    for rank, i in enumerate(alive):
        shutil.copy(paths[i], str(out_dir / f"rank{rank}_seed{seeds[i]}.mp4"))
    survivors["final"] = [seeds[i] for i in alive]
    (out_dir / "survivors.json").write_text(json.dumps(
        {**survivors, "lambda": args.lam, "w_ed": args.w_ed, "w_app": args.w_app,
         "horizon": args.horizon, "objective": "max sum(Eo)+lam*sum(w_ed*Ed+w_app*DINO)"}, indent=2))
    print(f"[final] {survivors['final']}")


if __name__ == "__main__":
    main()
