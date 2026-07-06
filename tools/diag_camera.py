"""Compare camera-compensation models (median / affine / homography) by background residual."""
import glob, os, sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT / ".torchinductor_cache"))
import numpy as np, torch
from video_reader import PyVideoReader
sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "tools"))
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from select_diverse_videos import compute_flow_raft
from sam2_common import best_box, detect_boxes_with_gdino
import progressive_pruning as pp
from motion_terms import camera_compensate, compensated_flow_warp, _resize_fg, _fg_for_flow_frame
from diffusers.utils import load_image

device = "cuda"
paths = sorted(glob.glob(str(_ROOT / "output_helios/pp_pool64/seed*.mp4")))[:5]
raft = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2, progress=False).to(device).eval()
bbox = best_box(*detect_boxes_with_gdino(load_image("output_helios/fish_i2v_first_frame.png"),
                                         "a fish.", "IDEA-Research/grounding-dino-tiny", device)[:2])
saved, cwd = list(sys.path), os.getcwd()
os.chdir("/tmp"); sys.path[:] = [p for p in sys.path if p not in ("", str(_ROOT))]
pp.patch_vos_compile_mode()
from sam2.build_sam import build_sam2_video_predictor
predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml",
                                       str(_ROOT / "sam2/checkpoints/sam2.1_hiera_tiny.pt"),
                                       device=device, vos_optimized=True)
sys.path[:] = saved; os.chdir(cwd)


def residuals(flow, masks):
    f = _resize_fg(masks.to(flow.device), flow.shape[-2], flow.shape[-1])
    Fn = flow.shape[1]
    bg = torch.stack([~_fg_for_flow_frame(f, t, Fn) for t in range(Fn)])   # [Fn,H,W]
    fgm = torch.stack([_fg_for_flow_frame(f, t, Fn) for t in range(Fn)])
    mag = flow.pow(2).sum(0).sqrt()
    return float(mag[bg].mean()), float(mag[fgm].mean())


for p in paths:
    buf = PyVideoReader(str(p), threads=0).decode()
    frames = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()
    masks = pp.sam2_track(predictor, str(p), bbox, device)
    flow = compute_flow_raft(raft, frames, device, batch=8, num_flow_updates=8,
                             compute_dtype=torch.bfloat16).to(device)
    print(f"\n{Path(p).stem}:")
    bg0, fg0 = residuals(flow, masks)
    print(f"  raw         bg={bg0:.3f} fg={fg0:.3f}")
    for m in ["median", "affine", "homography"]:
        fc = camera_compensate(flow, masks, model=m)
        bg, fg = residuals(fc, masks)
        print(f"  {m:<11} bg={bg:.3f} fg={fg:.3f}  (bg reduced {100*(1-bg/bg0):.0f}%)")
    fw = compensated_flow_warp(raft, frames, masks, device, flow1=flow.cpu()).to(device)
    bg, fg = residuals(fw, masks)
    print(f"  {'homog-warp':<11} bg={bg:.3f} fg={fg:.3f}  (bg reduced {100*(1-bg/bg0):.0f}%)")
print("\nDIAG CAMERA DONE")
