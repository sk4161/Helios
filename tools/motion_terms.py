"""MotionModes energy terms ported for SELECTION (QIP), de-guidance'd.

The MotionModes losses (MotionModes/flowgen/motion_control/motion_losses_ours.py) are written
for diffusion *guidance*: softplus, reciprocals, threshold gates, constant scales, and a
`flow*2-1` rescale (their flow is a [0,1]-encoded image). For candidate *selection* we only
need a rankable scalar, so we strip all of that and keep the raw physical quantities:

  motion_binary(disp_i, disp_j, mask)  -> raw avg_combined_diff  (Ed, larger = more diverse)
  motion_unary(disp, mask)             -> (Eo, Es)               (Eo larger = more subject
                                          motion; Es smaller = smoother)

All inputs are RAW RAFT flow / horizon-displacement in PIXEL units (NOT [0,1]) and SAM2 masks
with True == foreground (MotionModes used mask==0 as foreground; we use True==fg throughout).
Camera ego-motion is removed physically from the flow (camera_compensate) rather than penalized.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _minmax_offdiag(M: np.ndarray) -> np.ndarray:
    """Min-max normalize an NxN distance matrix using its off-diagonal range -> [0,1]."""
    n = M.shape[0]
    if n < 2:
        return M
    od = M[~np.eye(n, dtype=bool)]
    lo, hi = float(od.min()), float(od.max())
    return (M - lo) / (hi - lo) if hi > lo else np.zeros_like(M)


def hybrid_binary(motD: np.ndarray, appD: np.ndarray, w_m: float = 0.5, w_a: float = 0.5,
                  pool_minmax: bool = False) -> np.ndarray:
    """Combine subject-motion diversity and appearance diversity into one binary D.

    Default (prior-work convention): RAW weighted sum, exactly like group-inference passes raw
    binary scores to its QIP solver. Both components are naturally ~[0,1] (motD is dominated by
    the (1-cos)/2 angle term; appD is an embedding cosine distance), so fixed weights suffice and
    the scores do not depend on which candidates happen to be in the pool.
    pool_minmax=True restores the earlier pool-relative min-max (kept for comparison only).
    """
    if pool_minmax:
        return w_m * _minmax_offdiag(motD) + w_a * _minmax_offdiag(appD)
    return w_m * motD + w_a * appD


def appearance_distance_matrix(embs: torch.Tensor) -> np.ndarray:
    """embs [N, D] (L2-normalized) -> NxN appearance distance (1 - cosine)."""
    C = (embs @ embs.T).clamp(-1, 1).cpu().numpy()
    return 1.0 - C


@torch.inference_mode()
def dino_frame_features(frames_u8: torch.Tensor, dino_model, device: str,
                        size: int = 256, batch: int = 16) -> torch.Tensor:
    """uint8 [k,3,H,W] -> L2-normed DINOv2 PATCH features [k, P, C].

    Mirrors group-inference scores.py:binary_dino_pairwise_t preprocessing:
    resize 256x256, ImageNet norm, last_hidden_state[:, 1:, :] (patch tokens, CLS dropped).
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outs = []
    for s in range(0, frames_u8.shape[0], batch):
        x = frames_u8[s:s + batch].float().to(device) / 255.0
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = dino_model(pixel_values=x).last_hidden_state[:, 1:, :]     # [b, P, C]
        outs.append(F.normalize(f, dim=-1).cpu())
    return torch.cat(outs, 0)


def dino_patch_distance_matrix(feats: list) -> np.ndarray:
    """feats: list of [k, P, C] L2-normed patch features (frames index-aligned across videos).
    D[i,j] = mean over aligned frames & patch positions of (1 - cos) — the video-lifted
    version of group-inference's binary_dino_pairwise_t."""
    import itertools
    N = len(feats)
    D = np.zeros((N, N))
    for i, j in itertools.combinations(range(N), 2):
        k = min(feats[i].shape[0], feats[j].shape[0])
        cos = (feats[i][:k] * feats[j][:k]).sum(-1)                    # [k, P]
        D[i, j] = D[j, i] = float((1.0 - cos).mean())
    return D


def _fg_for_flow_frame(fg_mask: torch.Tensor, t: int, n_flow: int) -> torch.Tensor:
    """Foreground [H,W] bool for flow-pair frame t. fg_mask is [T,H,W] (T==n_flow or n_flow+1)."""
    T = fg_mask.shape[0]
    if T == n_flow + 1:          # mask on T frames, flow on T-1 pairs -> union of endpoints
        return fg_mask[t] | fg_mask[t + 1]
    return fg_mask[min(t, T - 1)]


def _resize_fg(fg_mask: torch.Tensor, H: int, W: int) -> torch.Tensor:
    if fg_mask.shape[-2:] == (H, W):
        return fg_mask
    m = F.interpolate(fg_mask.float().unsqueeze(1), size=(H, W), mode="nearest").squeeze(1)
    return m.bool()


def _fit_bg_homography(u: "np.ndarray", v: "np.ndarray", bg: "np.ndarray",
                       max_pts: int = 4000, ransac_thresh: float = 2.0):
    """Fit a RANSAC homography to background flow correspondences of ONE frame pair.

    u, v: [H,W] float flow components. bg: [H,W] bool background selector.
    Returns 3x3 H mapping frame-t coords -> frame-t+1 coords, or None if fit fails.
    """
    import cv2
    ys, xs = np.where(bg)
    if len(xs) < 50:
        return None
    step = max(1, len(xs) // max_pts)
    sx, sy = xs[::step].astype(np.float32), ys[::step].astype(np.float32)
    src = np.stack([sx, sy], 1)
    dst = np.stack([sx + u[sy.astype(int), sx.astype(int)],
                    sy + v[sy.astype(int), sx.astype(int)]], 1)
    Hm, _ = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    return Hm


@torch.inference_mode()
def camera_compensate(flow: torch.Tensor, fg_mask: torch.Tensor, model: str = "median",
                      min_bg_frac: float = 0.05, max_pts: int = 4000,
                      ransac_thresh: float = 2.0) -> torch.Tensor:
    """Remove camera ego-motion from `flow`, estimated from the BACKGROUND (¬fg) only.

    flow: [2, F, H, W] pixel-unit RAFT flow. fg_mask: [T,H,W] bool (T==F or F+1), True=fg.
    model:
      - "median":     subtract per-frame background-median translation (2-DOF). Cheap, leaves
                      rotation/zoom/shear.
      - "affine":     RANSAC partial-affine (4-DOF: rotation, uniform scale, translation) fit to
                      background flow correspondences; subtract the modeled camera flow at every
                      pixel. RANSAC rejects non-rigid background outliers (water, other fish).
      - "homography": RANSAC homography (8-DOF, also handles perspective); affine/median fallback.
    Per frame the camera model is fit on the visible background; foreground gets the same model
    subtracted, so the residual foreground motion is camera-relative (subject) motion.
    """
    _, Fn, H, W = flow.shape
    fg = _resize_fg(fg_mask.to(flow.device), H, W)
    out = flow.clone()
    if model == "median":
        for t in range(Fn):
            bg = ~_fg_for_flow_frame(fg, t, Fn)
            if bg.float().mean().item() < min_bg_frac:
                continue
            out[0, t] -= flow[0, t][bg].median()
            out[1, t] -= flow[1, t][bg].median()
        return out

    import cv2  # noqa: E402
    dev = flow.device
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    grid = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)             # [HW,2] (x,y)
    ones = np.ones((grid.shape[0], 1), np.float32)
    gridh = np.hstack([grid, ones])                                            # [HW,3]

    def _median_frame(t):
        bg = ~_fg_for_flow_frame(fg, t, Fn)
        if bg.float().mean().item() >= min_bg_frac:
            out[0, t] -= flow[0, t][bg].median(); out[1, t] -= flow[1, t][bg].median()

    for t in range(Fn):
        bg = (~_fg_for_flow_frame(fg, t, Fn)).cpu().numpy()
        if bg.mean() < min_bg_frac:
            continue
        u = flow[0, t].float().cpu().numpy(); v = flow[1, t].float().cpu().numpy()
        ys, xs = np.where(bg)
        if len(xs) < 50:
            _median_frame(t); continue
        step = max(1, len(xs) // max_pts)
        sx, sy = xs[::step].astype(np.float32), ys[::step].astype(np.float32)
        src = np.stack([sx, sy], 1)
        dst = np.stack([sx + u[sy.astype(int), sx.astype(int)], sy + v[sy.astype(int), sx.astype(int)]], 1)
        if model == "homography":
            Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
            if Hm is None:
                _median_frame(t); continue
            p = gridh @ Hm.T.astype(np.float32); pred = p[:, :2] / p[:, 2:3]
        else:  # affine (partial-affine, 4-DOF)
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh)
            if M is None:
                _median_frame(t); continue
            pred = gridh @ M.T.astype(np.float32)                              # [HW,2]
        cam = (pred - grid)                                                    # camera-induced disp
        out[0, t] -= torch.from_numpy(cam[:, 0].reshape(H, W)).to(dev)
        out[1, t] -= torch.from_numpy(cam[:, 1].reshape(H, W)).to(dev)
    return out


@torch.inference_mode()
def compensated_flow_warp(raft, frames_u8: torch.Tensor, fg_mask: torch.Tensor, device: str,
                          batch: int = 8, num_flow_updates: int = 8,
                          compute_dtype: torch.dtype = torch.bfloat16,
                          min_bg_frac: float = 0.05, max_pts: int = 4000,
                          ransac_thresh: float = 2.0,
                          flow1: torch.Tensor = None) -> torch.Tensor:
    """IDT-style camera compensation (Wang & Schmid, ICCV'13): estimate a background
    RANSAC homography per frame pair, WARP frame t+1 into frame t's coordinates, then
    RE-RUN RAFT on (frame_t, warped_{t+1}). The recomputed flow is camera-free directly,
    avoiding the linearization error of subtracting a model-predicted flow field.

    frames_u8: uint8 [T,3,H,W]. fg_mask: [T,H,W] bool (True=fg, excluded from the fit).
    Returns float32 [2, T-1, H, W] on CPU (same convention as compute_flow_raft).
    Frames whose homography fit fails fall back to median-subtracted first-pass flow.
    """
    import cv2
    from select_diverse_videos import compute_flow_raft
    T, _, H, W = frames_u8.shape
    # pass 1: raw flow, used only to build correspondences for the homography fit
    # (pass a precomputed raw flow via `flow1` to skip this RAFT pass)
    if flow1 is None:
        flow1 = compute_flow_raft(raft, frames_u8, device, batch=batch,
                                  num_flow_updates=num_flow_updates, compute_dtype=compute_dtype)
    flow1 = flow1.cpu()
    fg = _resize_fg(fg_mask.to(flow1.device), H, W)
    Fn = T - 1

    warped = frames_u8[1:].clone()                       # [T-1,3,H,W] default: unwarped
    fallback = []
    for t in range(Fn):
        bg = (~_fg_for_flow_frame(fg, t, Fn)).cpu().numpy()
        Hm = None
        if bg.mean() >= min_bg_frac:
            Hm = _fit_bg_homography(flow1[0, t].numpy(), flow1[1, t].numpy(), bg,
                                    max_pts=max_pts, ransac_thresh=ransac_thresh)
        if Hm is None:
            fallback.append(t)
            continue
        img = frames_u8[t + 1].permute(1, 2, 0).numpy()   # [H,W,3]
        # dst(p) = src(H·p): sample frame t+1 at the position p maps to under camera motion
        w = cv2.warpPerspective(img, Hm.astype(np.float64), (W, H),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        warped[t] = torch.from_numpy(w).permute(2, 0, 1)

    # pass 2: flow between each frame t and its camera-aligned successor.
    # Build an interleaved sequence [f0, w1, f1, w2, ...] and take every 2nd flow?  Simpler:
    # run RAFT directly on stacked pairs.
    a = (frames_u8[:-1].float().to(device) / 127.5) - 1.0
    b = (warped.float().to(device) / 127.5) - 1.0
    flows = []
    autocast_ctx = torch.autocast(device_type="cuda", dtype=compute_dtype) \
        if compute_dtype is not torch.float32 else torch.autocast(device_type="cpu", enabled=False)
    with autocast_ctx:
        for s in range(0, Fn, batch):
            e = min(s + batch, Fn)
            out = raft(a[s:e], b[s:e], num_flow_updates=num_flow_updates)
            fl = out[-1] if isinstance(out, (list, tuple)) else out
            flows.append(fl.float().cpu())
    flow2 = torch.cat(flows, 0).permute(1, 0, 2, 3).contiguous()   # [2,T-1,H,W]

    # fallback frames: median-subtract the first-pass flow (2-DOF)
    for t in fallback:
        bg = ~_fg_for_flow_frame(fg, t, Fn)
        if bg.float().mean().item() >= min_bg_frac:
            flow2[0, t] = flow1[0, t] - flow1[0, t][bg.cpu()].median()
            flow2[1, t] = flow1[1, t] - flow1[1, t][bg.cpu()].median()
        else:
            flow2[:, t] = flow1[:, t]
    return flow2


@torch.inference_mode()
def motion_binary(disp_i: torch.Tensor, disp_j: torch.Tensor, mask_fg: torch.Tensor,
                  alpha: float = 0.01, beta: float = 0.99, max_mag: float = 1.0,
                  eps: float = 1e-8) -> float:
    """Raw MotionModes combined_diff (pairwise_difference_loss_mag_dir, de-guidance'd).

    disp_*: [2, T, H, W] pixel-unit camera-compensated horizon displacement.
    mask_fg: [T,H,W] bool, True=fg.

    Unit convention follows Motion-I2V/MotionModes: displacements are normalized by the image
    dimensions (u/W, v/H) so magnitudes live in image-fraction units and their constants apply
    verbatim (max_mag=1.0 == their max_magnitude, zero-flow eps on encoded units).
    Returns alpha*(|mag_i-mag_j|/max_mag) + beta*((1-cos)/2), averaged over foreground, with
    zero-flow handling (both-zero -> 0, one-zero -> 1). NO softplus / reciprocal.
    """
    H, W = disp_i.shape[-2:]
    dim = torch.tensor([W, H], dtype=disp_i.dtype, device=disp_i.device).view(2, 1, 1, 1)
    disp_i = disp_i / dim                                # Motion-I2V unit: fraction of image dim
    disp_j = disp_j / dim
    mag_i = torch.sqrt(disp_i.pow(2).sum(0) + eps)       # [T,H,W]
    mag_j = torch.sqrt(disp_j.pow(2).sum(0) + eps)
    norm_mag_diff = (mag_i - mag_j).abs() / (max_mag + eps)

    ui, vi = disp_i[0] / mag_i, disp_i[1] / mag_i
    uj, vj = disp_j[0] / mag_j, disp_j[1] / mag_j
    cos = (ui * uj + vi * vj).clamp(-1.0, 1.0)
    angular = (1.0 - cos) / 2.0                           # [0,1]

    zi, zj = mag_i < eps, mag_j < eps
    angular = torch.where(zi & zj, torch.zeros_like(angular), angular)
    angular = torch.where(zi ^ zj, torch.ones_like(angular), angular)

    combined = alpha * norm_mag_diff + beta * angular     # [T,H,W]
    fg = mask_fg.to(combined.device).bool()
    if int(fg.sum()) == 0:
        return float("nan")
    return float(combined[fg].mean().item())


@torch.inference_mode()
def motion_unary(disp: torch.Tensor, mask_fg: torch.Tensor, mask_bg: torch.Tensor = None,
                 smooth_thresh: float = 0.0, eps: float = 1e-8) -> tuple[float, float, float]:
    """Raw per-video motion quality from camera-compensated horizon displacement.

    disp: [2, T, H, W]. mask_fg / mask_bg: [T,H,W] bool (True=that region).
      Eo     = mean(|disp| over fg) - mean(|disp| over bg)   (object motion RELATIVE to
               background; removes residual camera motion, = MotionModes fg_mag - bg_mag)
      Es_mag = mean(relu(Δ|disp|^2 - thresh)) over consecutive frames, fg (smaller=smoother)
      Es_dir = mean(1 / (1 + <d_t, d_{t+1}>^2)) over consecutive fg pixels with non-tiny
               magnitude — the direction-consistency term of MotionModes
               magnitude_smoothness_loss (their raw dot product, guidance scales stripped).
               In (0,1]; smaller = stronger & temporally aligned motion.
    If mask_bg is None, falls back to ~mask_fg (whole non-foreground region).
    """
    fg = mask_fg.to(disp.device).bool()
    bg = (~fg) if mask_bg is None else mask_bg.to(disp.device).bool()
    mag = torch.sqrt(disp.pow(2).sum(0) + eps)            # [T,H,W]
    if int(fg.sum()) == 0:
        return float("nan"), float("nan"), float("nan")
    fg_mag = mag[fg].mean()
    bg_mag = mag[bg].mean() if int(bg.sum()) > 0 else torch.zeros((), device=mag.device)
    Eo = float((fg_mag - bg_mag).item())                  # camera-relative object motion

    if mag.shape[0] < 2:
        return Eo, 0.0, 0.0
    fg_pair = fg[1:] & fg[:-1]
    if int(fg_pair.sum()) == 0:
        return Eo, 0.0, 0.0
    dmag = mag[1:] - mag[:-1]                             # [T-1,H,W]
    es_mag = torch.relu(dmag[fg_pair].pow(2) - smooth_thresh).mean()
    # direction consistency: raw dot of consecutive displacement vectors (MotionModes keeps the
    # unnormalized dot), only where both frames have non-negligible magnitude
    dot = (disp[:, 1:] * disp[:, :-1]).sum(0)             # [T-1,H,W]
    valid = fg_pair & (mag[1:] > 1e-4) & (mag[:-1] > 1e-4)
    if int(valid.sum()) == 0:
        return Eo, float(es_mag.item()), 0.0
    es_dir = (1.0 / (1.0 + dot[valid].pow(2))).mean()
    return Eo, float(es_mag.item()), float(es_dir.item())
