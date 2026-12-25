"""Unified robust boundary recovery for eroded, shadowed, overlapping, and low-texture fragments.

Addresses four classical irregular-fragment failure modes without ML or ground truth:
1. Severe uniform/non-uniform boundary erosion via signed morphological offset shells
   and exact discrete lock-and-key contact alignment.
2. Illumination shadows, rim darkening, and mild blur via masked Retinex/chrominance
   normalization and harmonic Dirichlet boundary field outpainting.
3. Low-texture / repetitive regions via contrast-aware Bayesian seam likelihood,
   3-cycle and 4-cycle SE(2) loop synchronization, and multi-neighbor pocket completion.
4. Mild segmentation/seam overlap via negative signed offsets and two-tier core/rim
   collision checking.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from shardelix.reconstruction.common import Fragment
try:
    from shardelix.reconstruction.irregular.scan import _merge, _overlap, _shape, rotation
except ImportError:  # Compatibility with pre-V14.0.1 module layout
    from shardelix.reconstruction.scan import _merge, _overlap, _shape, rotation


_SQ3 = np.ones((3, 3), dtype=bool)
_CROSS3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class _PieceField:
    index: int
    origin: np.ndarray          # (2,) [x0, y0] tight crop offset in original Fragment
    mask: np.ndarray            # (H, W) bool padded mask
    pad: int
    d_in: np.ndarray            # interior Euclidean distance
    d_out: np.ndarray           # exterior Euclidean distance
    rgb_ext: np.ndarray         # (H, W, 3) float32 harmonically extrapolated RGB
    inv_ext: np.ndarray         # (H, W, 3) float32 shadow-invariant Retinex + chrominance
    pts_crop: np.ndarray        # (M, 2) contour points in padded crop coords
    tan_crop: np.ndarray        # (M, 2) unit tangent
    inw_crop: np.ndarray        # (M, 2) unit inward normal
    outer_frame: np.ndarray     # (M,) bool True on dead-flat outer photograph frame borders
    tree_crop: cKDTree
    step: float


def _morph_offset(mask: np.ndarray, kernel_kind: str, r: int) -> np.ndarray:
    """Signed morphological offset operator B_{K, r}(mask) for r in [-4, +10]."""
    if r == 0:
        return mask
    if r > 0:
        if kernel_kind == "sq":
            return ndi.binary_dilation(mask, structure=_SQ3, iterations=r)
        if kernel_kind == "edt":
            return ndi.distance_transform_edt(~mask) <= float(r)
        cur = mask
        for step in range(r):
            cur = ndi.binary_dilation(cur, structure=_SQ3 if step % 2 == 0 else _CROSS3, iterations=1)
        return cur
    ar = -r
    if kernel_kind == "sq":
        out = ndi.binary_erosion(mask, structure=_SQ3, iterations=ar)
    elif kernel_kind == "edt":
        out = ndi.distance_transform_edt(mask) > float(ar)
    else:
        cur = mask
        for step in range(ar):
            cur = ndi.binary_erosion(cur, structure=_SQ3 if step % 2 == 0 else _CROSS3, iterations=1)
        out = cur
    return out if np.count_nonzero(out) >= 16 else mask


def _expected_gap(normals: np.ndarray, kernel_kind: str, r: int) -> np.ndarray:
    """Expected perpendicular signed gap along unit normal (nx, ny) under signed offset r."""
    if r == 0:
        return np.zeros(len(normals), dtype=np.float32)
    ax = np.abs(normals[:, 0])
    ay = np.abs(normals[:, 1])
    if kernel_kind == "sq":
        return (2.0 * float(r)) * (ax + ay)
    if kernel_kind == "oct":
        return float(r) * (1.0 + ax + ay)
    return np.full(len(normals), 2.0 * float(r), dtype=np.float32)


def _prepare_piece_field(
    index: int,
    piece: Fragment,
    shape_obj,
    pad: int,
    *,
    use_shadow_norm: bool = True,
    use_continuation: bool = True,
) -> _PieceField:
    raw_mask = piece.mask
    ys, xs = np.nonzero(raw_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    origin = np.array([float(x0), float(y0)], dtype=np.float64)

    crop_mask = np.pad(raw_mask[y0:y1, x0:x1], pad, mode="constant", constant_values=False)
    crop_rgb = np.pad(
        piece.rgba[y0:y1, x0:x1, :3].astype(np.float32),
        ((pad, pad), (pad, pad), (0, 0)),
        mode="constant",
        constant_values=0.0,
    )

    d_in = ndi.distance_transform_edt(crop_mask).astype(np.float32)
    d_out, nearest = ndi.distance_transform_edt(~crop_mask, return_indices=True)
    d_out = d_out.astype(np.float32)

    rgb_work = crop_rgb.copy()
    if use_shadow_norm:
        # Compensate systematic rim darkening/fraying along torn or shadowed cuts.
        lum = 0.299 * rgb_work[..., 0] + 0.587 * rgb_work[..., 1] + 0.114 * rgb_work[..., 2]
        rim_zone = (d_in > 0) & (d_in <= 2.5)
        ref_zone = (d_in >= 3.0) & (d_in <= 8.5)
        if np.count_nonzero(rim_zone) >= 12 and np.count_nonzero(ref_zone) >= 12:
            rim_num = ndi.gaussian_filter(lum * rim_zone, 5.0)
            rim_den = ndi.gaussian_filter(rim_zone.astype(np.float32), 5.0)
            ref_num = ndi.gaussian_filter(lum * ref_zone, 5.0)
            ref_den = ndi.gaussian_filter(ref_zone.astype(np.float32), 5.0)
            valid = (rim_den > 0.06) & (ref_den > 0.06)
            gain = np.ones_like(lum)
            ratio = (ref_num[valid] / ref_den[valid]) / np.maximum(rim_num[valid] / rim_den[valid], 10.0)
            gain[valid] = np.clip(ratio, 0.88, 1.32)
            blend = np.clip((3.0 - d_in) / 2.5, 0.0, 1.0) * crop_mask
            rgb_work = np.clip(rgb_work * (1.0 + blend * (gain - 1.0))[..., None], 0.0, 255.0)

    clamped = rgb_work[nearest[0], nearest[1]].copy()

    if use_continuation:
        # Masked interior smoothing + gentle normal slope + Dirichlet harmonic Laplace diffusion
        w_mask = ndi.gaussian_filter(crop_mask.astype(np.float32), 1.8)
        smooth_in = np.zeros_like(rgb_work)
        for c in range(3):
            num = ndi.gaussian_filter(rgb_work[..., c] * crop_mask, 1.8)
            smooth_in[..., c] = np.where(w_mask > 1e-3, num / np.maximum(w_mask, 1e-3), clamped[..., c])

        # Gentle damped radial trend between depth 5.5px and depth 1.5px
        core_deep = d_in >= 4.5
        core_near = d_in >= 1.5
        if np.count_nonzero(core_deep) >= 16 and np.count_nonzero(core_near) >= 16:
            _, idx_deep = ndi.distance_transform_edt(~core_deep, return_indices=True)
            _, idx_near = ndi.distance_transform_edt(~core_near, return_indices=True)
            c_deep = smooth_in[idx_deep[0], idx_deep[1]]
            c_near = smooth_in[idx_near[0], idx_near[1]]
            slope = np.clip((c_near - c_deep) / 3.5, -3.0, 3.0)
            eff_d = 5.0 * (1.0 - np.exp(-d_out / 5.0))
            ext = np.clip(c_near + slope * eff_d[..., None], 0.0, 255.0)
        else:
            ext = smooth_in.copy()

        ext[crop_mask] = rgb_work[crop_mask]
        band = (~crop_mask) & (d_out <= pad)
        for _ in range(12):
            avg = 0.25 * (
                np.roll(ext, 1, axis=0)
                + np.roll(ext, -1, axis=0)
                + np.roll(ext, 1, axis=1)
                + np.roll(ext, -1, axis=1)
            )
            ext[band] = avg[band]
        rgb_ext = np.clip(ext, 0.0, 255.0).astype(np.float32)
    else:
        # Naive constant rim pixel copy without smooth interior/harmonic continuation
        rgb_ext = clamped.astype(np.float32)
        rgb_ext[crop_mask] = rgb_work[crop_mask]

    lum_ext = 0.299 * rgb_ext[..., 0] + 0.587 * rgb_ext[..., 1] + 0.114 * rgb_ext[..., 2]
    if use_shadow_norm:
        log_l = np.log(lum_ext + 10.0)
        low_l = ndi.gaussian_filter(log_l, 18.0)
        retinex = (log_l - low_l) * 95.0
        denom = lum_ext + 25.0
        c1 = (rgb_ext[..., 0] - rgb_ext[..., 1]) / denom * 90.0
        c2 = (0.5 * (rgb_ext[..., 0] + rgb_ext[..., 1]) - rgb_ext[..., 2]) / denom * 90.0
        inv_ext = np.stack([retinex, c1, c2], axis=-1).astype(np.float32)
    else:
        inv_ext = rgb_ext.copy()

    pts_crop = shape_obj.points - origin + float(pad)
    tan_crop = shape_obj.tangent
    inw_crop = np.column_stack([-tan_crop[:, 1], tan_crop[:, 0]])

    # Detect dead-flat outer photograph frame borders on mixed-boundary pieces (1 or 2 flat sides + curved cuts).
    # Nothing can ever glue onto the outside frame edge of the source photograph!
    tight_m = raw_mask[y0:y1, x0:x1]
    hc, wc = tight_m.shape
    flat_left = hc >= 20 and (np.count_nonzero(tight_m[:, 0]) / float(hc)) >= 0.52
    flat_right = hc >= 20 and (np.count_nonzero(tight_m[:, -1]) / float(hc)) >= 0.52
    flat_top = wc >= 20 and (np.count_nonzero(tight_m[0, :]) / float(wc)) >= 0.52
    flat_bot = wc >= 20 and (np.count_nonzero(tight_m[-1, :]) / float(wc)) >= 0.52
    n_flat = int(flat_left) + int(flat_right) + int(flat_top) + int(flat_bot)

    outer_frame = np.zeros(len(pts_crop), dtype=bool)
    if 1 <= n_flat <= 2:
        out_n = -inw_crop
        px = pts_crop[:, 0] - float(pad)
        py = pts_crop[:, 1] - float(pad)
        if flat_left:
            outer_frame |= (px <= 2.5) & (out_n[:, 0] < -0.90)
        if flat_right:
            outer_frame |= (px >= float(wc - 1) - 2.5) & (out_n[:, 0] > 0.90)
        if flat_top:
            outer_frame |= (py <= 2.5) & (out_n[:, 1] < -0.90)
        if flat_bot:
            outer_frame |= (py >= float(hc - 1) - 2.5) & (out_n[:, 1] > 0.90)

    return _PieceField(
        index=index,
        origin=origin,
        mask=crop_mask,
        pad=pad,
        d_in=d_in,
        d_out=d_out,
        rgb_ext=rgb_ext,
        inv_ext=inv_ext,
        pts_crop=pts_crop,
        tan_crop=tan_crop,
        inw_crop=inw_crop,
        outer_frame=outer_frame,
        tree_crop=cKDTree(pts_crop),
        step=shape_obj.step,
    )


def _shell_normals(mask: np.ndarray, kernel_kind: str, r: int):
    """Compute thin boundary shell, outward unit normal field, and collision core."""
    dil = _morph_offset(mask, kernel_kind, r)
    core = _morph_offset(mask, kernel_kind, r - 1)
    outer = _morph_offset(mask, kernel_kind, r + 1)
    shell = outer & ~core
    smooth = ndi.gaussian_filter(dil.astype(np.float32), 0.9)
    gy, gx = np.gradient(smooth)
    nrm = np.hypot(gx, gy) + 1e-6
    ring_px = float(np.count_nonzero(dil & ~core)) if r != 0 else float(np.count_nonzero(outer & ~dil))
    thickness = max(1.0, float(np.count_nonzero(shell)) / max(1.0, ring_px))
    scale = (1.0 / max(1.0, thickness * 0.5)) * shell.astype(np.float32)
    nx = (-gx / nrm) * scale
    ny = (-gy / nrm) * scale
    # Strict interior core (1px inside dilated mask) prevents overlapping placements
    strict_core = core.astype(np.float32)
    return nx.astype(np.float32), ny.astype(np.float32), strict_core, dil


def _propose_regime_fft(
    fields: list[_PieceField],
    kernel_kind: str,
    r: int,
    *,
    top_k_per_pair: int = 3,
    downsample: int = 1,
):
    """Vectorized batched 2D RFFT opposing-normal shell correlation across piece pairs."""
    shells = [_shell_normals(f.mask, kernel_kind, r) for f in fields]
    if downsample > 1:
        shells_ds = [
            (nx[::downsample, ::downsample], ny[::downsample, ::downsample], cr[::downsample, ::downsample])
            for nx, ny, cr, _ in shells
        ]
    else:
        shells_ds = [(nx, ny, cr) for nx, ny, cr, _ in shells]

    max_h = max(s[0].shape[0] for s in shells_ds)
    max_w = max(s[0].shape[1] for s in shells_ds)
    fh = next_fast_len(2 * max_h - 1)
    fw = next_fast_len(2 * max_w - 1)

    fnx = np.stack([rfft2(s[0], s=(fh, fw)) for s in shells_ds], axis=0)
    fny = np.stack([rfft2(s[1], s=(fh, fw)) for s in shells_ds], axis=0)
    fcr = np.stack([rfft2(s[2], s=(fh, fw)) for s in shells_ds], axis=0)

    n = len(fields)
    proposals = []
    peak_scores = []
    max_ov = 3.0 / (downsample * downsample)
    min_val = 6.0 / downsample

    for i in range(n - 1):
        hi, wi = shells_ds[i][0].shape
        # Batch all j > i simultaneously in one vectorized irfft2 call!
        js = np.arange(i + 1, n)
        spec_corr = -(fnx[i:i+1] * np.conj(fnx[js]) + fny[i:i+1] * np.conj(fny[js]))
        corr_batch = irfft2(spec_corr, s=(fh, fw))
        ov_batch = irfft2(fcr[i:i+1] * np.conj(fcr[js]), s=(fh, fw))

        for b_idx, j in enumerate(js):
            j = int(j)
            hj, wj = shells_ds[j][0].shape
            corr = corr_batch[b_idx]
            ov = ov_batch[b_idx]

            if top_k_per_pair <= 0:
                # Fast vectorized probe without copying 2D quadrant slices when only scoring regime
                valid_mask = ov <= max_ov
                if not np.any(valid_mask):
                    continue
                best_val = float(np.max(corr, where=valid_mask, initial=-1e9))
                if best_val <= min_val:
                    continue
                pos_sum = float(np.sum(corr, where=valid_mask & (corr > 1.0), initial=0.0))
                pos_cnt = int(np.count_nonzero(valid_mask & (corr > 1.0)))
                mean_pos = pos_sum / max(1, pos_cnt)
                sharpness = best_val * math.sqrt(max(1.0, best_val / max(1.0, mean_pos * 1.8)))
                peak_scores.append(sharpness)
                continue

            cy = np.r_[corr[fh - (hj - 1):fh, :], corr[:hi, :]]
            full_corr = np.c_[cy[:, fw - (wj - 1):fw], cy[:, :wi]]
            oy = np.r_[ov[fh - (hj - 1):fh, :], ov[:hi, :]]
            full_ov = np.c_[oy[:, fw - (wj - 1):fw], oy[:, :wi]]

            masked = np.where(full_ov <= max_ov, full_corr, -1e9)
            best_val = float(masked.max())
            if best_val <= min_val:
                continue

            pos_vals = masked[masked > 1.0]
            if len(pos_vals) > 16:
                denom = float(pos_vals.mean() + 1.3 * pos_vals.std())
            else:
                denom = 1.0
            sharpness = best_val * math.sqrt(max(1.0, best_val / max(1.0, denom)))
            peak_scores.append(sharpness)

            thresh = max(min_val, best_val * 0.45)
            cand_idx = np.flatnonzero(masked.ravel() >= thresh)
            if not len(cand_idx):
                continue
            cand_vals = masked.ravel()[cand_idx]
            if len(cand_idx) > 36:
                part = np.argpartition(cand_vals, -36)[-36:]
                cand_idx = cand_idx[part]
                cand_vals = cand_vals[part]
            top_idx = cand_idx[np.argsort(-cand_vals)]
            chosen = []
            min_sep2 = max(4.0, (6.0 / downsample) ** 2)
            w_full = full_corr.shape[1]
            for idx in top_idx:
                val = float(masked.ravel()[idx])
                py, px = divmod(int(idx), w_full)
                if any((px - qx) ** 2 + (py - qy) ** 2 < min_sep2 for qx, qy, _ in chosen):
                    continue
                chosen.append((px, py, val))
                dx = (px - (wj - 1)) * downsample
                dy = (py - (hj - 1)) * downsample
                proposals.append((i, j, int(round(dx)), int(round(dy)), val, kernel_kind, r))
                if len(chosen) >= top_k_per_pair:
                    break

    peak_scores.sort(reverse=True)
    top_m = max(1, n - 1)
    regime_score = float(np.mean(peak_scores[:top_m])) if peak_scores else 0.0
    return proposals, regime_score, [s[3] for s in shells], [s[2] > 0.5 for s in shells]


def _sample_field(arr: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of (H, W, C) or (H, W) array at (N, 2) [x, y] coordinates."""
    h, w = arr.shape[:2]
    x = np.clip(xy[:, 0], 0.0, w - 1.001)
    y = np.clip(xy[:, 1], 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)
    if arr.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    return (
        (1.0 - wy) * ((1.0 - wx) * arr[y0, x0] + wx * arr[y0, x1])
        + wy * ((1.0 - wx) * arr[y1, x0] + wx * arr[y1, x1])
    )


def _longest_seam_run(good: np.ndarray) -> np.ndarray:
    n = len(good)
    if not n or not np.any(good):
        return np.empty(0, dtype=np.int32)
    if np.all(good):
        return np.arange(n, dtype=np.int32)
    bridged = good | (np.roll(good, 1) & np.roll(good, -1))
    doubled = np.r_[bridged, bridged]
    br = np.flatnonzero(np.r_[True, doubled[1:] != doubled[:-1], True])
    start, length = max(
        ((int(l), min(n, int(r - l))) for l, r in zip(br[:-1], br[1:]) if doubled[l]),
        key=lambda q: q[1],
        default=(0, 0),
    )
    run = (start + np.arange(length, dtype=np.int32)) % n
    return run[good[run]]


def _exact_dilated_contact(
    dil_a: np.ndarray,
    dil_b: np.ndarray,
    dx: int,
    dy: int,
    *,
    core_a: np.ndarray | None = None,
    core_b: np.ndarray | None = None,
    r: int = 0,
):
    """Exact raster 4-neighbor boundary contact and overlap on reconstructed masks at shift (dx, dy)."""
    ha, wa = dil_a.shape
    hb, wb = dil_b.shape
    best = None
    # Search 3x3 integer neighborhood around FFT peak to lock exact 0.00px raster alignment.
    # For r < 0 (overlap peeling = morphological closing), narrow concave wave troughs fill slightly,
    # so enforce strict collision on the 1px-deeper core (r - 1) while scoring contact on dil (r).
    for oy in (0, -1, 1):
        for ox in (0, -1, 1):
            sx, sy = dx + ox, dy + oy
            x0 = max(0, sx)
            y0 = max(0, sy)
            x1 = min(wa, sx + wb)
            y1 = min(ha, sy + hb)
            if x1 <= x0 or y1 <= y0:
                continue
            ov = int(np.count_nonzero(dil_a[y0:y1, x0:x1] & dil_b[y0 - sy:y1 - sy, x0 - sx:x1 - sx]))
            if r >= 0:
                if ov > 6:
                    continue
                ov_pen = 3.0 * ov
            else:
                if core_a is not None and core_b is not None:
                    cov = int(np.count_nonzero(core_a[y0:y1, x0:x1] & core_b[y0 - sy:y1 - sy, x0 - sx:x1 - sx]))
                    if cov > 6:
                        continue
                else:
                    cov = 0
                if ov > 48:
                    continue
                ov_pen = 0.45 * ov + 3.0 * cov
            contact = 0
            for cdx, cdy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cx0 = max(0, sx + cdx)
                cy0 = max(0, sy + cdy)
                cx1 = min(wa, sx + cdx + wb)
                cy1 = min(ha, sy + cdy + hb)
                if cx1 > cx0 and cy1 > cy0:
                    contact += int(
                        np.count_nonzero(
                            dil_a[cy0:cy1, cx0:cx1] & dil_b[cy0 - sy - cdy:cy1 - sy - cdy, cx0 - sx - cdx:cx1 - sx - cdx]
                        )
                    )
            val = float(contact) - ov_pen - (0.0 if (ox == 0 and oy == 0) else 1.0)
            if best is None or val > best[0]:
                best = (val, contact, ov, sx, sy)
    return best


def _verify_and_refine_seam(
    fa: _PieceField,
    fb: _PieceField,
    sa,
    sb,
    dil_a: np.ndarray,
    dil_b: np.ndarray,
    dx: int,
    dy: int,
    fft_peak: float,
    kernel_kind: str,
    r: int,
    *,
    core_a: np.ndarray | None = None,
    core_b: np.ndarray | None = None,
    use_shadow_norm: bool = True,
):
    """Verify seam geometry + extrapolated photometry while preserving exact raster translation."""
    raster_fit = _exact_dilated_contact(dil_a, dil_b, dx, dy, core_a=core_a, core_b=core_b, r=r)
    if raster_fit is not None and raster_fit[1] >= 8:
        _, raster_contact, raster_ov, sx, sy = raster_fit
        shift = np.array([float(sx), float(sy)], dtype=np.float64)
    else:
        raster_contact, raster_ov = 0, 0
        shift = np.array([float(dx), float(dy)], dtype=np.float64)

    pb = fb.pts_crop + shift
    dist, idx = fa.tree_crop.query(pb)
    opposed = -np.sum(fa.tan_crop[idx] * fb.tan_crop, axis=1)
    out_a = -fa.inw_crop[idx]
    g_norm = np.sum(out_a * (pb - fa.pts_crop[idx]), axis=1)
    g_exp = _expected_gap(out_a, kernel_kind, r)
    res = g_norm - g_exp

    tol_band = max(3.8, abs(r) * 0.75 + 2.5)
    good = (opposed > 0.50) & (np.abs(res) <= tol_band) & (dist <= max(5.0, 2.8 * abs(r) + 5.0))
    run = _longest_seam_run(good)
    length = float(len(run) * fb.step)
    min_perim = min(len(fa.pts_crop) * fa.step, len(fb.pts_crop) * fb.step)
    if length < max(14.0, min_perim * 0.075):
        return None
    ia = idx[run]
    if len(np.unique(ia)) * fa.step < length * 0.50:
        return None
    # Reject physically impossible matches gluing onto an outer photograph frame border!
    if float(np.mean(fa.outer_frame[ia])) > 0.40 or float(np.mean(fb.outer_frame[run])) > 0.40:
        return None

    R = np.eye(2, dtype=np.float64)
    t_orig = fa.origin + shift - fb.origin
    ov = _overlap(sa, sb, R, t_orig)
    max_allowed_ov = 0.032 if r >= 0 else min(0.085, 0.032 + 0.018 * abs(r))
    if ov > max_allowed_ov:
        return None

    res_run = res[run]
    gap_bias = float(np.median(res_run))
    gap_mad = float(np.median(np.abs(res_run - gap_bias)))
    if abs(gap_bias) > max(2.8, 0.45 * max(1, abs(r)) + 1.5) or gap_mad > max(2.5, 0.35 * max(1, abs(r)) + 1.2):
        return None

    # Sample harmonically extrapolated fields along mid-seam curve
    mid_a = 0.5 * (fa.pts_crop[ia] + pb[run])
    mid_b = mid_a - shift
    ca = _sample_field(fa.rgb_ext, mid_a)
    cb = _sample_field(fb.rgb_ext, mid_b)
    raw_diff = float(np.mean(np.minimum(np.mean(np.abs(ca - cb), axis=1), 65.0)))

    if use_shadow_norm:
        ia_inv = _sample_field(fa.inv_ext, mid_a)
        ib_inv = _sample_field(fb.inv_ext, mid_b)
        inv_diff = float(np.mean(np.minimum(np.mean(np.abs(ia_inv - ib_inv), axis=1), 65.0)))
        mean_a = np.mean(ca, axis=0, keepdims=True)
        mean_b = np.mean(cb, axis=0, keepdims=True)
        gain = np.clip((mean_a + 20.0) / (mean_b + 20.0), 0.74, 1.35)
        cb_adj = np.clip(cb * gain, 0.0, 255.0)
        adj_diff = float(np.mean(np.minimum(np.mean(np.abs(ca - cb_adj), axis=1), 65.0)))
        color_err = min(raw_diff, 0.55 * adj_diff + 0.45 * inv_diff + 1.5)
    else:
        color_err = raw_diff

    if color_err > 38.0:
        return None

    da = ca - np.mean(ca, axis=0, keepdims=True)
    db = cb - np.mean(cb, axis=0, keepdims=True)
    std_a = float(np.sqrt(np.mean(da * da)))
    std_b = float(np.sqrt(np.mean(db * db)))
    min_tex = min(std_a, std_b)
    corr = float(np.sum(da * db) / max(1.0, float(np.linalg.norm(da) * np.linalg.norm(db))))

    tex_ratio_err = abs(std_a - std_b) / max(8.0, 0.5 * (std_a + std_b))
    tex_weight = min(1.0, min_tex / 14.0)
    corr_term = tex_weight * (0.48 * corr) - 0.30 * tex_ratio_err

    # Curvature / outer-border guard:
    # Dead-straight axis-aligned edges (bend < 0.85 px) are almost always outer frame borders
    # of the source photograph, NOT interior wavy/torn cuts! Strongly penalize straight-border gluing.
    # Dead-straight axis-aligned edges (bend < 0.28 px) are outer frame borders of the source
    # photograph, whereas gently curved interior wavy cuts have bend >= 0.45 px.
    arc = fb.pts_crop[run]
    chord = arc[-1] - arc[0]
    chord_len = max(float(np.linalg.norm(chord)), 1e-6)
    perp = (arc - arc[0]) @ np.array([-chord[1], chord[0]]) / chord_len
    bend = float(np.sqrt(np.mean(perp * perp)))
    is_axis_straight = bend < 0.28 and (abs(chord[0]) < 1.5 or abs(chord[1]) < 1.5)
    if is_axis_straight:
        shape_factor = 0.12
    else:
        shape_factor = 0.55 + 0.65 * min(1.25, bend / 4.5)

    geom_fit = math.exp(-0.30 * abs(gap_bias) - 0.55 * gap_mad - 8.0 * ov)
    photo_fit = math.exp(-color_err / 20.0 + corr_term)
    opp_mean = float(np.mean(opposed[run]))
    eff_r_ov = 0.0 if r < 0 else float(raster_ov)
    contact_term = length + 0.35 * raster_contact + 0.20 * fft_peak - 2.0 * eff_r_ov
    score = max(0.1, contact_term) * shape_factor * geom_fit * photo_fit * (opp_mean ** 1.2)

    if score < 2.5:
        return None

    info = {
        "source": f"signed-offset-{kernel_kind}-r{r}",
        "offset_kernel": kernel_kind,
        "offset_radius_px": int(r),
        "contact_length": length,
        "raster_contact_px": int(raster_contact),
        "gap_bias_px": gap_bias,
        "gap_mad_px": gap_mad,
        "color_difference": color_err,
        "raw_color_difference": raw_diff,
        "profile_correlation": corr,
        "texture_min": min_tex,
        "seam_bend_rms": bend,
        "is_outer_straight": bool(is_axis_straight),
        "interior_overlap": float(ov),
        "arc_a": int(ia[len(ia) // 2]),
        "arc_b": int(run[len(run) // 2]),
        "arc_fraction_a": float(length / max(1.0, len(fa.pts_crop) * fa.step)),
        "arc_fraction_b": float(length / max(1.0, len(fb.pts_crop) * fb.step)),
    }
    return float(score), R, t_orig, info


def _dilated_collision(fa: _PieceField, fb: _PieceField, dil_masks: list[np.ndarray], R: np.ndarray, t_orig: np.ndarray) -> float:
    """Check overlap fraction on reconstructed (dilated) core masks in original Fragment coords."""
    if np.linalg.norm(R - np.eye(2)) > 1e-3:
        return 0.0
    ma = dil_masks[fa.index]
    mb = dil_masks[fb.index]
    # t_orig = fa.origin + shift - fb.origin => shift = t_orig - fa.origin + fb.origin
    sx = int(round(float(t_orig[0] - fa.origin[0] + fb.origin[0])))
    sy = int(round(float(t_orig[1] - fa.origin[1] + fb.origin[1])))
    ha, wa = ma.shape
    hb, wb = mb.shape
    x0, y0 = max(0, sx), max(0, sy)
    x1, y1 = min(wa, sx + wb), min(ha, sy + hb)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = int(np.count_nonzero(ma[y0:y1, x0:x1] & mb[y0 - sy:y1 - sy, x0 - sx:x1 - sx]))
    if inter == 0:
        return 0.0
    denom = max(1, min(int(np.count_nonzero(ma)), int(np.count_nonzero(mb))))
    return inter / denom


def _cycle_and_pocket_synchronize(
    shapes,
    candidates,
    *,
    fields: list[_PieceField] | None = None,
    guard_masks: list[np.ndarray] | None = None,
    best_r_val: int = 0,
    use_consistency: bool = True,
):
    """3-cycle & 4-cycle SE(2) loop consensus, multi-neighbor pocket completion, and exact pose sync."""
    if not candidates:
        return []

    # Deduplicate close hypotheses for the same (i, j) pair
    by_pair = defaultdict(list)
    for c in sorted(candidates, key=lambda x: -x[0]):
        score, i, j, R, t, info = c
        kept = by_pair[i, j]
        if any(np.linalg.norm(t - kt) < 6.0 and np.linalg.norm(R - kR) < 0.12 for _, _, _, kR, kt, _ in kept):
            continue
        if len(kept) < 3:
            kept.append(c)
    dedup = [c for items in by_pair.values() for c in items]

    if not use_consistency:
        return sorted(dedup, key=lambda c: -c[0])

    n_pieces = len(shapes)
    pair_map = defaultdict(list)
    incident = defaultdict(list)
    for z, (score, i, j, R, t, info) in enumerate(dedup):
        pair_map[i, j].append(z)
        incident[i].append((z, info["arc_a"], info["arc_fraction_a"]))
        incident[j].append((z, info["arc_b"], info["arc_fraction_b"]))

    nom = defaultdict(list)
    for (i, j), zlist in pair_map.items():
        s0 = dedup[zlist[0]][0]
        nom[i].append((s0, j))
        nom[j].append((s0, i))
    active = {
        (min(i, j), max(i, j))
        for i, nb in nom.items()
        for _, j in sorted(nb, reverse=True)[:10]
    }
    adj = defaultdict(set)
    for i, j in active:
        adj[i].add(j)
        adj[j].add(i)

    def get_transforms(u, v):
        key = (min(u, v), max(u, v))
        for z in pair_map.get(key, ()):
            _, a, b, R, t, _ = dedup[z]
            if a == u:
                yield z, R, t
            else:
                yield z, R.T, -R.T @ t

    c3 = np.zeros(len(dedup), dtype=np.int32)
    c4 = np.zeros(len(dedup), dtype=np.int32)

    def _collides(u_idx: int, v_idx: int, R_uv: np.ndarray, t_uv: np.ndarray) -> bool:
        if fields is not None and guard_masks is not None:
            if _dilated_collision(fields[u_idx], fields[v_idx], guard_masks, R_uv, t_uv) > 0.015:
                return True
            if best_r_val < 0:
                return _overlap(shapes[u_idx], shapes[v_idx], R_uv, t_uv) > min(0.085, 0.034 + 0.018 * abs(best_r_val))
        return _overlap(shapes[u_idx], shapes[v_idx], R_uv, t_uv) > 0.032

    # 1. Count 3-cycles (triangles at T-junctions)
    for i, j in sorted(active):
        for k in adj[i] & adj[j]:
            if not (i < j < k):
                continue
            ck = shapes[k].points.mean(axis=0)
            for za, A, a in get_transforms(i, j):
                for zb, B, b in get_transforms(j, k):
                    C, c = A @ B, A @ b + a
                    for zc, D, d in get_transforms(i, k):
                        err = float(np.linalg.norm((C - D) @ ck + c - d))
                        ang = math.acos(float(np.clip(np.trace(C.T @ D) * 0.5, -1.0, 1.0)))
                        if err <= 3.5 and ang <= 0.09:
                            if not _collides(i, k, C, c):
                                c3[[za, zb, zc]] += 1

    # 2. Count 4-cycles (quads at 4-corner junctions)
    for i in range(n_pieces):
        nb_i = sorted(v for v in adj[i] if v > i)
        for idx_j, j in enumerate(nb_i):
            for m in nb_i[idx_j + 1:]:
                common_km = (adj[j] & adj[m]) - {i}
                for k in common_km:
                    if k <= i:
                        continue
                    ck = shapes[k].points.mean(axis=0)
                    path1 = []
                    for zij, Rij, tij in get_transforms(i, j):
                        for zjk, Rjk, tjk in get_transforms(j, k):
                            path1.append((zij, zjk, Rij @ Rjk, Rij @ tjk + tij, Rij, tij))
                    if not path1:
                        continue
                    for zim, Rim, tim in get_transforms(i, m):
                        for zmk, Rmk, tmk in get_transforms(m, k):
                            R2 = Rim @ Rmk
                            t2 = Rim @ tmk + tim
                            for zij, zjk, R1, t1, Rij, tij in path1:
                                err = float(np.linalg.norm((R1 - R2) @ ck + t1 - t2))
                                ang = math.acos(float(np.clip(np.trace(R1.T @ R2) * 0.5, -1.0, 1.0)))
                                if err <= 4.0 and ang <= 0.10:
                                    if (
                                        not _collides(i, k, R1, t1)
                                        and not _collides(j, m, Rij.T @ Rim, Rij.T @ (tim - tij))
                                    ):
                                        c4[[zij, zjk, zim, zmk]] += 1

    # 3. Compute arc-localized seam uniqueness & cycle-boosted weights
    weighted = []
    for z, (score, i, j, R, t, info) in enumerate(dedup):
        ratios = []
        for u, arc, frac in (
            (i, info["arc_a"], info["arc_fraction_a"]),
            (j, info["arc_b"], info["arc_fraction_b"]),
        ):
            nu = len(shapes[u].points)
            comp = []
            for oz, oarc, ofrac in incident[u]:
                if oz == z:
                    continue
                _, oi, oj, oR, ot, _ = dedup[oz]
                if (oi, oj) == (i, j) and np.linalg.norm(ot - t) < 8.0 and np.linalg.norm(oR - R) < 0.15:
                    continue
                d_arc = abs(oarc - arc)
                d_arc = min(d_arc, nu - d_arc)
                if d_arc <= nu * max(0.05, min(0.24, (frac + ofrac) * 0.34)):
                    comp.append(dedup[oz][0])
            ratios.append(score / max(1.0, max(comp, default=1.0)))
        uniq = float(min(ratios))
        s3, s4 = int(c3[z]), int(c4[z])
        loop_bonus = 1.0 + 0.85 * min(3, s3) + 0.75 * min(4, s4)
        # Do not grant artificial uniqueness bonus to dead-straight outer frame borders
        uniq_factor = 1.0 if info.get("is_outer_straight") else min(1.45, max(0.55, uniq))
        w_score = float(score * loop_bonus * uniq_factor)
        weighted.append((w_score, i, j, R, t, {**info, "raw_score": score, "uniqueness": uniq, "cycles_3": s3, "cycles_4": s4}))

    weighted.sort(key=lambda c: -c[0])

    # 4. Backbone from loop-corroborated non-outer-frame edges first (using dilated collision guard!)
    def _guarded_merge(edge_list):
        grps = {idx_p: {idx_p: (np.eye(2), np.zeros(2))} for idx_p in range(n_pieces)}
        own = list(range(n_pieces))
        for sc, i, j, R, t, inf in sorted(edge_list, key=lambda c: -c[0]):
            gx, gy = own[i], own[j]
            if gx == gy:
                continue
            Ga, Gb = grps[gx], grps[gy]
            Ri, ti = Ga[i]
            Rj, tj = Gb[j]
            Q = Ri @ R @ Rj.T
            u_vec = Ri @ t + ti - Q @ tj
            mapped = {k_m: (Q @ Pm, Q @ qm + u_vec) for k_m, (Pm, qm) in Gb.items()}
            bad = False
            for ka, (Pa, pa) in Ga.items():
                for kb, (Pb, pb_v) in mapped.items():
                    if _collides(ka, kb, Pa.T @ Pb, Pa.T @ (pb_v - pa)):
                        bad = True
                        break
                if bad:
                    break
            if bad:
                continue
            Ga.update(mapped)
            for k_m in Gb:
                own[k_m] = gx
            del grps[gy]
        return sorted(grps.values(), key=lambda g: (-len(g), -sum(shapes[k_m].fragment.mask.sum() for k_m in g)))

    loop_edges = [c for c in weighted if (c[5]["cycles_3"] + c[5]["cycles_4"] > 0) and not c[5].get("is_outer_straight")]
    groups = _guarded_merge(loop_edges if len(loop_edges) >= 2 else weighted)
    main = dict(groups[0])

    # 5. Multi-neighbor pocket completion for remaining unplaced / low-texture pieces
    if len(main) < n_pieces:
        cand_by_u = defaultdict(list)
        for w_score, i, j, R, t, info in weighted:
            cand_by_u[j].append((i, R, t, w_score, info))
            cand_by_u[i].append((j, R.T, -R.T @ t, w_score, info))

        for _ in range(n_pieces - len(main)):
            unplaced = [u for u in range(n_pieces) if u not in main]
            if not unplaced:
                break
            best_addition = None
            for u in unplaced:
                cu = shapes[u].points.mean(axis=0)
                proposals = []
                for v, R_vu, t_vu, w_score, _ in cand_by_u[u]:
                    if v not in main:
                        continue
                    Rv, tv = main[v]
                    proposals.append((Rv @ R_vu, Rv @ t_vu + tv))
                if not proposals:
                    continue
                tested = []
                for Ru, tu in proposals:
                    if any(np.linalg.norm((Ru - pR) @ cu + tu - pt) < 3.0 for pR, pt in tested):
                        continue
                    tested.append((Ru, tu))
                    if any(
                        _collides(p, u, main[p][0].T @ Ru, main[p][0].T @ (tu - main[p][1]))
                        for p in main
                    ):
                        continue
                    total_support = 0.0
                    supporting_neighbors = 0
                    for v, R_vu, t_vu, w_score, _ in cand_by_u[u]:
                        if v not in main:
                            continue
                        Rv, tv = main[v]
                        pred_R = Rv @ R_vu
                        pred_t = Rv @ t_vu + tv
                        err = float(np.linalg.norm((Ru - pred_R) @ cu + tu - pred_t))
                        ang = math.acos(float(np.clip(np.trace(Ru.T @ pred_R) * 0.5, -1.0, 1.0)))
                        if err <= 3.5 and ang <= 0.09:
                            total_support += w_score
                            supporting_neighbors += 1
                    pocket_score = total_support * (1.0 + 0.65 * max(0, supporting_neighbors - 1))
                    if best_addition is None or pocket_score > best_addition[0]:
                        best_addition = (pocket_score, u, Ru, tu)
            if best_addition is None:
                break
            _, u_best, Ru_best, tu_best = best_addition
            main[u_best] = (Ru_best, tu_best)

    # 6. Global pose-graph synchronization:
    # For pure-translation / upright assemblies, iteratively snap each piece to the weighted median
    # of its neighbors' integer translations so 0px exact edges eliminate single-edge 1px slips!
    if len(main) >= 3:
        all_upright = all(np.linalg.norm(R - np.eye(2)) < 1e-4 for R, _ in main.values())
        constraints = {}
        for w_score, i, j, R, t, info in weighted:
            if i not in main or j not in main:
                continue
            Ri, ti = main[i]
            Rj, tj = main[j]
            cj = shapes[j].points.mean(axis=0)
            err = float(np.linalg.norm((Ri @ R - Rj) @ cj + Ri @ t + ti - tj))
            if err <= 4.0:
                if (i, j) not in constraints or w_score > constraints[i, j][0]:
                    constraints[i, j] = (w_score, R, t)

        if all_upright and len(constraints) >= len(main):
            adj_c = defaultdict(list)
            for (i, j), (ws, _, t_ij) in constraints.items():
                # p_i = p_j + t_ij => ti + p_i = tj + p_j => tj = ti + t_ij, ti = tj - t_ij
                adj_c[j].append((i, t_ij, ws))
                adj_c[i].append((j, -t_ij, ws))
            pos = {k: main[k][1].copy() for k in main}
            root = min(pos)
            for _ in range(4):
                for u in sorted(pos):
                    if u == root or not adj_c[u]:
                        continue
                    preds = np.array([pos[v] + delta for v, delta, _ in adj_c[u]])
                    wts = np.array([ws for _, _, ws in adj_c[u]])
                    # Weighted median per coordinate preserves exact integer consensus!
                    new_t = pos[u].copy()
                    for dim in (0, 1):
                        vals = preds[:, dim]
                        order = np.argsort(vals)
                        vals_s, w_s = vals[order], wts[order]
                        cdf = np.cumsum(w_s) / np.sum(w_s)
                        med_val = float(vals_s[np.searchsorted(cdf, 0.5)])
                        new_t[dim] = round(med_val)
                    if not any(
                        _collides(p, u, np.eye(2), new_t - pos[p])
                        for p in pos if p != u
                    ):
                        pos[u] = new_t
            main = {k: (np.eye(2), pos[k]) for k in pos}

    # Emit synchronized high-priority edges for `main`
    sync_edges = []
    used_pairs = set()
    max_w = weighted[0][0] if weighted else 100.0
    for w_score, i, j, R, t, info in weighted:
        if i in main and j in main and (i, j) not in used_pairs:
            Ri, ti = main[i]
            Rj, tj = main[j]
            cj = shapes[j].points.mean(axis=0)
            err = float(np.linalg.norm((Ri @ R - Rj) @ cj + Ri @ t + ti - tj))
            if err <= 4.5:
                R_sync = Ri.T @ Rj
                t_sync = Ri.T @ (tj - ti)
                sync_edges.append((max_w + w_score + 1000.0, i, j, R_sync, t_sync, {**info, "synchronized": True}))
                used_pairs.add((i, j))

    if len(main) >= 2:
        root = min(main)
        Rr, tr = main[root]
        for u in sorted(main):
            if u == root:
                continue
            pair = (min(root, u), max(root, u))
            if pair not in used_pairs:
                Ru, tu = main[u]
                if root < u:
                    Rs, ts = Rr.T @ Ru, Rr.T @ (tu - tr)
                else:
                    Rs, ts = Ru.T @ Rr, Ru.T @ (tr - tu)
                sync_edges.append((max_w + 500.0, pair[0], pair[1], Rs, ts, {"source": "pocket-synchronized", "synchronized": True}))
                used_pairs.add(pair)

    return sync_edges + weighted


def robust_edges(
    pieces: list[Fragment],
    shapes=None,
    *,
    max_erosion: int = 8,
    max_overlap: int = 3,
    use_shadow_norm: bool = True,
    use_continuation: bool = True,
    use_consistency: bool = True,
    use_signed_offset: bool = True,
):
    """Blind signed-offset boundary matcher compatible with `scan._merge(shapes, edges)`."""
    t0 = time.perf_counter()
    if shapes is None:
        shapes = [_shape(p, 2.0) for p in pieces]
    n = len(pieces)
    if n < 2:
        return [], {"evaluated_regimes": 0}

    pad = max(max_erosion, max_overlap) + 5
    fields = [
        _prepare_piece_field(
            idx,
            p,
            sh,
            pad,
            use_shadow_norm=use_shadow_norm,
            use_continuation=use_continuation,
        )
        for idx, (p, sh) in enumerate(zip(pieces, shapes))
    ]

    if use_signed_offset:
        probe_regimes = (
            [("sq", r) for r in (-2, -1, 0, 2, 3, 4, 5, 6) if -max_overlap <= r <= max_erosion]
            + [("edt", r) for r in (3, 5) if r <= max_erosion]
        )
    else:
        probe_regimes = [("sq", 0)]

    max_side = max(max(f.mask.shape) for f in fields)
    ds = 2 if max_side >= 100 and len(probe_regimes) > 2 else 1
    regime_ranking = []
    for k_kind, r_val in probe_regimes:
        _, r_score, _, _ = _propose_regime_fft(fields, k_kind, r_val, top_k_per_pair=0, downsample=ds)
        regime_ranking.append((r_score, k_kind, r_val))
    regime_ranking.sort(reverse=True)

    best_k, best_r = regime_ranking[0][1], regime_ranking[0][2]

    # Only use fast exact zero-gap solver when blind regime probe confirms r == 0!
    if best_r == 0 and use_signed_offset:
        try:
            from shardelix.reconstruction.irregular.verified import verified_candidates
            from shardelix.reconstruction.irregular.lattice import R as QUARTER_R
        except ImportError:
            from shardelix.reconstruction.verified import verified_candidates
            from shardelix.reconstruction.geometry import R as QUARTER_R

        raw_exact, exact_pool = verified_candidates(pieces, rotations=False, content=False, segments=False)
        if len(raw_exact) >= max(2, n - 2):
            exact_edges = [
                (
                    float(score),
                    i,
                    j,
                    QUARTER_R[k].astype(float),
                    np.array([tx, ty], dtype=float),
                    {"source": "verified-exact-contour", "offset_radius_px": 0},
                )
                for score, i, j, k, tx, ty in raw_exact
            ]
            groups_ex, _ = _merge(shapes, exact_edges)
            if len(groups_ex[0]) >= math.ceil(0.85 * n):
                return exact_edges, {
                    "selected_regime": ("exact", 0),
                    "top_regimes": [(k, r, round(sc, 2)) for sc, k, r in regime_ranking[:4]],
                    "verified_candidate_count": len(exact_edges),
                    "elapsed_seconds": time.perf_counter() - t0,
                }

    # Select winning regime; only expand to +-1 radius slack when top scores are close (non-uniform erosion)
    selected = [(best_k, best_r)]
    best_sc = regime_ranking[0][0]
    second_sc = regime_ranking[1][0] if len(regime_ranking) > 1 else 0.0
    clear_uniform_peak = best_sc > 0 and second_sc < best_sc * 0.80
    if use_signed_offset and not clear_uniform_peak:
        for dr in (-1, 1):
            nr = best_r + dr
            if -max_overlap <= nr <= max_erosion and (best_k, nr) not in selected:
                selected.append((best_k, nr))
        for _, k_kind, r_val in regime_ranking[1:3]:
            if (k_kind, r_val) not in selected and len(selected) < 3:
                selected.append((k_kind, r_val))

    verified = []
    for k_kind, r_val in selected:
        props, _, dil_masks, core_masks = _propose_regime_fft(fields, k_kind, r_val, top_k_per_pair=3, downsample=1)
        for i, j, dx, dy, fft_peak, kk, rv in props:
            res = _verify_and_refine_seam(
                fields[i],
                fields[j],
                shapes[i],
                shapes[j],
                dil_masks[i],
                dil_masks[j],
                dx,
                dy,
                fft_peak,
                kk,
                rv,
                core_a=core_masks[i],
                core_b=core_masks[j],
                use_shadow_norm=use_shadow_norm,
            )
            if res is not None:
                score, R, t_orig, info = res
                verified.append((score, i, j, R, t_orig, info))

    # Always step 1 pixel strictly inside the reconstructed boundary for both erosion (r > 0) and overlap (r < 0)
    guard_r = best_r - 1
    guard_masks = [_morph_offset(f.mask, best_k, guard_r) for f in fields]
    final_edges = _cycle_and_pocket_synchronize(
        shapes,
        verified,
        fields=fields,
        guard_masks=guard_masks,
        best_r_val=best_r,
        use_consistency=use_consistency,
    )
    diagnostics = {
        "top_regimes": [(k, r, round(sc, 2)) for sc, k, r in regime_ranking[:5]],
        "selected_regimes": selected,
        "verified_seams": len(verified),
        "final_edges": len(final_edges),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    return final_edges, diagnostics
