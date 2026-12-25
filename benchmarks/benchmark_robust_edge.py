"""Reproducible multi-source evaluation, one-factor ablation & failure-mode suite for robust_edge.py.

Evaluates:
1. Matched comparison with compare_multisource.py / compare_full.py protocol
   on Cho 02, 10, 18 + 5 held-out unseen Cho images (04, 06, 08, 14, 20) at erode=4px.
2. Four robustness challenges:
   - Uniform severe erosion (4px per piece = 8px missing gap)
   - Non-uniform boundary chipping (spatially varying 1.8..5.6px erosion)
   - Shadows + rim darkening + Gaussian blur on eroded fragments
   - Boundary halo overlap (+2px per piece = 4px two-sided collision)
   - Repetitive architectural brick/tile pattern with erosion (tests cycle consensus)
3. One-factor ablations on Cho 02, 10, 18 under (a) erode=4px and (b) erode=4px + shadow + blur:
   - full, wo_signed_offset, wo_shadow_norm, wo_continuation, wo_consistency
4. Representative failure modes & ambiguous/unresolved cases for the Limitations section:
   - Extreme erosion sweep (6px and 8px per side = 12..16px missing gap)
   - Severe non-uniform boundary chipping
   - Pure repetitive / low-texture ambiguity (uniform-phase repeating tiles)
   - Unmodeled free rotation + 4px erosion

Run from repository root:
  python benchmarks/benchmark_robust_edge.py
"""
from __future__ import annotations

import argparse
import io
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from shardelix.reconstruction.common import Fragment
from shardelix.reconstruction.evaluation import adjacency
from shardelix.reconstruction.generator import generate
from shardelix.reconstruction.irregular.eroded import gap_candidates
from shardelix.reconstruction.irregular.lattice import R as QUARTER_R
from shardelix.reconstruction.irregular.robust_edge import robust_edges
from shardelix.reconstruction.irregular.scan import _merge, _shape
from shardelix.reconstruction.irregular.verified import verified_candidates


def erode_sq(im: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return im.copy()
    mask = im[:, :, 3] > 0
    er = ndi.binary_erosion(mask, structure=np.ones((3, 3), bool), iterations=r)
    out = im.copy()
    out[~er] = 0
    out[er, 3] = 255
    return out


def degrade_nonuniform_erosion(im: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mask = im[:, :, 3] > 0
    d_in = ndi.distance_transform_edt(mask)
    noise = ndi.gaussian_filter(rng.normal(0, 1.0, mask.shape), 9.0)
    noise = noise / (noise.std() + 1e-6)
    local_r = np.clip(3.6 + 1.3 * noise, 1.8, 5.6)
    keep = d_in > local_r
    out = im.copy()
    out[~keep] = 0
    out[keep, 3] = 255
    return out


def degrade_shadow_and_blur(im: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    er = erode_sq(im, 4)
    mask = er[:, :, 3] > 0
    h, w = mask.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    proj = (xx - w / 2) * math.cos(ang) + (yy - h / 2) * math.sin(ang)
    illum = rng.uniform(0.68, 1.18) * (1.0 + 0.25 * np.tanh(proj / max(20.0, 0.35 * max(h, w))))
    d_in = ndi.distance_transform_edt(mask)
    rim_dark = 1.0 - 0.24 * np.clip((3.0 - d_in) / 3.0, 0.0, 1.0)
    rgb = er[:, :, :3].astype(np.float32)
    w_m = ndi.gaussian_filter(mask.astype(np.float32), 1.1)
    blurred = np.zeros_like(rgb)
    for c in range(3):
        blurred[..., c] = ndi.gaussian_filter(rgb[..., c] * mask, 1.1) / np.maximum(w_m, 1e-3)
    shaded = np.clip(blurred * (illum * rim_dark)[..., None], 0, 255).astype(np.uint8)
    out = np.zeros_like(er)
    out[mask, :3] = shaded[mask]
    out[mask, 3] = 255
    return out


def degrade_rim_overlap(originals_dict: dict, full_src: np.ndarray, truth_dict: dict, r_dil: int = 2) -> dict:
    out = {}
    pad_src = np.pad(full_src, ((r_dil + 4, r_dil + 4), (r_dil + 4, r_dil + 4), (0, 0)), mode="edge")
    off_s = r_dil + 4
    for name, im in originals_dict.items():
        x0, y0 = truth_dict[name]["x"], truth_dict[name]["y"]
        hh, ww = im.shape[:2]
        pad = r_dil + 2
        m = np.pad(im[:, :, 3] > 0, pad)
        md = ndi.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=r_dil)
        rgba = np.zeros((hh + 2 * pad, ww + 2 * pad, 4), dtype=np.uint8)
        yy, xx = np.nonzero(md)
        gy = y0 - pad + yy + off_s
        gx = x0 - pad + xx + off_s
        rgba[yy, xx, :3] = pad_src[gy, gx]
        rgba[yy, xx, 3] = 255
        out[name] = (rgba, pad)
    return out


def make_repetitive_brick_scene(h: int = 504, w: int = 672) -> np.ndarray:
    """Realistic repetitive brick-wall facade with gentle macro tone variation."""
    rng = np.random.default_rng(77)
    yy, xx = np.indices((h, w), dtype=np.float32)
    bh, bw = 28, 56
    row = (yy // bh).astype(np.int32)
    x_shift = (xx + (row % 2) * (bw // 2)) % bw
    y_in = yy % bh
    mortar = (x_shift < 3) | (y_in < 3)

    # Subtle per-brick warm color jitter + faint global lighting gradient
    col_id = ((xx + (row % 2) * (bw // 2)) // bw).astype(np.int32)
    brick_hash = ((row * 37 + col_id * 17) % 11) - 5
    base_r = 165.0 + brick_hash * 2.5 + 14.0 * np.sin(xx / 180.0)
    base_g = 86.0 + brick_hash * 1.5 + 10.0 * np.cos(yy / 160.0)
    base_b = 64.0 + brick_hash * 1.2
    grain = ndi.gaussian_filter(rng.normal(0, 6.0, (h, w)), 1.0)
    img = np.stack([base_r + grain, base_g + grain * 0.7, base_b + grain * 0.6], axis=-1)
    img[mortar] = np.array([208.0, 204.0, 198.0])
    return np.clip(img, 0, 255).astype(np.uint8)


def make_pure_ambiguous_pattern(h: int = 504, w: int = 672) -> np.ndarray:
    """Strictly periodic, zero-macro-cue flat/striped canvas to stress visual ambiguity."""
    yy, xx = np.indices((h, w), dtype=np.float32)
    # Strictly repeating 24px checkerboard/stripes with zero global gradient
    stripe = ((np.sin(2.0 * math.pi * xx / 24.0) > 0) ^ (np.sin(2.0 * math.pi * yy / 24.0) > 0)).astype(np.float32)
    val = 192.0 + 26.0 * stripe
    img = np.stack([val, val * 0.98, val * 0.95], axis=-1)
    return np.clip(img, 0, 255).astype(np.uint8)


def warp_nearest(arr2d: np.ndarray, R: np.ndarray, t: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    h, w = out_hw
    yy, xx = np.indices((h, w), dtype=np.float32)
    dx = xx - t[0]
    dy = yy - t[1]
    sx = np.rint(R[0, 0] * dx + R[1, 0] * dy).astype(np.int32)
    sy = np.rint(R[0, 1] * dx + R[1, 1] * dy).astype(np.int32)
    sh, sw = arr2d.shape
    valid = (sx >= 0) & (sx < sw) & (sy >= 0) & (sy < sh)
    out = np.zeros((h, w), dtype=arr2d.dtype)
    out[valid] = arr2d[sy[valid], sx[valid]]
    return out


def eval_groups(groups, originals, images, truth, names, size, origin_pad: int = 0):
    grp = groups[0]
    truth_labels = np.full(size, -1, np.int16)
    gt_centers = {}
    gt_rots = {}
    for i, n in enumerate(names):
        im = originals[n]
        k_rot = int(truth[n].get("k", 0)) % 4
        orig_unrot = np.rot90(im, -k_rot) if k_rot else im
        x, y = int(truth[n]["x"]), int(truth[n]["y"])
        hh, ww = orig_unrot.shape[:2]
        m_gt = orig_unrot[:, :, 3] > 0
        truth_labels[y:y + hh, x:x + ww][m_gt] = i
        # Rotation mapping piece coords (rotated by k_rot CCW) back into upright canvas coords
        ang = math.radians(90.0 * k_rot)
        gt_rots[n] = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=float)
        ys_g, xs_g = np.nonzero(m_gt)
        gt_centers[n] = np.array([x + float(xs_g.mean()), y + float(ys_g.mean())], dtype=float)
    piece_centers = {}
    for n in names:
        ys_p, xs_p = np.nonzero(originals[n][:, :, 3] > 0)
        piece_centers[n] = np.array([float(xs_p.mean()), float(ys_p.mean())], dtype=float)

    has_rot = any(int(truth[n].get("k", 0)) % 4 != 0 for n in names)
    choices = []
    for anchor in grp:
        rot, trans = grp[anchor]
        na = names[anchor]
        gr = gt_rots[na] @ rot.T
        if has_rot:
            pred_c_a = rot @ piece_centers[na] + trans
            gt_a = gt_centers[na] - gr @ pred_c_a
        else:
            gt_anchor_xy = np.array([truth[na]["x"] - origin_pad, truth[na]["y"] - origin_pad], dtype=float)
            gt_a = gt_anchor_xy - gr @ trans
        errs = []
        for k, (r, t) in grp.items():
            nk = names[k]
            ar = gr @ r
            at = gr @ t + gt_a
            if has_rot:
                c_pred = ar @ piece_centers[nk] + at + np.array([origin_pad, origin_pad], dtype=float)
                d_err = float(np.linalg.norm(c_pred - gt_centers[nk]))
            else:
                gxy = np.array([truth[nk]["x"] - origin_pad, truth[nk]["y"] - origin_pad], dtype=float)
                d_err = float(np.linalg.norm(at - gxy))
            rel_r = gt_rots[nk].T @ ar
            ang_diff = abs(math.degrees(math.atan2(rel_r[1, 0], rel_r[0, 0])))
            errs.append((d_err, ang_diff))
        choices.append((
            sum(d <= 10 and a <= 10 for d, a in errs),
            sum(d <= 1 and a <= 1 for d, a in errs),
            -sum(d for d, _ in errs),
            gr,
            gt_a,
        ))
    _, _, _, gr, gt_a = max(choices, key=lambda r: r[:3])
    pred_labels = np.full(size, -1, np.int16)
    obs_occ = np.zeros(size, bool)
    obs_ov = 0
    strict = tol = 0
    positions = {}
    for i, (rot, trans) in grp.items():
        ni = names[i]
        fr = gr @ rot
        ft = gr @ trans + gt_a
        ft_orig = ft + np.array([origin_pad, origin_pad])
        m = warp_nearest(originals[ni][:, :, 3], fr, ft_orig, size) > 0
        pred_labels[m] = i
        om = warp_nearest(images[ni][:, :, 3], fr, ft, size) > 0
        obs_ov += int(np.count_nonzero(om & obs_occ))
        obs_occ |= om
        if has_rot:
            c_pred = fr @ piece_centers[ni] + ft_orig
            d = float(np.linalg.norm(c_pred - gt_centers[ni]))
        else:
            d = math.hypot(ft_orig[0] - truth[ni]["x"], ft_orig[1] - truth[ni]["y"])
        rel_r = gt_rots[ni].T @ fr
        a = abs(math.degrees(math.atan2(rel_r[1, 0], rel_r[0, 0])))
        strict += d <= 1 and a <= 1
        tol += d <= 10 and a <= 10
        positions[ni] = (fr, ft)
    act, exp = adjacency(pred_labels), adjacency(truth_labels)
    tp = len(act & exp)
    p = tp / len(act) if act else 0.0
    rc = tp / len(exp) if exp else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    pix_acc = float(((pred_labels == truth_labels) & (truth_labels >= 0)).sum() / max(1, (truth_labels >= 0).sum()))
    return {
        "placed": len(grp),
        "dpa_1px_1deg": strict / len(names),
        "pose_10px_10deg": tol / len(names),
        "adjacency_f1": f1,
        "pixel_label_accuracy": pix_acc,
        "collision_pixels": obs_ov,
    }, positions


def render_preview(images, positions, size) -> np.ndarray:
    h, w = size
    canvas = np.full((h, w, 3), 244, dtype=np.uint8)
    for n, (fr, ft) in positions.items():
        im = images[n]
        m = warp_nearest(im[:, :, 3], fr, ft, size) > 0
        for c in range(3):
            ch = warp_nearest(im[:, :, c], fr, ft, size)
            canvas[m, c] = ch[m]
    return canvas


def run_robust_and_eval(pieces, shapes, originals, images, truth, names, size, *, origin_pad: int = 0, **kwargs):
    t0 = time.perf_counter()
    edges, diag = robust_edges(pieces, shapes, **kwargs)
    groups, _ = _merge(shapes, edges)
    dt = time.perf_counter() - t0
    metrics, pos = eval_groups(groups, originals, images, truth, names, size, origin_pad=origin_pad)
    metrics["seconds"] = round(dt, 2)
    metrics["selected_regimes"] = diag.get("selected_regimes", diag.get("selected_regime"))
    return metrics, pos


def build_case_from_rgb(src: np.ndarray, *, cut: str = "wavy", rotations: bool = False, seed: int = 42):
    with tempfile.TemporaryDirectory() as td:
        case = Path(td) / "case"
        generate(src, case, 16, cut, seed=seed, rotations=rotations)
        gt = json.loads((case / "evaluation/ground_truth.json").read_text(encoding="utf-8"))
        truth = gt["poses"]
        size = (gt["case"]["height"], gt["case"]["width"])
        originals = {
            p.stem: np.asarray(Image.open(p).convert("RGBA"))
            for p in sorted((case / "pieces").glob("*.png"))
        }
        return originals, truth, size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cho-dir",
        type=Path,
        default=Path("data/external/Shardelix_Benchmark_Dataset/ground_truth/01_Cho_MIT_2010"),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/robust_edge_evaluation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    all_ids = (
        "cho_02_432", "cho_10_432", "cho_18_432",
        "cho_04_432", "cho_06_432", "cho_08_432", "cho_14_432", "cho_20_432",
    )
    report = {
        "cho_erode4_8images": [],
        "stress_4challenges": [],
        "ablation_one_factor": {"erode4": {}, "erode4_shadow_blur": {}},
        "repetitive_pattern_study": {},
        "failure_modes": {},
    }
    previews = {}
    failure_previews = {}
    cached_cases = {}

    print("=== [1/4] 8-Image Cho Benchmark (erode=4px) ===", flush=True)
    for sid in all_ids:
        with zipfile.ZipFile(args.cho_dir / f"{sid}.zip") as zf:
            src = np.asarray(Image.open(io.BytesIO(zf.read("source.png"))).convert("RGB"))
        originals, truth, size = build_case_from_rgb(src, rotations=False, seed=42)
        images = {n: erode_sq(im, 4) for n, im in originals.items()}
        names = sorted(images)
        pieces = [Fragment(n, images[n]) for n in names]
        shapes = [_shape(p, 2.0) for p in pieces]

        t0 = time.perf_counter()
        e_old, _ = gap_candidates(shapes)
        g_old, _ = _merge(shapes, e_old)
        dt_old = time.perf_counter() - t0
        m_old, pos_old = eval_groups(g_old, originals, images, truth, names, size)

        m_new, pos_new = run_robust_and_eval(pieces, shapes, originals, images, truth, names, size)

        report["cho_erode4_8images"].append({
            "source_id": sid,
            "old": {**m_old, "seconds": round(dt_old, 2)},
            "robust": m_new,
        })
        print(
            f"  {sid} (erode=4): OLD(pl={m_old['placed']:2d}/16, 1px={m_old['dpa_1px_1deg']:.3f}, F1={m_old['adjacency_f1']:.3f}) "
            f"-> ROBUST(pl={m_new['placed']:2d}/16, 1px={m_new['dpa_1px_1deg']:.3f}, 10px={m_new['pose_10px_10deg']:.3f}, "
            f"F1={m_new['adjacency_f1']:.3f}, {m_new['seconds']:.2f}s)",
            flush=True,
        )

        if sid in ("cho_02_432", "cho_10_432", "cho_18_432"):
            previews[(sid, "old_e4")] = (render_preview(images, pos_old, size), m_old)
            previews[(sid, "robust_e4")] = (render_preview(images, pos_new, size), m_new)
            cached_cases[sid] = (src, originals, images, truth, names, size, pieces, shapes)

    print("\n=== [2/4] 4-Challenge Stress Suite (Cho 02, 10, 18) ===", flush=True)
    cached_shadow = {}
    for sid in ("cho_02_432", "cho_10_432", "cho_18_432"):
        src, originals, images, truth, names, size, pieces, shapes = cached_cases[sid]
        rng = np.random.default_rng(2026)

        im_nu = {n: degrade_nonuniform_erosion(im, rng) for n, im in originals.items()}
        p_nu = [Fragment(n, im_nu[n]) for n in names]
        s_nu = [_shape(p, 2.0) for p in p_nu]
        eo_nu, _ = gap_candidates(s_nu)
        go_nu, _ = _merge(s_nu, eo_nu)
        mo_nu, _ = eval_groups(go_nu, originals, im_nu, truth, names, size)
        mn_nu, pos_nu = run_robust_and_eval(p_nu, s_nu, originals, im_nu, truth, names, size)
        if sid == "cho_02_432":
            failure_previews["F2_nonuniform_chipping"] = (
                "F2: Non-Uniform Chipping (1.8-5.6px)",
                render_preview(im_nu, pos_nu, size),
                mn_nu,
            )

        im_sh = {n: degrade_shadow_and_blur(im, rng) for n, im in originals.items()}
        p_sh = [Fragment(n, im_sh[n]) for n in names]
        s_sh = [_shape(p, 2.0) for p in p_sh]
        eo_sh, _ = gap_candidates(s_sh)
        go_sh, _ = _merge(s_sh, eo_sh)
        mo_sh, _ = eval_groups(go_sh, originals, im_sh, truth, names, size)
        mn_sh, pos_sh = run_robust_and_eval(p_sh, s_sh, originals, im_sh, truth, names, size, use_shadow_norm=True)
        previews[(sid, "shadow_blur")] = (render_preview(im_sh, pos_sh, size), mn_sh)
        cached_shadow[sid] = (im_sh, p_sh, s_sh)

        ov_pack = degrade_rim_overlap(originals, src, truth, r_dil=2)
        im_ov = {n: ov_pack[n][0] for n in names}
        opad = ov_pack[names[0]][1]
        p_ov = [Fragment(n, im_ov[n]) for n in names]
        s_ov = [_shape(p, 2.0) for p in p_ov]
        raw_ex, _ = verified_candidates(p_ov, rotations=False, content=False, segments=False)
        ex_ed = [(float(sc), i, j, QUARTER_R[k].astype(float), np.array([tx, ty], float), {}) for sc, i, j, k, tx, ty in raw_ex]
        go_ov, _ = _merge(s_ov, ex_ed)
        mo_ov, _ = eval_groups(go_ov, originals, im_ov, truth, names, size, origin_pad=opad)
        mn_ov, pos_ov = run_robust_and_eval(p_ov, s_ov, originals, im_ov, truth, names, size, origin_pad=opad)
        previews[(sid, "overlap")] = (render_preview(im_ov, pos_ov, size), mn_ov)

        report["stress_4challenges"].append({
            "source_id": sid,
            "nonuniform_erosion": {"old": mo_nu, "robust": mn_nu},
            "erode4_shadow_blur": {"old": mo_sh, "robust": mn_sh},
            "rim_overlap_4px": {"exact_baseline": mo_ov, "robust": mn_ov},
        })
        print(
            f"  [{sid}] NonUniform F1: {mo_nu['adjacency_f1']:.3f}->{mn_nu['adjacency_f1']:.3f} | "
            f"Shadow+Blur F1: {mo_sh['adjacency_f1']:.3f}->{mn_sh['adjacency_f1']:.3f} | "
            f"Overlap F1: {mo_ov['adjacency_f1']:.3f}->{mn_ov['adjacency_f1']:.3f} (Pose1px={mn_ov['dpa_1px_1deg']:.3f})",
            flush=True,
        )

    # Repetitive brick facade study (erode=4px): Old vs Full vs w/o Consistency
    brick_src = make_repetitive_brick_scene()
    b_orig, b_truth, b_size = build_case_from_rgb(brick_src, rotations=False, seed=42)
    b_im = {n: erode_sq(im, 4) for n, im in b_orig.items()}
    b_names = sorted(b_im)
    b_p = [Fragment(n, b_im[n]) for n in b_names]
    b_s = [_shape(p, 2.0) for p in b_p]
    e_b_old, _ = gap_candidates(b_s)
    g_b_old, _ = _merge(b_s, e_b_old)
    m_b_old, _ = eval_groups(g_b_old, b_orig, b_im, b_truth, b_names, b_size)
    m_b_full, pos_b_full = run_robust_and_eval(b_p, b_s, b_orig, b_im, b_truth, b_names, b_size)
    m_b_nocon, _ = run_robust_and_eval(b_p, b_s, b_orig, b_im, b_truth, b_names, b_size, use_consistency=False)
    report["repetitive_pattern_study"] = {
        "scene": "synthetic_repetitive_brick_facade_erode4",
        "old": m_b_old,
        "robust_full": m_b_full,
        "robust_wo_consistency": m_b_nocon,
    }
    print(
        f"  [Repetitive Bricks erode=4] OLD(pl={m_b_old['placed']}/16, F1={m_b_old['adjacency_f1']:.3f}) | "
        f"w/o Cycle(pl={m_b_nocon['placed']}/16, 1px={m_b_nocon['dpa_1px_1deg']:.3f}, F1={m_b_nocon['adjacency_f1']:.3f}) | "
        f"FULL(pl={m_b_full['placed']}/16, 1px={m_b_full['dpa_1px_1deg']:.3f}, F1={m_b_full['adjacency_f1']:.3f})",
        flush=True,
    )

    print("\n=== [3/4] One-Factor Ablation Study (Cho 02, 10, 18) ===", flush=True)
    ablation_variants = [
        ("full", {}),
        ("wo_signed_offset", {"use_signed_offset": False}),
        ("wo_shadow_norm", {"use_shadow_norm": False}),
        ("wo_continuation", {"use_continuation": False}),
        ("wo_consistency", {"use_consistency": False}),
    ]
    # Reuse full results already computed in Stages [1/4] and [2/4] to avoid duplicate runs
    cached_full_metrics = {
        "erode4": {row["source_id"]: row["robust"] for row in report["cho_erode4_8images"] if row["source_id"] in ("cho_02_432", "cho_10_432", "cho_18_432")},
        "erode4_shadow_blur": {row["source_id"]: row["erode4_shadow_blur"]["robust"] for row in report["stress_4challenges"]},
    }
    for cond_name in ("erode4", "erode4_shadow_blur"):
        for v_name, v_kwargs in ablation_variants:
            rows = []
            for sid in ("cho_02_432", "cho_10_432", "cho_18_432"):
                if v_name == "full":
                    rows.append({"source_id": sid, **cached_full_metrics[cond_name][sid]})
                    continue
                src, originals, images, truth, names, size, pieces, shapes = cached_cases[sid]
                if cond_name == "erode4":
                    cur_im, cur_p, cur_s = images, pieces, shapes
                else:
                    cur_im, cur_p, cur_s = cached_shadow[sid]
                m_v, _ = run_robust_and_eval(cur_p, cur_s, originals, cur_im, truth, names, size, **v_kwargs)
                rows.append({"source_id": sid, **m_v})
            avg = {
                "mean_placed": round(float(np.mean([r["placed"] for r in rows])), 2),
                "mean_dpa_1px": round(float(np.mean([r["dpa_1px_1deg"] for r in rows])), 4),
                "mean_pose_10px": round(float(np.mean([r["pose_10px_10deg"] for r in rows])), 4),
                "mean_f1": round(float(np.mean([r["adjacency_f1"] for r in rows])), 4),
                "mean_seconds": round(float(np.mean([r["seconds"] for r in rows])), 2),
            }
            report["ablation_one_factor"][cond_name][v_name] = {"summary": avg, "per_scene": rows}
            print(
                f"  [{cond_name:18s} | {v_name:17s}] placed={avg['mean_placed']:5.2f}/16 | "
                f"Pose1px={avg['mean_dpa_1px']:.3f} | Pose10px={avg['mean_pose_10px']:.3f} | "
                f"F1={avg['mean_f1']:.3f} | {avg['mean_seconds']:5.2f}s",
                flush=True,
            )

    print("\n=== [4/4] Failure Modes & Ambiguous Boundary Cases ===", flush=True)
    # F1: Extreme erosion sweep on cho_02_432 (erode = 6px and 8px -> 12px & 16px missing seam!)
    src02, orig02, _, truth02, names02, size02, _, _ = cached_cases["cho_02_432"]
    for r_ext in (6, 8):
        im_ext = {n: erode_sq(im, r_ext) for n, im in orig02.items()}
        p_ext = [Fragment(n, im_ext[n]) for n in names02]
        s_ext = [_shape(p, 2.0) for p in p_ext]
        m_ext, pos_ext = run_robust_and_eval(p_ext, s_ext, orig02, im_ext, truth02, names02, size02)
        key = f"F1_extreme_erosion_{r_ext}px"
        report["failure_modes"][key] = m_ext
        print(
            f"  [{key}] placed={m_ext['placed']}/16 | Pose1px={m_ext['dpa_1px_1deg']:.3f} | "
            f"Pose10px={m_ext['pose_10px_10deg']:.3f} | F1={m_ext['adjacency_f1']:.3f}",
            flush=True,
        )
        if r_ext == 8:
            failure_previews[key] = (
                "F1: Extreme Erosion (8px/side = 16px gap)",
                render_preview(im_ext, pos_ext, size02),
                m_ext,
            )

    # F2 already captured from cho_02_432 non-uniform chipping
    report["failure_modes"]["F2_nonuniform_chipping_cho02"] = failure_previews["F2_nonuniform_chipping"][2]

    # F3: Pure strictly periodic + low-bend rectangular ambiguity (information-theoretic ambiguity)
    # Also record wavy + strictly periodic (solved via unique wavy geometry alone!)
    amb_src = make_pure_ambiguous_pattern()
    aw_orig, aw_truth, aw_size = build_case_from_rgb(amb_src, cut="wavy", rotations=False, seed=42)
    aw_im = {n: erode_sq(im, 4) for n, im in aw_orig.items()}
    aw_names = sorted(aw_im)
    m_amb_wavy, _ = run_robust_and_eval(
        [Fragment(n, aw_im[n]) for n in aw_names],
        [_shape(Fragment(n, aw_im[n]), 2.0) for n in aw_names],
        aw_orig, aw_im, aw_truth, aw_names, aw_size,
    )
    report["failure_modes"]["F3a_wavy_strictly_periodic"] = m_amb_wavy

    a_orig, a_truth, a_size = build_case_from_rgb(amb_src, cut="grid", rotations=False, seed=42)
    a_im = {n: erode_sq(im, 4) for n, im in a_orig.items()}
    a_names = sorted(a_im)
    a_p = [Fragment(n, a_im[n]) for n in a_names]
    a_s = [_shape(p, 2.0) for p in a_p]
    m_amb, pos_amb = run_robust_and_eval(a_p, a_s, a_orig, a_im, a_truth, a_names, a_size)
    report["failure_modes"]["F3_strictly_periodic_ambiguity"] = m_amb
    failure_previews["F3_strictly_periodic_ambiguity"] = (
        "F3: Straight-Cut Strictly Periodic (Ambiguous, erode 4)",
        render_preview(a_im, pos_amb, a_size),
        m_amb,
    )
    print(
        f"  [F3a_wavy_strictly_periodic] placed={m_amb_wavy['placed']}/16 | Pose1px={m_amb_wavy['dpa_1px_1deg']:.3f} | F1={m_amb_wavy['adjacency_f1']:.3f}",
        flush=True,
    )
    print(
        f"  [F3_straight_periodic_ambiguity] placed={m_amb['placed']}/16 | "
        f"Pose1px={m_amb['dpa_1px_1deg']:.3f} | F1={m_amb['adjacency_f1']:.3f}",
        flush=True,
    )

    # F4: Free rotation + 4px erosion (explicit limitation: upright-only signed-offset RFFT)
    r_orig, r_truth, r_size = build_case_from_rgb(src02, rotations=True, seed=42)
    r_im = {n: erode_sq(im, 4) for n, im in r_orig.items()}
    r_names = sorted(r_im)
    r_p = [Fragment(n, r_im[n]) for n in r_names]
    r_s = [_shape(p, 2.0) for p in r_p]
    m_rot, pos_rot = run_robust_and_eval(r_p, r_s, r_orig, r_im, r_truth, r_names, r_size)
    report["failure_modes"]["F4_free_rotation_erode4"] = m_rot
    failure_previews["F4_free_rotation_erode4"] = (
        "F4: Unmodeled Free Rotation + Erosion 4px",
        render_preview(r_im, pos_rot, r_size),
        m_rot,
    )
    print(
        f"  [F4_free_rotation_erode4] placed={m_rot['placed']}/16 | "
        f"Pose1px={m_rot['dpa_1px_1deg']:.3f} | F1={m_rot['adjacency_f1']:.3f}",
        flush=True,
    )

    # Save unified JSON report
    report_path = args.out / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved JSON report:", report_path, flush=True)

    # Render updated 3x4 main comparison showcase
    cell_w, cell_h, header_h = 340, 285, 36
    grid_im = Image.new("RGB", (4 * cell_w + 20, 3 * (cell_h + header_h) + 20), (255, 255, 255))
    draw = ImageDraw.Draw(grid_im)
    cols_cfg = [
        ("old_e4", "Old Shardelix | erode 4"),
        ("robust_e4", "Ours (Robust) | erode 4"),
        ("shadow_blur", "Ours | erode 4 + Shadow + Blur"),
        ("overlap", "Ours | +4px Rim Overlap"),
    ]
    for r_idx, sid in enumerate(("cho_02_432", "cho_10_432", "cho_18_432")):
        for c_idx, (key, label) in enumerate(cols_cfg):
            arr, m = previews[(sid, key)]
            pil_p = Image.fromarray(arr)
            pil_p.thumbnail((cell_w - 16, cell_h - 12), Image.Resampling.LANCZOS)
            x0 = 10 + c_idx * cell_w + (cell_w - pil_p.width) // 2
            y_top = 10 + r_idx * (cell_h + header_h)
            draw.text((14 + c_idx * cell_w, y_top + 2), f"{sid} | {label}", fill=(20, 25, 30))
            draw.text(
                (14 + c_idx * cell_w, y_top + 18),
                f"F1={m['adjacency_f1']:.2f} | Pose1px={m['dpa_1px_1deg']:.2f} | placed={m['placed']}/16",
                fill=(15, 110, 60) if m["adjacency_f1"] >= 0.85 else (175, 45, 35),
            )
            grid_im.paste(pil_p, (x0, y_top + header_h))

    showcase_path = args.out / "comparison_showcase.png"
    grid_im.save(showcase_path)
    print("Saved showcase:", showcase_path, flush=True)

    # Render 2x2 Failure Modes & Limitations Showcase
    f_cell_w, f_cell_h, f_head_h = 440, 340, 42
    fail_im = Image.new("RGB", (2 * f_cell_w + 30, 2 * (f_cell_h + f_head_h) + 30), (255, 255, 255))
    fdraw = ImageDraw.Draw(fail_im)
    f_order = [
        "F1_extreme_erosion_8px",
        "F2_nonuniform_chipping",
        "F3_strictly_periodic_ambiguity",
        "F4_free_rotation_erode4",
    ]
    for idx, fkey in enumerate(f_order):
        r_i, c_i = divmod(idx, 2)
        title, arr, m = failure_previews[fkey]
        pil_p = Image.fromarray(arr)
        pil_p.thumbnail((f_cell_w - 18, f_cell_h - 14), Image.Resampling.LANCZOS)
        x_left = 15 + c_i * f_cell_w
        y_top = 15 + r_i * (f_cell_h + f_head_h)
        fdraw.rectangle([x_left, y_top, x_left + f_cell_w - 8, y_top + f_cell_h + f_head_h - 6], outline=(205, 210, 218), width=1)
        fdraw.text((x_left + 10, y_top + 4), title, fill=(25, 30, 40))
        fdraw.text(
            (x_left + 10, y_top + 22),
            f"placed={m['placed']}/16 | Pose<=1px={m['dpa_1px_1deg']:.2f} | Pose<=10px={m['pose_10px_10deg']:.2f} | F1={m['adjacency_f1']:.2f}",
            fill=(15, 110, 60) if m["adjacency_f1"] >= 0.85 else (180, 45, 35),
        )
        px = x_left + (f_cell_w - 8 - pil_p.width) // 2
        fail_im.paste(pil_p, (px, y_top + f_head_h))

    fail_path = args.out / "failure_modes_showcase.png"
    fail_im.save(fail_path)
    print("Saved failure showcase:", fail_path, flush=True)


if __name__ == "__main__":
    main()
