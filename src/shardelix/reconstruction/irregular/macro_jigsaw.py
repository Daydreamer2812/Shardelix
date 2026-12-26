"""Hierarchical macro-component assembly for low-texture smooth jigsaw puzzles.

Pure classical CV, 100% blind (no reference image, labels, or cut template):
1. Score candidate seams by contact length, photometry, cross-seam correlation,
   and dead-end rejection (suppressing textured-vs-flat background mismatches).
2. Filter Level-0 backbone edges by local spatial uniqueness ratio to avoid
   flat-background staircase clones from causing Kruskal cascade collapse.
3. Iteratively run a 2-anchor / L-corner zipper and multi-scale macro-component
   propose-and-merge (merging rigid islands whose combined seams become unique).
4. Complete with anchored multi-contact placement, dominant collinear
   straight-wall snapping, exact enclosed hole filling, and frontier growth.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np

from shardelix.reconstruction.common import Fragment, Pose, normalize_pose_set, render
from shardelix.reconstruction.irregular.anchor import anchored_complete
from shardelix.reconstruction.irregular.content import content_candidates
from shardelix.reconstruction.irregular.frame_anchor import _run_length
from shardelix.reconstruction.irregular.lattice import (
    Component,
    R,
    _combine,
    _vertex_to_pose,
    contours,
    propose,
)
from shardelix.reconstruction.irregular.verified import _overlap, exact_holes
from shardelix.reconstruction.quality import orient_to_canvas


def snap_to_straight_walls(pieces, poses, shape, rotations=True):
    """Orient and translate poses using dominant collinear straight outer walls.

    Accepts a wall lock only when at least two perpendicular axes have strong
    collinear support (>= 4 distinct fragments, accumulated straight run >= 14%
    of the canvas span). Pieces protruding past locked walls are pruned.
    """
    if not poses:
        return poses, False
    lookup = {p.id: p for p in pieces}
    med_side = float(np.median([min(p.mask.shape) for p in pieces]))
    min_run = max(5, min(11, int(round(0.55 * med_side))))
    H, W = shape
    best = None
    rot_choices = range(4 if rotations and H == W else (2 if rotations else 1))
    for rk in rot_choices:
        k = rk if H == W else rk * 2
        rot = R[k]
        rot_poses = {}
        for pid, p in poses.items():
            h, w = lookup[pid].rotated(p.k).shape[:2]
            corners = np.array([[p.x, p.y], [p.x + w, p.y], [p.x, p.y + h], [p.x + w, p.y + h]])
            xy = (corners @ rot.T).min(axis=0)
            rot_poses[pid] = Pose(int(xy[0]), int(xy[1]), (p.k + k) % 4)
        tv, bv, lv, rv = Counter(), Counter(), Counter(), Counter()
        tc, bc, lc, rc = Counter(), Counter(), Counter(), Counter()
        for pid, q in rot_poses.items():
            m = lookup[pid].rotated(q.k)[:, :, 3] > 0
            h, w = m.shape
            rt = _run_length(m[0])
            rb = _run_length(m[-1])
            rl = _run_length(m[:, 0])
            rr = _run_length(m[:, -1])
            if rt >= min_run:
                tv[q.y] += rt
                tc[q.y] += 1
            if rb >= min_run:
                bv[q.y + h] += rb
                bc[q.y + h] += 1
            if rl >= min_run:
                lv[q.x] += rl
                lc[q.x] += 1
            if rr >= min_run:
                rv[q.x + w] += rr
                rc[q.x + w] += 1

        def pick(votes, cnts, span):
            min_cnt = max(4, int(0.16 * (span / max(med_side, 1.0))))
            min_sum = max(36, int(0.10 * span))
            good = [(v, pos) for pos, v in votes.items() if cnts[pos] >= min_cnt and v >= min_sum]
            return max(good)[1] if good else None

        yt, yb = pick(tv, tc, W), pick(bv, bc, W)
        xl, xr = pick(lv, lc, H), pick(rv, rc, H)
        if yt is not None and yb is not None and yb - yt != H:
            if tv[yt] >= bv[yb]:
                yb = None
            else:
                yt = None
        if xl is not None and xr is not None and xr - xl != W:
            if lv[xl] >= rv[xr]:
                xr = None
            else:
                xl = None
        y0 = yt if yt is not None else (yb - H if yb is not None else None)
        x0 = xl if xl is not None else (xr - W if xr is not None else None)
        if y0 is None or x0 is None:
            continue
        kept = {}
        for pid, p in rot_poses.items():
            h, w = lookup[pid].rotated(p.k).shape[:2]
            nx, ny = p.x - x0, p.y - y0
            if 0 <= nx and nx + w <= W and 0 <= ny and ny + h <= H:
                kept[pid] = Pose(nx, ny, p.k)
        walls_cnt = sum(v is not None for v in (yt, yb, xl, xr))
        wall_sum = (
            (tv[yt] if yt is not None else 0)
            + (bv[yb] if yb is not None else 0)
            + (lv[xl] if xl is not None else 0)
            + (rv[xr] if xr is not None else 0)
        )
        cand = (walls_cnt, len(kept), wall_sum, kept)
        if best is None or cand[:3] > best[:3]:
            best = cand
    if best is not None and best[1] >= max(4, int(0.5 * len(poses))):
        return best[3], True
    return poses, False


def _score_and_filter_edges(frags, votes_dict, rotations):
    cache = {(i, k): p.rotated(k) for i, p in enumerate(frags) for k in range(4 if rotations else 1)}
    perim = np.array([sum(len(d) for _, d in contours(p.mask)) for p in frags])
    radii = np.array([0.35 * min(p.mask.shape) for p in frags])
    raw = []
    incident = defaultdict(list)
    for key, v in votes_dict.items():
        i, j, r, tx, ty = key
        a = cache[i, 0]
        b = cache[j, r]
        p = _vertex_to_pose(frags[j], r, np.array([tx, ty]))
        ox, oy = p.x, p.y
        win = _overlap(a, b, ox, oy)
        if win is not None and np.any((win[0][:, :, 3] > 0) & (win[1][:, :, 3] > 0)):
            continue
        pa_list, pb_list, xa_list, ya_list, xb_list, yb_list = [], [], [], [], [], []
        h_a, w_a = a.shape[:2]
        h_b, w_b = b.shape[:2]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x0, y0 = max(0, ox + dx), max(0, oy + dy)
            x1, y1 = min(w_a, ox + dx + w_b), min(h_a, oy + dy + h_b)
            if x1 <= x0 or y1 <= y0:
                continue
            aa = a[y0:y1, x0:x1]
            bb = b[y0 - (oy + dy):y1 - (oy + dy), x0 - (ox + dx):x1 - (ox + dx)]
            yy, xx = np.nonzero((aa[:, :, 3] > 0) & (bb[:, :, 3] > 0))
            if len(yy):
                pa_list.append(aa[yy, xx, :3])
                pb_list.append(bb[yy, xx, :3])
                ya_list.append(yy + y0)
                xa_list.append(xx + x0)
                yb_list.append(yy + y0 - (oy + dy))
                xb_list.append(xx + x0 - (ox + dx))
        if not pa_list:
            continue
        pa = np.concatenate(pa_list, axis=0)
        pb = np.concatenate(pb_list, axis=0)
        length = len(pa)
        if length < 4:
            continue
        cost = float(np.abs(pa.astype(np.int16) - pb.astype(np.int16)).sum()) / (length * 3 * 255)
        ptp_a = float(np.ptp(pa, axis=0).max())
        ptp_b = float(np.ptp(pb, axis=0).max())
        dead_end = max(ptp_a, ptp_b) >= 22.0 and min(ptp_a, ptp_b) < 7.0
        corr = 0.0
        textured = False
        if min(ptp_a, ptp_b) >= 14.0:
            fa = pa.astype(np.float32) - pa.mean(axis=0)
            fb = pb.astype(np.float32) - pb.mean(axis=0)
            corr = float(np.sum(fa * fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-6))
            textured = corr >= 0.60 and cost <= 0.09
        rel = length / max(1, min(perim[i], perim[j]))
        base_s = (length * rel ** 0.4) * (1 + 0.13 * np.log1p(v)) / (0.009 + cost) ** 0.70
        if dead_end:
            base_s *= 0.05
        elif min(ptp_a, ptp_b) >= 14.0 and corr < 0.12:
            base_s *= 0.15
        elif textured:
            base_s *= 1.8 + 1.8 * corr
        cxa = float(np.concatenate(xa_list).mean())
        cya = float(np.concatenate(ya_list).mean())
        cxb_r = float(np.concatenate(xb_list).mean())
        cyb_r = float(np.concatenate(yb_list).mean())
        hj, wj = frags[j].mask.shape
        if r % 4 == 0:
            cxb, cyb = cxb_r, cyb_r
        elif r % 4 == 1:
            cxb, cyb = cyb_r, hj - 1 - cxb_r
        elif r % 4 == 2:
            cxb, cyb = wj - 1 - cxb_r, hj - 1 - cyb_r
        else:
            cxb, cyb = wj - 1 - cyb_r, cxb_r
        idx_c = len(raw)
        flat = max(ptp_a, ptp_b) < 12.0
        raw.append((base_s, v, length, cost, textured, flat, dead_end, cxa, cya, cxb, cyb, key))
        incident[i].append((idx_c, base_s, cxa, cya))
        incident[j].append((idx_c, base_s, cxb, cyb))

    phase1 = []
    all_edges = []
    for idx_c, item in enumerate(raw):
        base_s, v, length, cost, textured, flat, dead_end, cxa, cya, cxb, cyb, key = item
        if dead_end:
            continue
        i, j, r, tx, ty = key
        ri2 = max(36.0, float(radii[i]) ** 2)
        rj2 = max(36.0, float(radii[j]) ** 2)
        riv_i = max(
            (
                s2
                for k2, s2, x2, y2 in incident[i]
                if k2 != idx_c and raw[k2][-1][:2] != (i, j) and (x2 - cxa) ** 2 + (y2 - cya) ** 2 <= ri2
            ),
            default=1e-6,
        )
        riv_j = max(
            (
                s2
                for k2, s2, x2, y2 in incident[j]
                if k2 != idx_c and raw[k2][-1][:2] != (i, j) and (x2 - cxb) ** 2 + (y2 - cyb) ** 2 <= rj2
            ),
            default=1e-6,
        )
        uniq = min(base_s / max(riv_i, 1e-6), base_s / max(riv_j, 1e-6))
        all_edges.append((base_s * min(2.0, max(0.5, uniq)), uniq, textured, flat, length, cost, key))
        if textured and uniq >= 1.04:
            phase1.append((base_s * min(2.5, uniq), *key))
        elif not flat and uniq >= 1.15 and cost <= 0.06:
            phase1.append((base_s * min(2.0, uniq), *key))
        elif flat and uniq >= 1.22 and length >= 14 and v >= 4:
            phase1.append((base_s * min(2.0, uniq), *key))
        elif length >= 45 and cost <= 0.045 and uniq >= 1.08:
            phase1.append((base_s * min(2.2, uniq), *key))
    phase1.sort(reverse=True)
    return phase1, all_edges


def solve_macro_jigsaw(pieces, shape, rotations=True, macro_levels=3, anchor_rounds=20):
    """Assemble low-texture smooth jigsaw fragments via hierarchical macro-components."""
    if len(pieces) < 4:
        return {}, {"algorithm": "macro-jigsaw-v15", "skipped": "too_few_pieces"}

    votes = {}
    for win, bucket in ((16, 24), (24, 14), (12, 24)):
        for v, i, j, r, x, y in propose(pieces, win, rotations, bucket):
            key = (i, j, r, x, y)
            if v > votes.get(key, 0):
                votes[key] = v
    for v, i, j, r, x, y in content_candidates(pieces, k=16, rotations=rotations, neighbors=8):
        key = (i, j, r, x, y)
        if v > votes.get(key, 0):
            votes[key] = v

    phase1, all_edges = _score_and_filter_edges(pieces, votes, rotations)
    comps = {
        i: Component({i: (0, np.zeros(2, dtype=int))}, p.mask.copy(), np.zeros(2, dtype=int))
        for i, p in enumerate(pieces)
    }
    owners = list(range(len(pieces)))
    for _, i, j, r, tx, ty in phase1:
        ai, bi = owners[i], owners[j]
        if ai == bi:
            continue
        a, b = comps[ai], comps[bi]
        ri, ti = a.poses[i]
        rj, tj = b.poses[j]
        rel = (ri + r - rj) % 4
        shift = R[ri] @ np.array([tx, ty]) + ti - R[rel] @ tj
        if len(a.poses) < len(b.poses):
            ai, bi = bi, ai
            a, b = b, a
            rel = (-rel) % 4
            shift = -R[rel] @ shift
        joined = _combine(a, b, rel, shift, shape)
        if joined is not None:
            for q in b.poses:
                owners[q] = ai
            comps[ai] = joined
            del comps[bi]

    def run_zipper():
        merges = 0
        for _ in range(30):
            changed = False
            bvotes = defaultdict(list)
            for sc, uniq, tex, fl, ln, cst, (i, j, r, tx, ty) in all_edges:
                ai, bi = owners[i], owners[j]
                if ai == bi:
                    continue
                if ai > bi:
                    ai, bi = bi, ai
                    i, j = j, i
                    rr = (-r) % 4
                    t_vec = -(R[rr] @ np.array([tx, ty]))
                    r = rr
                else:
                    t_vec = np.array([tx, ty])
                a, b = comps[ai], comps[bi]
                ri, ti = a.poses[i]
                rj, tj = b.poses[j]
                rel = int((ri + r - rj) % 4)
                shift = R[ri] @ t_vec + ti - R[rel] @ tj
                bvotes[ai, bi, rel, int(shift[0]), int(shift[1])].append((sc, i, j))
            c2 = []
            for (ai, bi, rel, sx, sy), items in bvotes.items():
                if len(items) < 2:
                    continue
                iset = {it[1] for it in items}
                jset = {it[2] for it in items}
                if (
                    (len(iset) >= 2 and len(jset) >= 2)
                    or (len(iset) >= 2 and len(comps[bi].poses) == 1)
                    or (len(jset) >= 2 and len(comps[ai].poses) == 1)
                ):
                    c2.append((len(iset) + len(jset), sum(it[0] for it in items), ai, bi, rel, sx, sy))
            c2.sort(reverse=True)
            for _, _, ai, bi, rel, sx, sy in c2:
                if ai not in comps or bi not in comps or ai == bi:
                    continue
                a, b = comps[ai], comps[bi]
                shift = np.array([sx, sy], dtype=int)
                if len(a.poses) < len(b.poses):
                    ai, bi = bi, ai
                    a, b = b, a
                    rel = (-rel) % 4
                    shift = -R[rel] @ shift
                joined = _combine(a, b, rel, shift, shape)
                if joined is not None:
                    for q in b.poses:
                        owners[q] = ai
                    comps[ai] = joined
                    del comps[bi]
                    merges += 1
                    changed = True
            if not changed:
                break
        return merges

    zip_total = run_zipper()
    macro_total = 0
    for _ in range(macro_levels):
        macro_ids = [cid_k for cid_k, c in comps.items() if len(c.poses) >= 2]
        if len(macro_ids) < 2:
            break
        macro_frags = []
        macro_locals = []
        for cid_k in macro_ids:
            c = comps[cid_k]
            sel = [pieces[i] for i in c.poses]
            gp = {pieces[i].id: _vertex_to_pose(pieces[i], r, tv) for i, (r, tv) in c.poses.items()}
            gp_norm, ext = normalize_pose_set(sel, gp)
            rgba, _, _ = render(sel, gp_norm, ext)
            macro_frags.append(Fragment(f"m_{cid_k}", rgba))
            macro_locals.append((cid_k, gp_norm, ext))
        mvotes = {}
        for win, bucket in ((20, 24), (32, 20), (48, 16), (72, 16), (96, 16)):
            for v, a_ix, b_ix, r, x, y in propose(macro_frags, win, rotations, bucket):
                key = (a_ix, b_ix, r, x, y)
                if v > mvotes.get(key, 0):
                    mvotes[key] = v
        for v, a_ix, b_ix, r, x, y in content_candidates(macro_frags, k=24, rotations=rotations, neighbors=8):
            key = (a_ix, b_ix, r, x, y)
            if v > mvotes.get(key, 0):
                mvotes[key] = v
        mp1, mall = _score_and_filter_edges(macro_frags, mvotes, rotations)
        mc = list(mp1) + [
            (sc, *key) for sc, uniq, tex, fl, ln, cst, key in mall if ln >= 32 and cst <= 0.04 and uniq >= 1.03
        ]
        mc.sort(reverse=True)
        merged_macro = 0
        id_to_idx = {p.id: idx for idx, p in enumerate(pieces)}
        for _, a_ix, b_ix, r, tx, ty in mc:
            rep_a_id = next(iter(macro_locals[a_ix][1]))
            rep_b_id = next(iter(macro_locals[b_ix][1]))
            rep_a = id_to_idx[rep_a_id]
            rep_b = id_to_idx[rep_b_id]
            ai, bi = owners[rep_a], owners[rep_b]
            if ai == bi:
                continue
            pa_m = macro_locals[a_ix][1][rep_a_id]
            ha, wa = pieces[rep_a].mask.shape
            va_m = np.array([pa_m.x, pa_m.y]) - (
                np.array([[0, 0], [wa, 0], [0, ha], [wa, ha]]) @ R[pa_m.k].T
            ).min(axis=0)
            pb_m = macro_locals[b_ix][1][rep_b_id]
            hb, wb = pieces[rep_b].mask.shape
            vb_m = np.array([pb_m.x, pb_m.y]) - (
                np.array([[0, 0], [wb, 0], [0, hb], [wb, hb]]) @ R[pb_m.k].T
            ).min(axis=0)
            inv_ka = (-pa_m.k) % 4
            r_ab = (inv_ka + r + pb_m.k) % 4
            t_ab = R[inv_ka] @ (R[r] @ vb_m + np.array([tx, ty]) - va_m)
            a_c, b_c = comps[ai], comps[bi]
            ri, ti = a_c.poses[rep_a]
            rj, tj = b_c.poses[rep_b]
            rel = int((ri + r_ab - rj) % 4)
            shift = R[ri] @ t_ab + ti - R[rel] @ tj
            if len(a_c.poses) < len(b_c.poses):
                ai, bi = bi, ai
                a_c, b_c = b_c, a_c
                rel = (-rel) % 4
                shift = -R[rel] @ shift
            joined = _combine(a_c, b_c, rel, shift, shape)
            if joined is not None:
                for q in b_c.poses:
                    owners[q] = ai
                comps[ai] = joined
                del comps[bi]
                merged_macro += 1
        mz = run_zipper()
        macro_total += merged_macro
        zip_total += mz
        if not merged_macro and not mz:
            break

    largest = max(comps.values(), key=lambda c: len(c.poses))
    poses = {pieces[i].id: _vertex_to_pose(pieces[i], r, tv) for i, (r, tv) in largest.poses.items()}
    poses, _ = normalize_pose_set(pieces, poses)
    if rotations:
        poses = orient_to_canvas(pieces, poses, shape)
    groups_left = [
        normalize_pose_set(
            pieces,
            {pieces[i].id: _vertex_to_pose(pieces[i], r, tv) for i, (r, tv) in c.poses.items()},
        )[0]
        for c in comps.values()
        if c is not largest
    ]
    raw_cands = [(float(sc), *key) for sc, uniq, tex, fl, ln, cst, key in all_edges]
    poses, ac_diag = anchored_complete(pieces, poses, groups_left, raw_cands, shape, rotations, rounds=anchor_rounds)
    poses, wall_locked = snap_to_straight_walls(pieces, poses, shape, rotations)
    poses, holes = exact_holes(pieces, poses, shape, rotations)
    frontier_added = 0
    if wall_locked and len(poses) < len(pieces):
        from shardelix.reconstruction.irregular.frontier import complete_frontier, repair_small_gaps
        poses, fd = complete_frontier(pieces, poses, shape, rotations, rounds=12, wall_locked=True)
        frontier_added = fd.get("frontier_added", 0)
        poses, _ = repair_small_gaps(pieces, poses, shape, rotations)
    diag = {
        "algorithm": "macro-jigsaw-v15",
        "phase1_edges": len(phase1),
        "macro_merges": macro_total,
        "zipper_merges": zip_total,
        "components_remaining": len(comps),
        "wall_locked": wall_locked,
        "exact_holes_filled": holes,
        "frontier_added": frontier_added,
        **ac_diag,
    }
    return poses, diag
