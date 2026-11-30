"""Module 2: Fast star detection, phase-corr + KDTree pairing, and hand-written LSM 6-param affine alignment."""

from __future__ import annotations

import itertools
import json
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import KDTree

from .config import (
    ALIGN_GRID_DIV,
    ALIGN_INLIER_MAD_K,
    CACHE_DIR,
    FIGURES_DIR,
    IMG_H,
    IMG_W,
    ROIS,
)
from .io_utils import apply_stretch, get_zscale_limits
from .metrics import clipped_bg_stats, detect_and_measure_stars


def detect_stars_grid(
    rgb: np.ndarray,
    grid_div: int = ALIGN_GRID_DIV,
    per_tile: int = 35,
) -> np.ndarray:
    """Detect bright, unsaturated stars distributed across a grid_div x grid_div mesh.

    Returns array of shape (K, 3) with columns [x, y, flux], sorted descending by flux.
    """
    green = np.array(rgb[:, :, 1], dtype=np.float32)
    h, w = green.shape
    tile_h = h // grid_div
    tile_w = w // grid_div
    margin = 16
    r_cent = 3  # 7x7 centroid window
    dilate_kernel = np.ones((15, 15), np.uint8)
    yy_off, xx_off = np.mgrid[-r_cent : r_cent + 1, -r_cent : r_cent + 1]

    all_stars = []
    for gy in range(grid_div):
        y0 = gy * tile_h
        y1 = h if gy == grid_div - 1 else (gy + 1) * tile_h
        for gx in range(grid_div):
            x0 = gx * tile_w
            x1 = w if gx == grid_div - 1 else (gx + 1) * tile_w
            tile = green[y0:y1, x0:x1]

            small = cv2.resize(
                tile, (max(8, tile.shape[1] // 16), max(8, tile.shape[0] // 16))
            )
            small = median_filter(small, size=5)
            bg_map = cv2.resize(
                small, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_LINEAR
            )
            sub = tile - bg_map
            _, _, sub_std = clipped_bg_stats(sub[::4, ::4])

            blur = cv2.GaussianBlur(sub, (5, 5), sigmaX=1.3, sigmaY=1.3)
            local_max = cv2.dilate(blur, dilate_kernel)

            peak_mask = (
                (blur == local_max)
                & (blur > 12.0 * max(sub_std, 1e-6))
                & (tile < 45000.0)
            )
            peak_mask[:margin, :] = False
            peak_mask[-margin:, :] = False
            peak_mask[:, :margin] = False
            peak_mask[:, -margin:] = False

            pys, pxs = np.where(peak_mask)
            if len(pys) == 0:
                continue

            pvals = blur[pys, pxs]
            order = np.argsort(-pvals)[: per_tile + 20]
            cnt = 0
            for idx in order:
                py, px = int(pys[idx]), int(pxs[idx])
                win = sub[py - r_cent : py + r_cent + 1, px - r_cent : px + r_cent + 1]
                w_pos = np.maximum(win, 0.0)
                flux = float(np.sum(w_pos))
                # Reject single-pixel hot pixels/cosmic rays
                nb8 = float(np.sum(w_pos[2:5, 2:5]) - w_pos[3, 3])
                if flux <= 0 or nb8 < 0.4 * max(float(w_pos[3, 3]), 1e-6):
                    continue
                cx = float(px + np.sum(xx_off * w_pos) / flux)
                cy = float(py + np.sum(yy_off * w_pos) / flux)
                all_stars.append((x0 + cx, y0 + cy, flux))
                cnt += 1
                if cnt >= per_tile:
                    break

    if not all_stars:
        return np.empty((0, 3), dtype=np.float64)
    arr = np.asarray(all_stars, dtype=np.float64)
    return arr[np.argsort(-arr[:, 2])]


def _triangle_invariants(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute similarity-invariant triangle descriptors (d_mid/d_max, d_min/d_max) + perimeters."""
    n = len(pts)
    feats, triplets, perims = [], [], []
    for i, j, k in itertools.combinations(range(n), 3):
        p0, p1, p2 = pts[i], pts[j], pts[k]
        d01 = np.hypot(p0[0] - p1[0], p0[1] - p1[1])
        d12 = np.hypot(p1[0] - p2[0], p1[1] - p2[1])
        d20 = np.hypot(p2[0] - p0[0], p2[1] - p0[1])
        sides = np.array([d12, d20, d01])
        order = np.argsort(sides)
        d_min, d_mid, d_max = sides[order]
        if d_max < 250.0 or d_min < 80.0 or (d_min / d_max < 0.15):
            continue
        feats.append((d_mid / d_max, d_min / d_max))
        triplets.append(([i, j, k][order[0]], [i, j, k][order[1]], [i, j, k][order[2]]))
        perims.append(d_min + d_mid + d_max)
    return (
        np.asarray(feats, dtype=np.float64),
        np.asarray(triplets, dtype=np.int32),
        np.asarray(perims, dtype=np.float64),
    )


def _solve_affine_normal_eq(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Hand-written LSM solver for 6-parameter 2D affine matrix via Normal Equations."""
    m = len(src_pts)
    cx, cy = IMG_W * 0.5, IMG_H * 0.5
    scale = max(IMG_W, IMG_H) * 0.5

    a_raw = np.zeros((2 * m, 6), dtype=np.float64)
    a_raw[0::2, 0] = src_pts[:, 0]
    a_raw[0::2, 1] = src_pts[:, 1]
    a_raw[0::2, 2] = 1.0
    a_raw[1::2, 3] = src_pts[:, 0]
    a_raw[1::2, 4] = src_pts[:, 1]
    a_raw[1::2, 5] = 1.0
    cond_raw = float(np.linalg.cond(a_raw.T @ a_raw))

    sx = (src_pts[:, 0] - cx) / scale
    sy = (src_pts[:, 1] - cy) / scale
    dx = (dst_pts[:, 0] - cx) / scale
    dy = (dst_pts[:, 1] - cy) / scale

    a_norm = np.zeros((2 * m, 6), dtype=np.float64)
    b_norm = np.zeros(2 * m, dtype=np.float64)
    a_norm[0::2, 0] = sx
    a_norm[0::2, 1] = sy
    a_norm[0::2, 2] = 1.0
    a_norm[1::2, 3] = sx
    a_norm[1::2, 4] = sy
    a_norm[1::2, 5] = 1.0
    b_norm[0::2] = dx
    b_norm[1::2] = dy

    ata = a_norm.T @ a_norm
    atb = a_norm.T @ b_norm
    cond_norm = float(np.linalg.cond(ata))
    theta_norm = np.linalg.solve(ata, atb)

    m_norm = np.array(
        [
            [theta_norm[0], theta_norm[1], theta_norm[2]],
            [theta_norm[3], theta_norm[4], theta_norm[5]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_to_norm = np.array(
        [[1.0 / scale, 0.0, -cx / scale], [0.0, 1.0 / scale, -cy / scale], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_from_norm = np.array(
        [[scale, 0.0, cx], [0.0, scale, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    m_pix = t_from_norm @ m_norm @ t_to_norm
    return m_pix[:2, :], cond_raw, cond_norm


def _apply_affine_pts(m_2x3: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ones = np.ones((len(pts), 1), dtype=np.float64)
    hom = np.hstack([pts, ones])
    return hom @ m_2x3.T


def _estimate_coarse_shift_image(src_rgb: np.ndarray, ref_green_ds: np.ndarray) -> np.ndarray:
    """Fast 16x downsampled green-channel phase correlation for coarse translation."""
    gi = np.array(src_rgb[::16, ::16, 1], dtype=np.float32)
    gi = (gi - np.median(gi)) / max(float(np.std(gi)), 1e-6)
    (dx, dy), _ = cv2.phaseCorrelate(gi, ref_green_ds)
    return np.array([[1.0, 0.0, dx * 16.0], [0.0, 1.0, dy * 16.0]], dtype=np.float64)


def _find_initial_affine_triangle(
    src_stars: np.ndarray, ref_stars: np.ndarray, top_n: int = 40
) -> np.ndarray:
    """Backup coarse affine transform via triangle similarity matching."""
    s_pts = src_stars[:top_n, :2]
    r_pts = ref_stars[:top_n, :2]
    f_src, t_src, p_src = _triangle_invariants(s_pts)
    f_ref, t_ref, p_ref = _triangle_invariants(r_pts)
    tree = KDTree(f_ref)
    dists, idxs = tree.query(f_src, k=4, distance_upper_bound=0.006)

    cand_pairs = []
    for k in range(len(f_src)):
        for d, r_idx in zip(dists[k], idxs[k]):
            if not np.isfinite(d):
                continue
            ratio = p_src[k] / max(p_ref[r_idx], 1e-6)
            if 0.98 <= ratio <= 1.02:
                cand_pairs.append((d, t_src[k], t_ref[r_idx]))
    cand_pairs.sort(key=lambda x: x[0])

    best_inliers = -1
    best_m = None
    ref_tree_all = KDTree(ref_stars[:, :2])
    for _, ts, tr in cand_pairs[:500]:
        a3 = np.hstack([s_pts[ts], np.ones((3, 1))])
        if abs(np.linalg.det(a3)) < 1e2:
            continue
        m_try = np.linalg.solve(a3, r_pts[tr]).T
        sx = np.hypot(m_try[0, 0], m_try[1, 0])
        sy = np.hypot(m_try[0, 1], m_try[1, 1])
        rot_deg = abs(np.degrees(np.arctan2(m_try[1, 0], m_try[0, 0])))
        if not (0.985 <= sx <= 1.015 and 0.985 <= sy <= 1.015 and rot_deg <= 5.0):
            continue
        proj = _apply_affine_pts(m_try, src_stars[:, :2])
        d_all, _ = ref_tree_all.query(proj, distance_upper_bound=8.0)
        n_in = int(np.sum(np.isfinite(d_all)))
        if n_in > best_inliers:
            best_inliers = n_in
            best_m = m_try
        if best_inliers >= 40:
            break
    if best_m is None:
        raise RuntimeError("Both phase correlation and triangle matching failed.")
    return best_m


def _mutual_kdtree_match(
    src_pts: np.ndarray, ref_pts: np.ndarray, ref_tree: KDTree, m_curr: np.ndarray, max_dist: float
) -> tuple[np.ndarray, np.ndarray]:
    """Project src_pts via m_curr and return 1-to-1 matched pairs within max_dist."""
    proj = _apply_affine_pts(m_curr, src_pts)
    dists, r_idxs = ref_tree.query(proj, distance_upper_bound=max_dist)
    valid = np.isfinite(dists)
    best_for_ref: dict[int, tuple[int, float]] = {}
    for s_i in np.where(valid)[0]:
        r_i = int(r_idxs[s_i])
        d = float(dists[s_i])
        if r_i not in best_for_ref or d < best_for_ref[r_i][1]:
            best_for_ref[r_i] = (int(s_i), d)
    if not best_for_ref:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    matched_s = np.array([src_pts[v[0]] for v in best_for_ref.values()], dtype=np.float64)
    matched_r = np.array([ref_pts[k] for k in best_for_ref.keys()], dtype=np.float64)
    return matched_s, matched_r


def align_star_sets_lsm(
    src_stars: np.ndarray,
    ref_stars: np.ndarray,
    m_coarse: np.ndarray | None = None,
) -> dict:
    """Match stars via coarse shift + iterative KDTree, then solve Trimmed LSM."""
    ref_pts = ref_stars[:, :2]
    src_pts = src_stars[:, :2]
    ref_tree = KDTree(ref_pts)

    matched_s, matched_r = np.empty((0, 2)), np.empty((0, 2))
    if m_coarse is not None:
        matched_s, matched_r = _mutual_kdtree_match(src_pts, ref_pts, ref_tree, m_coarse, max_dist=28.0)

    if len(matched_s) < 15:
        m_tri = _find_initial_affine_triangle(src_stars, ref_stars)
        matched_s, matched_r = _mutual_kdtree_match(src_pts, ref_pts, ref_tree, m_tri, max_dist=12.0)

    if len(matched_s) < 6:
        raise RuntimeError(f"Insufficient star matches ({len(matched_s)}) for affine LSM.")

    # Pass 1: Fit initial affine on coarse matches, then re-match all stars tightly (<= 4.0 px)
    m_pass1, _, _ = _solve_affine_normal_eq(matched_s, matched_r)
    matched_s2, matched_r2 = _mutual_kdtree_match(src_pts, ref_pts, ref_tree, m_pass1, max_dist=4.0)
    if len(matched_s2) >= 12:
        matched_s, matched_r = matched_s2, matched_r2

    n_matched_init = len(matched_s)
    m_lsm, cond_raw, cond_norm = _solve_affine_normal_eq(matched_s, matched_r)
    proj1 = _apply_affine_pts(m_lsm, matched_s)
    res1 = np.linalg.norm(proj1 - matched_r, axis=1)

    mad = float(np.median(res1)) * 1.4826
    thresh = max(0.8, ALIGN_INLIER_MAD_K * mad)
    inlier_mask = res1 <= thresh
    if np.sum(inlier_mask) >= 6:
        in_s = matched_s[inlier_mask]
        in_r = matched_r[inlier_mask]
        m_final, cond_raw, cond_norm = _solve_affine_normal_eq(in_s, in_r)
    else:
        in_s, in_r = matched_s, matched_r
        m_final = m_lsm

    proj_final = _apply_affine_pts(m_final, in_s)
    res_vecs = proj_final - in_r
    res_norms = np.linalg.norm(res_vecs, axis=1)
    rmse = float(np.sqrt(np.mean(res_norms**2)))

    tx_only, ty_only = np.mean(in_r - in_s, axis=0)
    m_trans = np.array([[1.0, 0.0, tx_only], [0.0, 1.0, ty_only]], dtype=np.float64)

    center_pt = np.array([[IMG_W * 0.5, IMG_H * 0.5]])
    center_mapped = _apply_affine_pts(m_final, center_pt)[0]
    shift_x = float(center_mapped[0] - center_pt[0, 0])
    shift_y = float(center_mapped[1] - center_pt[0, 1])
    rot_deg = float(np.degrees(np.arctan2(m_final[1, 0], m_final[0, 0])))
    scale_x = float(np.hypot(m_final[0, 0], m_final[1, 0]))
    scale_y = float(np.hypot(m_final[0, 1], m_final[1, 1]))

    return {
        "M_affine": m_final,
        "M_trans": m_trans,
        "n_matched_init": int(n_matched_init),
        "n_inliers": int(len(in_s)),
        "inlier_ratio": float(len(in_s) / max(n_matched_init, 1)),
        "rmse_px": rmse,
        "cond_raw": cond_raw,
        "cond_norm": cond_norm,
        "shift_x": shift_x,
        "shift_y": shift_y,
        "rot_arcmin": rot_deg * 60.0,
        "scale_mean": 0.5 * (scale_x + scale_y),
        "inlier_pts_ref": in_r,
        "residual_vecs": res_vecs,
    }


def _warp_roi_stack(
    mm_cal: np.memmap,
    matrices: list[np.ndarray],
    roi_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Mean-stack a specific ROI across all frames after applying local warp."""
    y0, y1, x0, x1 = roi_box
    rh, rw = y1 - y0, x1 - x0
    acc = np.zeros((rh, rw, 3), dtype=np.float64)
    n = mm_cal.shape[0]
    for i in range(n):
        m = matrices[i].copy()
        m_inv = cv2.invertAffineTransform(m)
        m_local_inv = m_inv.copy()
        m_local_inv[0, 2] += m_inv[0, 0] * x0 + m_inv[0, 1] * y0
        m_local_inv[1, 2] += m_inv[1, 0] * x0 + m_inv[1, 1] * y0
        warped = cv2.warpAffine(
            mm_cal[i],
            m_local_inv,
            (rw, rh),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
        acc += warped
    return (acc / n).astype(np.float32)


def run_step2(force: bool = False) -> dict:
    """Execute full Step 2 star alignment, ablation comparison, and figure generation."""
    t_total_start = time.perf_counter()
    cal_mm_path = CACHE_DIR / "calibrated_lights.dat"
    step1_meta_path = CACHE_DIR / "step1_meta.json"
    aln_mm_path = CACHE_DIR / "aligned_lights.dat"
    meta_path = CACHE_DIR / "step2_meta.json"

    if not force and aln_mm_path.exists() and meta_path.exists():
        print("[Step 2] Found cached aligned_lights.dat and step2_meta.json. Skipping compute.")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(step1_meta_path, "r", encoding="utf-8") as f:
        s1_meta = json.load(f)
    n_lights = s1_meta["n_lights"]
    filenames = [r["filename"] for r in s1_meta["frame_records"]]

    mm_cal = np.memmap(cal_mm_path, dtype=np.float32, mode="r", shape=(n_lights, IMG_H, IMG_W, 3))
    mm_aln = np.memmap(aln_mm_path, dtype=np.float32, mode="w+", shape=(n_lights, IMG_H, IMG_W, 3))

    t_ref0 = time.perf_counter()
    ref_stars = detect_stars_grid(mm_cal[0], per_tile=45)
    ref_green_ds = np.array(mm_cal[0, ::16, ::16, 1], dtype=np.float32)
    ref_green_ds = (ref_green_ds - np.median(ref_green_ds)) / max(float(np.std(ref_green_ds)), 1e-6)
    mm_aln[0] = mm_cal[0]
    ref_dt = time.perf_counter() - t_ref0
    print(f"[Step 2] Reference {filenames[0]}: detected {len(ref_stars)} stars in {ref_dt:.2f}s")

    frame_records = [
        {
            "index": 0,
            "filename": filenames[0],
            "n_stars": int(len(ref_stars)),
            "n_inliers": int(len(ref_stars)),
            "inlier_ratio": 1.0,
            "rmse_px": 0.0,
            "shift_x": 0.0,
            "shift_y": 0.0,
            "rot_arcmin": 0.0,
            "scale_mean": 1.0,
            "cond_raw": 1.0,
            "cond_norm": 1.0,
            "runtime_s": round(ref_dt, 3),
        }
    ]
    affine_mats = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)]
    trans_mats = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)]
    ident_mats = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64) for _ in range(n_lights)]
    quiver_samples = {}

    for idx in range(1, n_lights):
        t_f0 = time.perf_counter()
        stars = detect_stars_grid(mm_cal[idx], per_tile=35)
        m_coarse = _estimate_coarse_shift_image(mm_cal[idx], ref_green_ds)
        res = align_star_sets_lsm(stars, ref_stars, m_coarse=m_coarse)
        m_aff = res["M_affine"]
        warped = cv2.warpAffine(
            mm_cal[idx],
            m_aff,
            (IMG_W, IMG_H),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
        mm_aln[idx] = warped
        dt = time.perf_counter() - t_f0

        affine_mats.append(m_aff)
        trans_mats.append(res["M_trans"])
        if idx in (n_lights // 2, n_lights - 1):
            quiver_samples[filenames[idx]] = (res["inlier_pts_ref"], res["residual_vecs"])

        rec = {
            "index": idx,
            "filename": filenames[idx],
            "n_stars": int(len(stars)),
            "n_inliers": res["n_inliers"],
            "inlier_ratio": round(res["inlier_ratio"], 4),
            "rmse_px": round(res["rmse_px"], 4),
            "shift_x": round(res["shift_x"], 3),
            "shift_y": round(res["shift_y"], 3),
            "rot_arcmin": round(res["rot_arcmin"], 4),
            "scale_mean": round(res["scale_mean"], 7),
            "cond_raw": res["cond_raw"],
            "cond_norm": round(res["cond_norm"], 3),
            "runtime_s": round(dt, 3),
        }
        frame_records.append(rec)
        print(
            f"  [{idx+1:2d}/{n_lights}] {filenames[idx]}: inliers={res['n_inliers']}/{res['n_matched_init']}, "
            f"RMSE={res['rmse_px']:.3f}px, shift=({res['shift_x']:+.1f},{res['shift_y']:+.1f}), "
            f"rot={res['rot_arcmin']:+.2f}', dt={dt:.2f}s"
        )

    mm_aln.flush()
    del mm_aln

    print("[Step 2] Running corner & center FWHM ablation (Unaligned vs Translation vs 6-Param Affine)...")
    ablation_summary = {}
    corner_crops_for_plot = {}
    for mode_name, mats in [
        ("Unaligned", ident_mats),
        ("2-Param Translation LSM", trans_mats),
        ("6-Param Affine LSM", affine_mats),
    ]:
        c_stack = _warp_roi_stack(mm_cal, mats, ROIS["ROI_stars_center"])
        c_m = detect_and_measure_stars(
            c_stack, (0, c_stack.shape[0], 0, c_stack.shape[1]), max_stars=15
        )
        corner_fwhms, corner_eccs = [], []
        for cname, cbox in ROIS["ROI_stars_corners"].items():
            k_stack = _warp_roi_stack(mm_cal, mats, cbox)
            if cname == "TL":
                corner_crops_for_plot[mode_name] = k_stack[400:700, 400:700].copy()
            km = detect_and_measure_stars(
                k_stack, (0, k_stack.shape[0], 0, k_stack.shape[1]), max_stars=8
            )
            if km["n_stars"] > 0 and not np.isnan(km["fwhm_median"]):
                corner_fwhms.append(km["fwhm_median"])
                corner_eccs.append(km["ecc_median"])
        ablation_summary[mode_name] = {
            "center_fwhm_px": round(float(c_m["fwhm_median"]), 3),
            "center_ecc": round(float(c_m["ecc_median"]), 3),
            "corner_fwhm_px": round(float(np.mean(corner_fwhms)) if corner_fwhms else np.nan, 3),
            "corner_ecc": round(float(np.mean(corner_eccs)) if corner_eccs else np.nan, 3),
        }
        print(f"  {mode_name:24s} -> {ablation_summary[mode_name]}")

    del mm_cal
    total_dt = time.perf_counter() - t_total_start

    _plot_step2_figures(frame_records, quiver_samples, corner_crops_for_plot)

    summary = {
        "total_runtime_s": round(total_dt, 3),
        "mean_rmse_px": round(float(np.mean([r["rmse_px"] for r in frame_records[1:]])), 4),
        "mean_cond_raw": float(np.mean([r["cond_raw"] for r in frame_records[1:]])),
        "mean_cond_norm": round(float(np.mean([r["cond_norm"] for r in frame_records[1:]])), 3),
        "frame_records": frame_records,
        "ablation_summary": ablation_summary,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Step 2] Completed in {total_dt:.2f}s (mean RMSE={summary['mean_rmse_px']:.4f} px).")
    return summary


def _plot_step2_figures(
    frame_records: list[dict],
    quiver_samples: dict,
    corner_crops: dict,
) -> None:
    """Create Fig 2-1 (drift & rotation), Fig 2-2 (residual quiver), Fig 2-3 (corner zoom)."""
    names = [r["filename"].replace(".RAF", "") for r in frame_records]
    dxs = [r["shift_x"] for r in frame_records]
    dys = [r["shift_y"] for r in frame_records]
    rots = [r["rot_arcmin"] for r in frame_records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    sc = ax1.scatter(dxs, dys, c=range(len(names)), cmap="viridis", s=60, zorder=3)
    ax1.plot(dxs, dys, "-", color="gray", alpha=0.6, zorder=2)
    for i, txt in enumerate(names):
        if i == 0:
            ax1.annotate(txt, (dxs[i], dys[i]), fontsize=8, xytext=(-52, 6), textcoords="offset points")
        elif i in (11, 12, 15):
            ax1.annotate(txt, (dxs[i], dys[i]), fontsize=8, xytext=(5, 4), textcoords="offset points")
    ax1.margins(x=0.12, y=0.10)
    ax1.set_xlabel("Horizontal Shift $\\Delta x$ (pixels)")
    ax1.set_ylabel("Vertical Shift $\\Delta y$ (pixels)")
    ax1.set_title("Tracker Drift Trajectory Across 16 Frames")
    ax1.grid(alpha=0.3)
    plt.colorbar(sc, ax=ax1, label="Frame Index")

    ax2.plot(range(len(rots)), rots, "s-", color="#d62728", linewidth=2)
    ax2.axhline(0.0, color="gray", linestyle="--")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax2.set_ylabel("Field Rotation $\\Delta \\phi$ (arcmin)")
    ax2.set_title("Polar Alignment Field Rotation Sequence")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_1_alignment_trajectory.png")
    plt.close(fig)

    if quiver_samples:
        fig, axes = plt.subplots(1, len(quiver_samples), figsize=(6.5 * len(quiver_samples), 5), dpi=150)
        if len(quiver_samples) == 1:
            axes = [axes]
        for ax, (fname, (pts, vecs)) in zip(axes, quiver_samples.items()):
            rmse = float(np.sqrt(np.mean(np.sum(vecs**2, axis=1))))
            q = ax.quiver(
                pts[:, 0],
                pts[:, 1],
                vecs[:, 0],
                vecs[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1.0 / 500.0,
                color="#1f77b4",
                width=0.003,
            )
            ax.quiverkey(q, 0.85, 1.03, 0.5, "0.5 px (x500)", labelpos="E", coordinates="axes")
            ax.set_xlim(0, IMG_W)
            ax.set_ylim(IMG_H, 0)
            ax.set_title(f"{fname} Residuals (RMSE={rmse:.3f} px)", fontsize=10)
            ax.set_xlabel("X (px)")
            ax.set_ylabel("Y (px)")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig2_2_residual_quiver.png")
        plt.close(fig)

    if corner_crops:
        ref_key = "6-Param Affine LSM" if "6-Param Affine LSM" in corner_crops else next(iter(corner_crops))
        ref_lim = get_zscale_limits(corner_crops[ref_key])
        fig, axes = plt.subplots(1, len(corner_crops), figsize=(4.5 * len(corner_crops), 4.5), dpi=150)
        for ax, (mode, crop) in zip(axes, corner_crops.items()):
            st = apply_stretch(crop, limits=ref_lim, asinh_a=0.05)
            ax.imshow(st)
            ax.set_title(mode, fontsize=10)
            ax.axis("off")
        fig.suptitle("Step 2 Extreme Top-Left Corner Star Alignment Comparison (300x300, Unified Stretch)", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig2_3_corner_alignment_ablation.png")
        plt.close(fig)


if __name__ == "__main__":
    run_step2(force=False)
