"""Module 4: 2D-LMS, 2D-NLMS, and Noise-Gated 2D-NLMS adaptive denoising."""

from __future__ import annotations

import json
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange

from .config import (
    CACHE_DIR,
    FIGURES_DIR,
    FITS_DIR,
    GNLMS_ETA,
    LMS_DIVERGE_ETA,
    LMS_ETAS,
    NLMS_EPS,
    NLMS_ETA,
    ROIS,
)
from .io_utils import apply_stretch, get_zscale_limits, save_rgb_preview, write_fits
from .metrics import (
    clipped_bg_stats,
    compute_edge_preservation_index,
    compute_post_star_undershoot,
    detect_and_measure_stars,
    evaluate_stage_image,
    extract_roi,
    to_luminance,
)


def lms_pure_python_bench(patch_2d: np.ndarray, eta: float = 1e-2) -> tuple[np.ndarray, float]:
    """Pure Python nested-loop 2D-LMS on a small 2D patch for C++/Numba speed comparison."""
    h, w = patch_2d.shape
    out = patch_2d.copy()
    wt = [0.125] * 8
    t0 = time.perf_counter()
    for y in range(1, h - 1):
        xs = range(1, w - 1) if (y % 2 == 0) else range(w - 2, 0, -1)
        for x in xs:
            p0 = float(patch_2d[y - 1, x - 1])
            p1 = float(patch_2d[y - 1, x])
            p2 = float(patch_2d[y - 1, x + 1])
            p3 = float(patch_2d[y, x - 1])
            p4 = float(patch_2d[y, x + 1])
            p5 = float(patch_2d[y + 1, x - 1])
            p6 = float(patch_2d[y + 1, x])
            p7 = float(patch_2d[y + 1, x + 1])

            y_hat = (
                wt[0] * p0
                + wt[1] * p1
                + wt[2] * p2
                + wt[3] * p3
                + wt[4] * p4
                + wt[5] * p5
                + wt[6] * p6
                + wt[7] * p7
            )
            e = float(patch_2d[y, x]) - y_hat
            out[y, x] = y_hat
            step = eta * e
            wt[0] += step * p0
            wt[1] += step * p1
            wt[2] += step * p2
            wt[3] += step * p3
            wt[4] += step * p4
            wt[5] += step * p5
            wt[6] += step * p6
            wt[7] += step * p7
    dt = time.perf_counter() - t0
    return out, dt


def _estimate_norm_noise(img2d: np.ndarray) -> float:
    """Estimate normalized [0,1] pixel noise sigma via horizontal first-difference MAD."""
    diffs = img2d[::4, 1::4] - img2d[::4, :-1:4]
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med))) * 1.4826 / np.sqrt(2.0)
    return max(mad, 1e-6)


@njit(fastmath=False, cache=True)
def _lms_2d_trace_numba(
    img2d: np.ndarray,
    eta: float,
    use_nlms: bool,
    eps: float,
    gate_sigma: float,
    bin_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run serpentine 2D-LMS / 2D-NLMS / Noise-Gated 2D-NLMS and record MSE & ||W|| trace."""
    h, w = img2d.shape
    out = img2d.copy()
    wt = np.full(8, 0.125, dtype=np.float64)

    total_iters = (h - 2) * (w - 2)
    n_bins = max(1, (total_iters + bin_size - 1) // bin_size)
    mse_bins = np.zeros(n_bins, dtype=np.float64)
    wnorm_bins = np.zeros(n_bins, dtype=np.float64)

    it = 0
    bin_acc_e2 = 0.0
    bin_acc_wn = 0.0
    bin_cnt = 0
    bin_idx = 0
    gate_thr = 3.0 * gate_sigma

    for y in range(1, h - 1):
        even = (y & 1) == 0
        for step_x in range(w - 2):
            x = (1 + step_x) if even else (w - 2 - step_x)

            p0 = float(img2d[y - 1, x - 1])
            p1 = float(img2d[y - 1, x])
            p2 = float(img2d[y - 1, x + 1])
            p3 = float(img2d[y, x - 1])
            p4 = float(img2d[y, x + 1])
            p5 = float(img2d[y + 1, x - 1])
            p6 = float(img2d[y + 1, x])
            p7 = float(img2d[y + 1, x + 1])

            y_hat = (
                wt[0] * p0
                + wt[1] * p1
                + wt[2] * p2
                + wt[3] * p3
                + wt[4] * p4
                + wt[5] * p5
                + wt[6] * p6
                + wt[7] * p7
            )
            d_val = float(img2d[y, x])
            e = d_val - y_hat

            if not np.isfinite(y_hat) or abs(y_hat) > 1e6:
                y_hat = 1e6 if y_hat >= 0 else -1e6
                e = d_val - y_hat

            if gate_sigma > 0.0:
                ratio = abs(e) / max(gate_thr, 1e-9)
                alpha = np.exp(-0.5 * ratio * ratio * ratio * ratio)
                out[y, x] = np.float32(alpha * y_hat + (1.0 - alpha) * d_val)
                update_ok = abs(e) <= gate_thr
            else:
                out[y, x] = np.float32(y_hat)
                update_ok = True

            if update_ok:
                if use_nlms:
                    energy = (
                        p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
                        + p4 * p4 + p5 * p5 + p6 * p6 + p7 * p7
                    )
                    step = (eta / (energy + eps)) * e
                else:
                    step = eta * e

                wt[0] += step * p0
                wt[1] += step * p1
                wt[2] += step * p2
                wt[3] += step * p3
                wt[4] += step * p4
                wt[5] += step * p5
                wt[6] += step * p6
                wt[7] += step * p7

            wn = np.sqrt(
                wt[0] * wt[0]
                + wt[1] * wt[1]
                + wt[2] * wt[2]
                + wt[3] * wt[3]
                + wt[4] * wt[4]
                + wt[5] * wt[5]
                + wt[6] * wt[6]
                + wt[7] * wt[7]
            )
            e2 = min(e * e, 1e6)
            bin_acc_e2 += e2
            bin_acc_wn += min(wn, 1e6)
            bin_cnt += 1
            it += 1

            if bin_cnt == bin_size or it == total_iters:
                mse_bins[bin_idx] = bin_acc_e2 / bin_cnt
                wnorm_bins[bin_idx] = bin_acc_wn / bin_cnt
                bin_idx += 1
                bin_acc_e2 = 0.0
                bin_acc_wn = 0.0
                bin_cnt = 0

    return out, mse_bins[:bin_idx], wnorm_bins[:bin_idx]


@njit(parallel=True, fastmath=False, cache=True)
def _lms_fullframe_strip_numba(
    img2d: np.ndarray,
    eta: float,
    use_nlms: bool,
    eps: float,
    gate_sigma: float,
    n_strips: int = 8,
) -> np.ndarray:
    """Strip-parallel serpentine 2D-LMS / 2D-NLMS / Noise-Gated 2D-NLMS for 102MP."""
    h, w = img2d.shape
    out = img2d.copy()
    strip_h = (h + n_strips - 1) // n_strips
    gate_thr = 3.0 * gate_sigma

    for s in prange(n_strips):
        y_start = max(1, s * strip_h)
        y_end = min(h - 1, (s + 1) * strip_h)
        wt = np.full(8, 0.125, dtype=np.float64)

        for y in range(y_start, y_end):
            even = (y & 1) == 0
            for step_x in range(w - 2):
                x = (1 + step_x) if even else (w - 2 - step_x)

                p0 = float(img2d[y - 1, x - 1])
                p1 = float(img2d[y - 1, x])
                p2 = float(img2d[y - 1, x + 1])
                p3 = float(img2d[y, x - 1])
                p4 = float(img2d[y, x + 1])
                p5 = float(img2d[y + 1, x - 1])
                p6 = float(img2d[y + 1, x])
                p7 = float(img2d[y + 1, x + 1])

                y_hat = (
                    wt[0] * p0
                    + wt[1] * p1
                    + wt[2] * p2
                    + wt[3] * p3
                    + wt[4] * p4
                    + wt[5] * p5
                    + wt[6] * p6
                    + wt[7] * p7
                )
                d_val = float(img2d[y, x])
                e = d_val - y_hat

                if gate_sigma > 0.0:
                    ratio = abs(e) / max(gate_thr, 1e-9)
                    alpha = np.exp(-0.5 * ratio * ratio * ratio * ratio)
                    out[y, x] = np.float32(alpha * y_hat + (1.0 - alpha) * d_val)
                    update_ok = abs(e) <= gate_thr
                else:
                    out[y, x] = np.float32(y_hat)
                    update_ok = True

                if update_ok:
                    if use_nlms:
                        energy = (
                            p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3
                            + p4 * p4 + p5 * p5 + p6 * p6 + p7 * p7
                        )
                        step = (eta / (energy + eps)) * e
                    else:
                        step = eta * e

                    wt[0] += step * p0
                    wt[1] += step * p1
                    wt[2] += step * p2
                    wt[3] += step * p3
                    wt[4] += step * p4
                    wt[5] += step * p5
                    wt[6] += step * p6
                    wt[7] += step * p7

    return out


def _norm_to_unit(
    arr: np.ndarray, scales: list[tuple[float, float]] | None = None
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Linearly map each channel into [0, 1] float32 using global or passed scales."""
    norm = np.empty_like(arr, dtype=np.float32)
    out_scales = []
    for c in range(arr.shape[2]):
        ch = arr[:, :, c]
        if scales is None:
            lo = float(np.min(ch))
            hi = float(np.max(ch))
            span = max(hi - lo, 1e-6)
        else:
            lo, span = scales[c]
        norm[:, :, c] = (ch - lo) / span
        out_scales.append((lo, span))
    return norm, out_scales


def _denorm_from_unit(norm: np.ndarray, scales: list[tuple[float, float]]) -> np.ndarray:
    out = np.empty_like(norm, dtype=np.float32)
    for c, (lo, span) in enumerate(scales):
        out[:, :, c] = norm[:, :, c] * span + lo
    return out


def _eval_roi_lab(
    cand_lab: np.ndarray,
    ref_lab: np.ndarray,
    cand_bg: np.ndarray,
    ref_bg: np.ndarray,
    label: str,
    neb_sub_box: tuple[int, int, int, int] = (400, 900, 580, 980),
) -> dict:
    """Evaluate NRR (on pure dark ROI_bg), FWHM bloat, EPI, and undershoot (on ROI_lms_lab)."""
    _, _, bg_ref_rms = clipped_bg_stats(to_luminance(ref_bg))
    _, _, bg_cand_rms = clipped_bg_stats(to_luminance(cand_bg))
    nrr_pct = (1.0 - bg_cand_rms / max(bg_ref_rms, 1e-8)) * 100.0

    ref_stars = detect_and_measure_stars(ref_lab, (20, 1000, 20, 1000), max_stars=12)
    cand_stars = detect_and_measure_stars(cand_lab, (20, 1000, 20, 1000), max_stars=12)
    fwhm_ref = ref_stars["fwhm_median"]
    fwhm_cand = cand_stars["fwhm_median"]
    fwhm_bloat_pct = (fwhm_cand - fwhm_ref) / max(fwhm_ref, 1e-8) * 100.0

    epi = compute_edge_preservation_index(cand_lab, ref_lab, roi=neb_sub_box)
    undershoot = compute_post_star_undershoot(cand_lab, ref_lab, n_stars=8)

    return {
        "method": label,
        "bg_rms_L": round(float(bg_cand_rms), 3),
        "nrr_pct": round(float(nrr_pct), 2),
        "fwhm_px": round(float(fwhm_cand), 3),
        "fwhm_bloat_pct": round(float(fwhm_bloat_pct), 2),
        "epi": round(float(epi), 4),
        "undershoot_sigma": round(float(undershoot["undershoot_sigma"]), 3),
    }


def run_step4(force: bool = False) -> dict:
    """Execute Step 4 ROI hyperparameter lab, 102MP NLMS/Gated-NLMS full-frame outputs, and plots."""
    t_total_start = time.perf_counter()
    stack_npy_path = CACHE_DIR / "stacked_mle.npy"
    nlms_npy_path = CACHE_DIR / "denoised_nlms.npy"
    meta_path = CACHE_DIR / "step4_meta.json"

    if not force and nlms_npy_path.exists() and meta_path.exists():
        print("[Step 4] Found cached denoised_nlms.npy and step4_meta.json. Skipping compute.")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    stack_rgb = np.load(stack_npy_path)
    full_norm, full_scales = _norm_to_unit(stack_rgb)
    norm_sigmas = [_estimate_norm_noise(full_norm[:, :, c]) for c in range(3)]
    print(f"[Step 4] Estimated normalized per-channel noise sigma: {[round(s, 6) for s in norm_sigmas]}")

    # ---- Experiment A: ROI_lms_lab (1024x1024) + ROI_bg (512x512) Hyperparameter Lab ----
    print("[Step 4] Running Experiment A on ROI_lms_lab (1024x1024) & ROI_bg (512x512)...")
    roi_ref = extract_roi(stack_rgb, ROIS["ROI_lms_lab"]).copy()
    roi_norm, _ = _norm_to_unit(roi_ref, scales=full_scales)
    bg_ref = extract_roi(stack_rgb, ROIS["ROI_bg"]).copy()
    bg_norm, _ = _norm_to_unit(bg_ref, scales=full_scales)

    _, py_dt_256 = lms_pure_python_bench(roi_norm[:256, :256, 1], eta=1e-2)
    extrap_full_py_s = py_dt_256 * ((stack_rgb.shape[0] * stack_rgb.shape[1] * 3) / (256.0 * 256.0))
    print(f"  Pure Python 256x256x1: {py_dt_256:.3f}s -> extrapolated 102MP RGB: {extrap_full_py_s:.1f}s")

    _ = _lms_2d_trace_numba(roi_norm[:64, :64, 1], 1e-2, False, NLMS_EPS, 0.0, 256)

    lab_results = []
    learning_traces = {}
    roi_outputs = {"MLE Stack (No Denoise)": roi_ref}

    def _run_roi_pair(eta: float, use_nlms: bool, use_gate: bool):
        t0 = time.perf_counter()
        out_lab_n = np.empty_like(roi_norm)
        out_bg_n = np.empty_like(bg_norm)
        g_mse, g_wn = None, None
        for c in range(3):
            gsig = norm_sigmas[c] if use_gate else 0.0
            oc, mse_b, wn_b = _lms_2d_trace_numba(roi_norm[:, :, c], eta, use_nlms, NLMS_EPS, gsig, 2048)
            ob, _, _ = _lms_2d_trace_numba(bg_norm[:, :, c], eta, use_nlms, NLMS_EPS, gsig, 2048)
            out_lab_n[:, :, c] = oc
            out_bg_n[:, :, c] = ob
            if c == 1:
                g_mse, g_wn = mse_b, wn_b
        dt = time.perf_counter() - t0
        return (
            _denorm_from_unit(out_lab_n, full_scales),
            _denorm_from_unit(out_bg_n, full_scales),
            g_mse,
            g_wn,
            dt,
        )

    for eta in LMS_ETAS + [LMS_DIVERGE_ETA]:
        lab_adu, bg_adu, g_mse, g_wn, dt = _run_roi_pair(eta, False, False)
        tag = f"2D-LMS (eta={eta:g})" + (" [DIVERGE]" if eta == LMS_DIVERGE_ETA else "")
        learning_traces[tag] = {"mse": g_mse, "wnorm": g_wn, "runtime_s": dt}
        if eta != LMS_DIVERGE_ETA:
            m = _eval_roi_lab(lab_adu, roi_ref, bg_adu, bg_ref, tag)
            m["runtime_s"] = round(dt, 4)
            lab_results.append(m)
            roi_outputs[tag] = lab_adu
            print(f"  {tag:28s}: NRR={m['nrr_pct']:6.2f}%, dFWHM={m['fwhm_bloat_pct']:+6.2f}%, EPI={m['epi']:.4f}, undershoot={m['undershoot_sigma']:.2f}σ")
        else:
            print(f"  {tag:28s}: final_MSE={g_mse[-1]:.3e}, max_||W||={np.max(g_wn):.2f}")

    # Standard 2D-NLMS (Ungated)
    nlms_lab_adu, nlms_bg_adu, g_mse, g_wn, dt_nlms = _run_roi_pair(NLMS_ETA, True, False)
    tag_nlms = f"2D-NLMS (eta={NLMS_ETA})"
    learning_traces[tag_nlms] = {"mse": g_mse, "wnorm": g_wn, "runtime_s": dt_nlms}
    m_nlms = _eval_roi_lab(nlms_lab_adu, roi_ref, nlms_bg_adu, bg_ref, tag_nlms)
    m_nlms["runtime_s"] = round(dt_nlms, 4)
    lab_results.append(m_nlms)
    roi_outputs[tag_nlms] = nlms_lab_adu
    print(f"  {tag_nlms:28s}: NRR={m_nlms['nrr_pct']:6.2f}%, dFWHM={m_nlms['fwhm_bloat_pct']:+6.2f}%, EPI={m_nlms['epi']:.4f}, undershoot={m_nlms['undershoot_sigma']:.2f}σ")

    # Noise-Gated 2D-NLMS (Preserves bright stars & freezes weight update on >3-sigma spikes)
    gnlms_lab_adu, gnlms_bg_adu, g_mse, g_wn, dt_gnlms = _run_roi_pair(GNLMS_ETA, True, True)
    tag_gnlms = f"Noise-Gated 2D-NLMS (eta={GNLMS_ETA})"
    learning_traces[tag_gnlms] = {"mse": g_mse, "wnorm": g_wn, "runtime_s": dt_gnlms}
    m_gnlms = _eval_roi_lab(gnlms_lab_adu, roi_ref, gnlms_bg_adu, bg_ref, tag_gnlms)
    m_gnlms["runtime_s"] = round(dt_gnlms, 4)
    lab_results.append(m_gnlms)
    roi_outputs[tag_gnlms] = gnlms_lab_adu
    print(f"  {tag_gnlms:28s}: NRR={m_gnlms['nrr_pct']:6.2f}%, dFWHM={m_gnlms['fwhm_bloat_pct']:+6.2f}%, EPI={m_gnlms['epi']:.4f}, undershoot={m_gnlms['undershoot_sigma']:.2f}σ")

    # Fixed 3x3 Mean & Gaussian curve
    mean_lab = cv2.blur(roi_ref, (3, 3))
    mean_bg = cv2.blur(bg_ref, (3, 3))
    m_mean = _eval_roi_lab(mean_lab, roi_ref, mean_bg, bg_ref, "Fixed 3x3 Mean Blur")
    lab_results.append(m_mean)
    print(f"  {'Fixed 3x3 Mean Blur':28s}: NRR={m_mean['nrr_pct']:6.2f}%, dFWHM={m_mean['fwhm_bloat_pct']:+6.2f}%, EPI={m_mean['epi']:.4f}")

    best_gauss_diff = np.inf
    matched_gauss_sig = 0.6
    for gsig in [0.5, 0.6, 0.7, 0.9, 1.1]:
        g_lab = cv2.GaussianBlur(roi_ref, (0, 0), sigmaX=gsig, sigmaY=gsig)
        g_bg = cv2.GaussianBlur(bg_ref, (0, 0), sigmaX=gsig, sigmaY=gsig)
        mg = _eval_roi_lab(g_lab, roi_ref, g_bg, bg_ref, f"Gaussian (sigma={gsig})")
        lab_results.append(mg)
        diff = abs(mg["nrr_pct"] - m_gnlms["nrr_pct"])
        if diff < best_gauss_diff:
            best_gauss_diff = diff
            matched_gauss_sig = gsig
            roi_outputs[f"Gaussian (sigma={gsig})"] = g_lab
        print(f"  {mg['method']:28s}: NRR={mg['nrr_pct']:6.2f}%, dFWHM={mg['fwhm_bloat_pct']:+6.2f}%, EPI={mg['epi']:.4f}")

    lms_candidates = [r for r in lab_results if r["method"].startswith("2D-LMS") and r["nrr_pct"] > 0]
    if not lms_candidates:
        lms_candidates = [r for r in lab_results if r["method"].startswith("2D-LMS")]
    best_lms_row = min(lms_candidates, key=lambda r: r["fwhm_bloat_pct"])
    best_lms_eta = float(best_lms_row["method"].split("eta=")[1].split(")")[0])
    print(f"[Step 4] Selected 2D-LMS eta={best_lms_eta}, 2D-NLMS eta={NLMS_ETA}, and Noise-Gated 2D-NLMS for 102MP full-frame.")

    # ---- Experiment B: Full-Frame 102MP RGB Outputs ----
    print("[Step 4] Running Experiment B on full-frame 102MP RGB...")
    _ = _lms_fullframe_strip_numba(full_norm[:64, :64, 1], NLMS_ETA, True, NLMS_EPS, 0.0, 2)

    t_g0 = time.perf_counter()
    full_gauss = cv2.GaussianBlur(stack_rgb, (0, 0), sigmaX=matched_gauss_sig, sigmaY=matched_gauss_sig)
    gauss_dt = time.perf_counter() - t_g0

    t_l0 = time.perf_counter()
    lms_full_norm = np.empty_like(full_norm)
    for c in range(3):
        lms_full_norm[:, :, c] = _lms_fullframe_strip_numba(full_norm[:, :, c], best_lms_eta, False, NLMS_EPS, 0.0, 8)
    full_lms = _denorm_from_unit(lms_full_norm, full_scales)
    lms_dt = time.perf_counter() - t_l0
    del lms_full_norm

    t_n0 = time.perf_counter()
    nlms_full_norm = np.empty_like(full_norm)
    for c in range(3):
        nlms_full_norm[:, :, c] = _lms_fullframe_strip_numba(full_norm[:, :, c], NLMS_ETA, True, NLMS_EPS, 0.0, 8)
    full_nlms = _denorm_from_unit(nlms_full_norm, full_scales)
    nlms_dt = time.perf_counter() - t_n0
    del nlms_full_norm

    t_gn0 = time.perf_counter()
    gnlms_full_norm = np.empty_like(full_norm)
    for c in range(3):
        gnlms_full_norm[:, :, c] = _lms_fullframe_strip_numba(full_norm[:, :, c], GNLMS_ETA, True, NLMS_EPS, norm_sigmas[c], 8)
    full_gnlms = _denorm_from_unit(gnlms_full_norm, full_scales)
    gnlms_dt = time.perf_counter() - t_gn0
    del gnlms_full_norm, full_norm

    np.save(nlms_npy_path, full_gnlms)
    write_fits(FITS_DIR / "step4_denoised_lms.fits", full_lms, {"ETA_LMS": best_lms_eta})
    write_fits(FITS_DIR / "step4_denoised_nlms.fits", full_nlms, {"ETA_NLMS": NLMS_ETA})
    write_fits(FITS_DIR / "step4_denoised_gated_nlms.fits", full_gnlms, {"ETA_GNLM": GNLMS_ETA})
    save_rgb_preview(
        full_gnlms,
        FIGURES_DIR / "step4_final_nlms.png",
        title="Step 4 Final Output: Noise-Gated 2D-NLMS Adaptive Denoised NGC 7000",
    )

    print("[Step 4] Evaluating full-frame 102MP metrics for Gaussian / 2D-LMS / 2D-NLMS / Noise-Gated 2D-NLMS...")
    stack_bg_rms_l = clipped_bg_stats(to_luminance(extract_roi(stack_rgb, ROIS["ROI_bg"])))[2]
    full_metrics = [
        evaluate_stage_image(full_gauss, f"Fixed Gaussian Blur (sigma={matched_gauss_sig})", gauss_dt, reference_for_epi=stack_rgb),
        evaluate_stage_image(full_lms, f"Step 4a: 2D-LMS (eta={best_lms_eta})", lms_dt, reference_for_epi=stack_rgb),
        evaluate_stage_image(full_nlms, f"Step 4b: 2D-NLMS (eta={NLMS_ETA})", nlms_dt, reference_for_epi=stack_rgb),
        evaluate_stage_image(full_gnlms, f"Step 4c: Noise-Gated 2D-NLMS (eta={GNLMS_ETA})", gnlms_dt, reference_for_epi=stack_rgb),
    ]
    for fm in full_metrics:
        fm["full_frame_nrr_pct"] = round((1.0 - float(fm["bg_rms_L"]) / max(stack_bg_rms_l, 1e-8)) * 100.0, 2)

    _plot_step4_figures(learning_traces, lab_results, roi_outputs, matched_gauss_sig, tag_gnlms)

    del stack_rgb, full_gauss, full_lms, full_nlms, full_gnlms
    total_dt = time.perf_counter() - t_total_start

    # Compute convergence step, dark-sky steady-state MSE (dB), and post-star weight recovery length
    trace_summary = {}
    for k, v in learning_traces.items():
        mse_arr = np.asarray(v["mse"], dtype=np.float64)
        wn_arr = np.asarray(v["wnorm"], dtype=np.float64)
        second_half = mse_arr[len(mse_arr) // 2 :]
        steady_mse = float(np.median(second_half))
        steady_db = float(10.0 * np.log10(max(steady_mse, 1e-12)))
        # First bin where rolling median of 5 bins enters within 1.5x of steady-state MSE
        conv_step = None
        if steady_mse < 1e-2:
            for b_i in range(len(mse_arr) - 4):
                if float(np.median(mse_arr[b_i : b_i + 5])) <= 1.5 * steady_mse:
                    conv_step = int(b_i * 2048)
                    break
        # Measure recovery length (in bins -> pixels) after peak weight perturbation
        peak_i = int(np.argmax(wn_arr))
        base_wn = float(np.median(wn_arr[max(0, peak_i - 20) : max(1, peak_i)]))
        rec_px = None
        if peak_i < len(wn_arr) - 1 and wn_arr[peak_i] > base_wn * 1.02:
            for j in range(peak_i + 1, len(wn_arr)):
                if abs(wn_arr[j] - base_wn) <= 0.05 * max(base_wn, 1e-6):
                    rec_px = int((j - peak_i) * 2048)
                    break
        trace_summary[k] = {
            "runtime_s": round(float(v["runtime_s"]), 4),
            "init_mse": float(mse_arr[0]),
            "final_mse": float(mse_arr[-1]),
            "steady_state_mse_db": round(steady_db, 2),
            "convergence_step_px": conv_step,
            "max_wnorm": float(np.max(wn_arr)),
            "recovery_length_px": rec_px,
        }

    summary = {
        "total_runtime_s": round(total_dt, 3),
        "pure_python_256_s": round(py_dt_256, 4),
        "extrapolated_pure_python_102mp_s": round(extrap_full_py_s, 1),
        "numba_nlms_102mp_s": round(gnlms_dt, 3),
        "speedup_python_vs_numba": round(extrap_full_py_s / max(gnlms_dt, 1e-6), 1),
        "best_lms_eta": best_lms_eta,
        "nlms_eta": NLMS_ETA,
        "gnlms_eta": GNLMS_ETA,
        "lms_diverge_eta": LMS_DIVERGE_ETA,
        "matched_gauss_sigma": matched_gauss_sig,
        "lab_ablation_results": lab_results,
        "learning_trace_summary": trace_summary,
        "full_frame_metrics": full_metrics,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Step 4] Completed in {total_dt:.2f}s (102MP Numba Gated-NLMS took {gnlms_dt:.2f}s vs ~{extrap_full_py_s:.0f}s pure Python).")
    return summary


def _rolling_median(arr: np.ndarray, win: int = 7) -> np.ndarray:
    """Compute centered rolling median to expose underlying convergence floor over star spikes."""
    pad = win // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.array([np.median(padded[i : i + win]) for i in range(len(arr))], dtype=np.float64)


def _plot_step4_figures(
    learning_traces: dict,
    lab_results: list[dict],
    roi_outputs: dict,
    matched_gauss_sig: float,
    tag_gnlms: str = "Noise-Gated 2D-NLMS",
) -> None:
    """Create Fig 4-1 (MSE & ||W|| curves), Fig 4-2 (NRR vs dFWHM), Fig 4-3 (1D profile & zoom)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    for label, tr in learning_traces.items():
        mse_raw = np.maximum(tr["mse"], 1e-12)
        is_div = "DIVERGE" in label
        mse_plot = mse_raw if is_div else _rolling_median(mse_raw, win=9)
        mse_db = 10.0 * np.log10(mse_plot)
        steps = np.arange(len(mse_db)) * 2048
        ls = "--" if is_div else ("-." if "NLMS" in label else "-")
        lw = 2.0 if (is_div or "Noise-Gated" in label) else 1.4
        ax1.plot(steps, mse_db, linestyle=ls, linewidth=lw, label=label)
        ax2.plot(steps, np.minimum(tr["wnorm"], 5.0), linestyle=ls, linewidth=lw, label=label)

    ax1.set_xlabel("Iteration Step (Pixels Processed)")
    ax1.set_ylabel("Rolling-Median MSE $10\\log_{10}(\\overline{e^2})$ (dB)")
    ax1.set_title("2D-LMS / NLMS Learning Curves (Stable Floor vs. Divergence)")
    ax1.set_ylim(-82, 65)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left")

    ax2.set_xlabel("Iteration Step (Pixels Processed)")
    ax2.set_ylabel("Filter Weight Norm $\\|W_k\\|_F$ (clipped at 5.0)")
    ax2.set_title("Filter Weight Norm Stability Across Stars & Nebula")
    ax2.set_ylim(0.30, 5.2)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, loc="center right")

    # Add zoomed inset on right panel for stable ||W_k||_F region [0.34, 0.92]
    ax2_in = ax2.inset_axes([0.12, 0.42, 0.50, 0.48])
    for label, tr in learning_traces.items():
        if "DIVERGE" in label:
            continue
        steps = np.arange(len(tr["wnorm"])) * 2048
        ls = "-." if "NLMS" in label else "-"
        ax2_in.plot(steps, tr["wnorm"], linestyle=ls, linewidth=1.2)
    ax2_in.set_ylim(0.34, 0.92)
    ax2_in.set_title("Zoom: Stable Curves", fontsize=7.5)
    ax2_in.tick_params(labelsize=6.5)
    ax2_in.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_1_lms_learning_curves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    gauss_pts = [r for r in lab_results if r["method"].startswith("Gaussian")]
    mean_pts = [r for r in lab_results if "Mean" in r["method"]]
    lms_pts = [r for r in lab_results if r["method"].startswith("2D-LMS")]
    nlms_pts = [r for r in lab_results if r["method"].startswith("2D-NLMS")]
    gnlms_pts = [r for r in lab_results if r["method"].startswith("Noise-Gated")]

    if gauss_pts:
        ax.plot(
            [r["nrr_pct"] for r in gauss_pts],
            [r["fwhm_bloat_pct"] for r in gauss_pts],
            "o--",
            color="#7f7f7f",
            label="Fixed Gaussian Curve ($\\sigma=0.5..1.1$)",
        )
    if mean_pts:
        ax.scatter(
            [r["nrr_pct"] for r in mean_pts],
            [r["fwhm_bloat_pct"] for r in mean_pts],
            marker="X",
            s=110,
            color="#8c564b",
            label="Fixed 3x3 Mean Blur",
        )
    if lms_pts:
        ax.scatter(
            [r["nrr_pct"] for r in lms_pts],
            [r["fwhm_bloat_pct"] for r in lms_pts],
            marker="s",
            s=80,
            color="#1f77b4",
            label="Standard 2D-LMS ($\\eta$ sweep)",
        )
        for r in lms_pts:
            ax.annotate(r["method"].split("eta=")[1].rstrip(")"), (r["nrr_pct"], r["fwhm_bloat_pct"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    if nlms_pts:
        ax.scatter(
            [r["nrr_pct"] for r in nlms_pts],
            [r["fwhm_bloat_pct"] for r in nlms_pts],
            marker="D",
            s=100,
            color="#ff7f0e",
            zorder=4,
            label="2D-NLMS (Ungated)",
        )
    if gnlms_pts:
        ax.scatter(
            [r["nrr_pct"] for r in gnlms_pts],
            [r["fwhm_bloat_pct"] for r in gnlms_pts],
            marker="*",
            s=250,
            color="#d62728",
            zorder=5,
            label="Noise-Gated 2D-NLMS (Optimal)",
        )

    ax.axhline(0.0, color="green", linestyle=":", alpha=0.6)
    ax.set_xlabel("Dark-Sky Noise Reduction Ratio NRR (%)  [Higher is Better ->]")
    ax.set_ylabel("Star FWHM Bloat $\\Delta\\mathrm{FWHM}\\%$  [Closer to 0% is Better ↓]")
    ax.set_title("Denoising vs. Star Sharpness Preservation Trade-Off")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_2_nrr_vs_fwhm_tradeoff.png")
    plt.close(fig)

    ref = roi_outputs["MLE Stack (No Denoise)"]
    ref_lum = to_luminance(ref)
    inner = ref_lum[100:924, 100:924]
    sy_i, sx_i = np.unravel_index(np.argmax(inner), inner.shape)
    sy, sx = int(sy_i + 100), int(sx_i + 100)

    gauss_key = f"Gaussian (sigma={matched_gauss_sig})"
    lms_keys = [k for k in roi_outputs if k.startswith("2D-LMS")]
    best_lms_key = lms_keys[len(lms_keys) // 2] if lms_keys else "2D-LMS (eta=0.01)"
    nlms_key = f"2D-NLMS (eta={NLMS_ETA})"

    show_keys = ["MLE Stack (No Denoise)", gauss_key, best_lms_key, nlms_key, tag_gnlms]
    colors = ["black", "#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]

    fig = plt.figure(figsize=(15, 9.2), dpi=150)
    gs = fig.add_gridspec(3, len(show_keys), height_ratios=[1.05, 0.85, 1.0])
    ax_prof = fig.add_subplot(gs[0, :])
    ax_res = fig.add_subplot(gs[1, :], sharex=ax_prof)

    x_slice = np.arange(max(0, sx - 25), min(ref.shape[1], sx + 26))
    ref_line = ref_lum[sy, x_slice]
    for k, col in zip(show_keys, colors):
        if k not in roi_outputs:
            continue
        lum = to_luminance(roi_outputs[k])
        line = lum[sy, x_slice]
        ax_prof.plot(x_slice - sx, line, linewidth=1.8, color=col, label=k)
        if k != "MLE Stack (No Denoise)":
            ax_res.plot(x_slice - sx, line - ref_line, linewidth=1.6, color=col, label=k)

    ax_prof.set_ylabel("Luminance Intensity (ADU)")
    ax_prof.set_title("1D Intensity Profile Across Bright Star (Peak Preservation Check)")
    ax_prof.grid(alpha=0.3)
    ax_prof.legend(fontsize=8, ncol=3)

    ax_res.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax_res.set_ylim(-250, 150)
    ax_res.set_xlabel("Horizontal Offset from Star Center (pixels)")
    ax_res.set_ylabel("Residual: Denoised - Ref (ADU)")
    ax_res.set_title("Zoomed Background Residual Profile (Downstream Streaking & Ringing Check)")
    ax_res.grid(alpha=0.3)

    ref_lim = get_zscale_limits(ref)
    for idx, k in enumerate(show_keys):
        ax_im = fig.add_subplot(gs[2, idx])
        if k in roi_outputs:
            crop = roi_outputs[k][max(0, sy - 64) : sy + 64, max(0, sx - 64) : sx + 64]
            ax_im.imshow(apply_stretch(crop, limits=ref_lim, asinh_a=0.1))
        ax_im.set_title(k, fontsize=8.5)
        ax_im.axis("off")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_3_1d_profile_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    run_step4(force=False)
