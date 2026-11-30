"""Unified evaluation metrics for all 4 preprocessing stages and Siril comparison."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from astropy.stats import sigma_clipped_stats as astropy_sigma_clipped
from photutils.detection import DAOStarFinder
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

from .config import ROIS


def to_luminance(img: np.ndarray) -> np.ndarray:
    """Convert (H, W, 3) RGB float32 image to Rec.709 luminance (H, W)."""
    if img.ndim == 2:
        return img
    return (
        0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    ).astype(np.float32)


def extract_roi(img: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = roi
    return img[y0:y1, x0:x1]


def clipped_bg_stats(patch: np.ndarray, sigma: float = 3.0) -> tuple[float, float, float]:
    """Return (mean, median, std) after iterative sigma-clipping (excludes field stars)."""
    mean, median, std = astropy_sigma_clipped(patch, sigma=sigma, maxiters=5)
    mad = float(np.median(np.abs(patch - median))) * 1.4826
    return float(mean), float(median), float(std if std > 0 else mad)


def compute_background_rms(
    img: np.ndarray, roi_bg: tuple[int, int, int, int] = ROIS["ROI_bg"]
) -> dict[str, float]:
    """Measure background mean and RMS in ROI_bg per channel and luminance."""
    patch = extract_roi(img, roi_bg)
    res: dict[str, float] = {}
    if patch.ndim == 2:
        mean, med, std = clipped_bg_stats(patch)
        res["bg_mean_L"] = mean
        res["bg_med_L"] = med
        res["bg_rms_L"] = std
        return res

    names = ["R", "G", "B"]
    for idx, ch in enumerate(names):
        mean, med, std = clipped_bg_stats(patch[:, :, idx])
        res[f"bg_mean_{ch}"] = mean
        res[f"bg_med_{ch}"] = med
        res[f"bg_rms_{ch}"] = std
    lum = to_luminance(patch)
    mean, med, std = clipped_bg_stats(lum)
    res["bg_mean_L"] = mean
    res["bg_med_L"] = med
    res["bg_rms_L"] = std
    return res


def compute_vignetting_nonuniformity(
    img: np.ndarray, box_size: int = 1024, margin: int = 200
) -> dict[str, float]:
    """Measure center-to-corner background flatness error (%)."""
    lum = to_luminance(img)
    h, w = lum.shape
    cy0, cy1 = h // 2 - box_size // 2, h // 2 + box_size // 2
    cx0, cx1 = w // 2 - box_size // 2, w // 2 + box_size // 2
    _, med_center, _ = clipped_bg_stats(lum[cy0:cy1, cx0:cx1])

    corner_boxes = [
        (margin, margin + box_size, margin, margin + box_size),
        (margin, margin + box_size, w - margin - box_size, w - margin),
        (h - margin - box_size, h - margin, margin, margin + box_size),
        (h - margin - box_size, h - margin, w - margin - box_size, w - margin),
    ]
    corner_meds = []
    for y0, y1, x0, x1 in corner_boxes:
        _, m, _ = clipped_bg_stats(lum[y0:y1, x0:x1])
        corner_meds.append(m)
    mean_corner = float(np.mean(corner_meds))
    denom = abs(med_center) if abs(med_center) > 1e-6 else 1.0
    nonuniformity_pct = (med_center - mean_corner) / denom * 100.0
    return {
        "center_bg_med": med_center,
        "corner_bg_med": mean_corner,
        "vignetting_nonuniformity_pct": float(nonuniformity_pct),
    }


def compute_hotpixel_metrics(
    cal_cfa: np.ndarray,
    hot_coords: tuple[np.ndarray, np.ndarray],
    roi_bg: tuple[int, int, int, int] = ROIS["ROI_bg"],
) -> dict[str, float]:
    """Evaluate hot-pixel residual RMSE and outlier counts on a calibrated CFA image."""
    ys, xs = hot_coords
    h, w = cal_cfa.shape
    # Sample up to 50,000 hot pixels away from borders for speed
    valid = (ys >= 3) & (ys < h - 3) & (xs >= 3) & (xs < w - 3)
    ys, xs = ys[valid], xs[valid]
    if len(ys) > 50000:
        step = len(ys) // 50000
        ys, xs = ys[::step], xs[::step]

    # Compare hot pixel against its 8 same-color Bayer neighbors (±2 pixels)
    nb_vals = np.stack(
        [
            cal_cfa[ys - 2, xs],
            cal_cfa[ys + 2, xs],
            cal_cfa[ys, xs - 2],
            cal_cfa[ys, xs + 2],
            cal_cfa[ys - 2, xs - 2],
            cal_cfa[ys - 2, xs + 2],
            cal_cfa[ys + 2, xs - 2],
            cal_cfa[ys + 2, xs + 2],
        ],
        axis=0,
    )
    local_med = np.median(nb_vals, axis=0)
    diffs = cal_cfa[ys, xs] - local_med
    hot_rmse = float(np.sqrt(np.mean(diffs**2)))

    bg_patch = extract_roi(cal_cfa, roi_bg)
    _, bg_med, bg_std = clipped_bg_stats(bg_patch)
    high_outliers = int(np.sum(bg_patch > bg_med + 5.0 * bg_std))
    low_outliers = int(np.sum(bg_patch < bg_med - 3.0 * bg_std))
    return {
        "hot_pixel_rmse": hot_rmse,
        "bg_high_outliers_5sig": high_outliers,
        "bg_low_outliers_3sig": low_outliers,
        "cfa_bg_rms": bg_std,
    }


def _fit_2d_gaussian(cutout: np.ndarray) -> tuple[float, float, float] | None:
    """Fit rotated 2D elliptical Gaussian to a star cutout; return (fwhm_avg, ecc, r2)."""
    ch, cw = cutout.shape
    yy, xx = np.mgrid[0:ch, 0:cw]
    bg0 = float(np.percentile(cutout, 15))
    amp0 = float(np.max(cutout) - bg0)
    if amp0 <= 0:
        return None
    cy0, cx0 = ch / 2.0, cw / 2.0
    p0 = np.array([amp0, cx0, cy0, 2.0, 2.0, 0.0, bg0], dtype=np.float64)
    lb = np.array([0.0, 1.0, 1.0, 0.4, 0.4, -np.pi / 2, -np.inf])
    ub = np.array([amp0 * 3.0 + 1.0, cw - 2.0, ch - 2.0, ch / 2.0, cw / 2.0, np.pi / 2, np.inf])

    data = cutout.ravel().astype(np.float64)

    def resid(p):
        amp, x0, y0, sx, sy, theta, bg = p
        dx = xx - x0
        dy = yy - y0
        ct, st = np.cos(theta), np.sin(theta)
        xr = ct * dx + st * dy
        yr = -st * dx + ct * dy
        model = bg + amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
        return model.ravel() - data

    res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=80)
    if not res.success:
        return None
    _, _, _, sx, sy, _, _ = res.x
    s_min, s_max = min(sx, sy), max(sx, sy)
    fwhm_avg = 2.354820045 * 0.5 * (sx + sy)
    ecc = float(np.sqrt(max(0.0, 1.0 - (s_min / max(s_max, 1e-6)) ** 2)))
    ss_res = float(np.sum(res.fun**2))
    ss_tot = float(np.sum((data - np.mean(data)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(fwhm_avg), ecc, float(r2)


def detect_and_measure_stars(
    img: np.ndarray,
    roi_box: tuple[int, int, int, int],
    max_stars: int = 20,
    sat_limit: float | None = None,
    box_radius: int = 9,
) -> dict[str, float]:
    """Detect unsaturated stars in roi_box and compute median/mean FWHM and eccentricity."""
    lum = to_luminance(img)
    patch = extract_roi(lum, roi_box)
    _, med, std = clipped_bg_stats(patch)
    if std <= 0:
        return {"n_stars": 0, "fwhm_median": np.nan, "fwhm_mean": np.nan, "ecc_median": np.nan}

    # Estimate smooth local background via large median filter (downsampled) for clean DAOStarFinder
    small_bg = cv2.resize(patch, (max(8, patch.shape[1] // 16), max(8, patch.shape[0] // 16)))
    small_bg = median_filter(small_bg, size=7)
    bg_map = cv2.resize(small_bg, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
    sub = patch - bg_map
    _, _, sub_std = clipped_bg_stats(sub)

    finder = DAOStarFinder(fwhm=4.0, threshold=16.0 * max(sub_std, 1e-6), exclude_border=True)
    tbl = finder(sub)
    if tbl is None or len(tbl) == 0:
        return {"n_stars": 0, "fwhm_median": np.nan, "fwhm_mean": np.nan, "ecc_median": np.nan}

    x_key = "x_centroid" if "x_centroid" in tbl.colnames else "xcentroid"
    y_key = "y_centroid" if "y_centroid" in tbl.colnames else "ycentroid"
    x_arr = np.asarray(tbl[x_key], dtype=np.float64)
    y_arr = np.asarray(tbl[y_key], dtype=np.float64)

    # Filter out saturated and overly faint stars; pick bright-but-unsaturated ones
    peaks = np.asarray(tbl["peak"], dtype=np.float64)
    if sat_limit is None:
        # Heuristic: avoid top 2% extreme saturated stars
        sat_thresh = np.percentile(patch, 99.98) * 0.95
        if sat_thresh > 40000:
            sat_limit = 50000.0
        else:
            sat_limit = np.inf
    mask = (
        (x_arr > box_radius + 2)
        & (x_arr < patch.shape[1] - box_radius - 2)
        & (y_arr > box_radius + 2)
        & (y_arr < patch.shape[0] - box_radius - 2)
        & (peaks + med < sat_limit)
    )

    if not np.any(mask):
        return {"n_stars": 0, "fwhm_median": np.nan, "fwhm_mean": np.nan, "ecc_median": np.nan}

    x_sel = x_arr[mask]
    y_sel = y_arr[mask]
    flux_sel = np.asarray(tbl["flux"], dtype=np.float64)[mask]

    # Sort descending by flux and pick top candidates
    order = np.argsort(-flux_sel)[: max_stars * 2]

    fwhms, eccs = [], []
    for idx_s in order:
        cx = int(round(x_sel[idx_s]))
        cy = int(round(y_sel[idx_s]))
        cut = patch[cy - box_radius : cy + box_radius + 1, cx - box_radius : cx + box_radius + 1]
        fit = _fit_2d_gaussian(cut)
        if fit is None:
            continue
        fwhm, ecc, r2 = fit
        if r2 >= 0.80 and 1.2 <= fwhm <= 18.0:
            fwhms.append(fwhm)
            eccs.append(ecc)
        if len(fwhms) >= max_stars:
            break

    if not fwhms:
        return {"n_stars": 0, "fwhm_median": np.nan, "fwhm_mean": np.nan, "ecc_median": np.nan}
    return {
        "n_stars": len(fwhms),
        "fwhm_median": float(np.median(fwhms)),
        "fwhm_mean": float(np.mean(fwhms)),
        "ecc_median": float(np.median(eccs)),
    }


def compute_corner_star_metrics(img: np.ndarray, max_per_corner: int = 8) -> dict[str, float]:
    """Measure average FWHM and eccentricity across all 4 image corners."""
    fwhms, eccs = [], []
    total_stars = 0
    for box in ROIS["ROI_stars_corners"].values():
        m = detect_and_measure_stars(img, box, max_stars=max_per_corner)
        if m["n_stars"] > 0 and not np.isnan(m["fwhm_median"]):
            fwhms.append(m["fwhm_median"])
            eccs.append(m["ecc_median"])
            total_stars += m["n_stars"]
    if not fwhms:
        return {"corner_n_stars": 0, "corner_fwhm_median": np.nan, "corner_ecc_median": np.nan}
    return {
        "corner_n_stars": total_stars,
        "corner_fwhm_median": float(np.mean(fwhms)),
        "corner_ecc_median": float(np.mean(eccs)),
    }


def compute_extended_nebula_snr(
    img: np.ndarray,
    roi_nebula: tuple[int, int, int, int] = ROIS["ROI_nebula"],
    roi_bg: tuple[int, int, int, int] = ROIS["ROI_bg"],
) -> dict[str, float]:
    """Compute extended nebula SNR and CNR (Cygnus Wall vs Gulf of Mexico LDN 935)."""
    neb_patch = extract_roi(img, roi_nebula)
    bg_patch = extract_roi(img, roi_bg)

    res: dict[str, float] = {}
    if neb_patch.ndim == 2:
        neb_mean, neb_med, _ = clipped_bg_stats(neb_patch)
        bg_mean, bg_med, bg_std = clipped_bg_stats(bg_patch)
        res["snr_nebula_L"] = float((neb_med - bg_med) / max(bg_std, 1e-8))
        res["cnr_L"] = float(abs(neb_mean - bg_mean) / max(bg_std, 1e-8))
        return res

    for idx, ch in enumerate(["R", "G", "B"]):
        neb_mean, neb_med, _ = clipped_bg_stats(neb_patch[:, :, idx])
        bg_mean, bg_med, bg_std = clipped_bg_stats(bg_patch[:, :, idx])
        res[f"snr_nebula_{ch}"] = float((neb_med - bg_med) / max(bg_std, 1e-8))
        res[f"cnr_{ch}"] = float(abs(neb_mean - bg_mean) / max(bg_std, 1e-8))

    neb_lum = to_luminance(neb_patch)
    bg_lum = to_luminance(bg_patch)
    neb_mean, neb_med, _ = clipped_bg_stats(neb_lum)
    bg_mean, bg_med, bg_std = clipped_bg_stats(bg_lum)
    res["snr_nebula_L"] = float((neb_med - bg_med) / max(bg_std, 1e-8))
    res["cnr_L"] = float(abs(neb_mean - bg_mean) / max(bg_std, 1e-8))
    return res


def compute_edge_preservation_index(
    denoised: np.ndarray,
    reference: np.ndarray,
    roi: tuple[int, int, int, int] = ROIS["ROI_nebula"],
) -> float:
    """Sobel gradient magnitude correlation between denoised and reference image in ROI."""
    d_lum = to_luminance(extract_roi(denoised, roi))
    r_lum = to_luminance(extract_roi(reference, roi))

    gx_d = cv2.Sobel(d_lum, cv2.CV_32F, 1, 0, ksize=3)
    gy_d = cv2.Sobel(d_lum, cv2.CV_32F, 0, 1, ksize=3)
    mag_d = np.hypot(gx_d, gy_d).ravel()

    gx_r = cv2.Sobel(r_lum, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(r_lum, cv2.CV_32F, 0, 1, ksize=3)
    mag_r = np.hypot(gx_r, gy_r).ravel()

    mag_d_c = mag_d - np.mean(mag_d)
    mag_r_c = mag_r - np.mean(mag_r)
    denom = np.sqrt(np.sum(mag_d_c**2) * np.sum(mag_r_c**2))
    if denom < 1e-12:
        return 1.0
    return float(np.sum(mag_d_c * mag_r_c) / denom)


def compute_post_star_undershoot(
    denoised_roi: np.ndarray,
    ref_roi: np.ndarray,
    n_stars: int = 8,
) -> dict[str, float]:
    """Check serpentine-aware downstream pixels after bright stars for asymmetric dark streaking.

    Even rows scan left-to-right (downstream = +4..+16 px), odd rows scan right-to-left
    (downstream = -16..-4 px). Compares median downstream residual minus median upstream
    residual so symmetric low-pass filters (e.g. Gaussian) are not penalized for smoothing
    random positive noise spikes.
    """
    d_lum = to_luminance(denoised_roi)
    r_lum = to_luminance(ref_roi)
    _, bg_med, bg_std = clipped_bg_stats(r_lum)

    finder = DAOStarFinder(fwhm=4.0, threshold=25.0 * max(bg_std, 1e-6), exclude_border=True)
    tbl = finder(r_lum - bg_med)
    if tbl is None or len(tbl) == 0:
        return {"undershoot_sigma": 0.0, "max_undershoot_drop": 0.0}

    x_key = "x_centroid" if "x_centroid" in tbl.colnames else "xcentroid"
    y_key = "y_centroid" if "y_centroid" in tbl.colnames else "ycentroid"
    x_arr = np.asarray(tbl[x_key], dtype=np.float64)
    y_arr = np.asarray(tbl[y_key], dtype=np.float64)
    order = np.argsort(-np.asarray(tbl["peak"]))[:n_stars]
    h, w = r_lum.shape
    asym_drops = []
    for idx_s in order:
        cx, cy = int(round(x_arr[idx_s])), int(round(y_arr[idx_s]))
        if cx - 18 < 0 or cx + 18 >= w or cy - 1 < 0 or cy + 2 >= h:
            continue
        diff_row = d_lum[cy, :] - r_lum[cy, :]
        if (cy & 1) == 0:
            # Left-to-right scan: downstream is right, upstream is left
            down = diff_row[cx + 4 : cx + 16]
            up = diff_row[cx - 16 : cx - 4]
        else:
            # Right-to-left scan: downstream is left, upstream is right
            down = diff_row[cx - 16 : cx - 4]
            up = diff_row[cx + 4 : cx + 16]
        # Asymmetric dark streaking: downstream drops below upstream
        asym = float(np.min(down) - np.median(up))
        asym_drops.append(asym)
    if not asym_drops:
        return {"undershoot_sigma": 0.0, "max_undershoot_drop": 0.0}
    worst = float(np.min(asym_drops))
    return {
        "undershoot_sigma": float(abs(min(0.0, worst)) / max(bg_std, 1e-8)),
        "max_undershoot_drop": worst,
    }


def evaluate_stage_image(
    img: np.ndarray,
    label: str,
    runtime_s: float = 0.0,
    reference_for_epi: np.ndarray | None = None,
) -> dict[str, float | str]:
    """Compute standardized metrics dictionary for Table A / Table B reporting."""
    bg = compute_background_rms(img)
    vig = compute_vignetting_nonuniformity(img)
    neb = compute_extended_nebula_snr(img)
    center_stars = detect_and_measure_stars(img, ROIS["ROI_stars_center"], max_stars=15)
    corner_stars = compute_corner_star_metrics(img, max_per_corner=6)

    out: dict[str, float | str] = {
        "stage": label,
        "runtime_s": round(runtime_s, 3),
        **bg,
        **vig,
        **neb,
        "center_n_stars": center_stars["n_stars"],
        "center_fwhm_px": center_stars["fwhm_median"],
        "center_ecc": center_stars["ecc_median"],
        "corner_n_stars": corner_stars["corner_n_stars"],
        "corner_fwhm_px": corner_stars["corner_fwhm_median"],
        "corner_ecc": corner_stars["corner_ecc_median"],
    }
    if reference_for_epi is not None:
        out["epi_nebula"] = compute_edge_preservation_index(img, reference_for_epi)
    return out
