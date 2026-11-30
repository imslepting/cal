"""Module 1: Master Bias/Dark/Flat calibration & LSM Dark Optimization on Raw Bayer CFA."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    BIAS_DIR,
    CACHE_DIR,
    DARKS_DIR,
    FIGURES_DIR,
    FITS_DIR,
    FLATS_DIR,
    HOT_PIXEL_MIN_RESIDUAL_ADU,
    IMG_H,
    IMG_W,
    LIGHTS_DIR,
    ROIS,
    SATURATION_ADU,
    SIRIL_DIR,
)
from .io_utils import (
    chunked_median_raf,
    debayer_rggb_malvar,
    list_raf_files,
    read_raf_raw,
    save_rgb_preview,
    write_fits,
)
from .metrics import (
    compute_hotpixel_metrics,
    evaluate_stage_image,
    to_luminance,
)


def build_or_load_masters(force: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (or load cached) Master Bias, pure-thermal Master Dark, and normalized Master Flat."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mb_path = CACHE_DIR / "master_bias.npy"
    md_path = CACHE_DIR / "master_dark.npy"
    mf_path = CACHE_DIR / "master_flat.npy"

    if not force and mb_path.exists() and md_path.exists() and mf_path.exists():
        print("[Step 1] Loading cached Master Bias / Dark / Flat...")
        return np.load(mb_path), np.load(md_path), np.load(mf_path)

    t0 = time.perf_counter()
    bias_files = list_raf_files(BIAS_DIR)
    print(f"[Step 1] Computing Master Bias from {len(bias_files)} frames...")
    master_bias = chunked_median_raf(bias_files, subtract_master=None)
    np.save(mb_path, master_bias)

    dark_files = list_raf_files(DARKS_DIR)
    print(f"[Step 1] Computing pure-thermal Master Dark from {len(dark_files)} frames...")
    master_dark = chunked_median_raf(dark_files, subtract_master=master_bias)
    np.save(md_path, master_dark)

    flat_files = list_raf_files(FLATS_DIR)
    print(f"[Step 1] Computing normalized RGGB Master Flat from {len(flat_files)} frames...")
    flat_raw = chunked_median_raf(flat_files, subtract_master=master_bias)
    master_flat = np.empty_like(flat_raw, dtype=np.float32)
    # Normalize each RGGB Bayer sub-channel independently so color balance is preserved
    for y_off in (0, 1):
        for x_off in (0, 1):
            sub = flat_raw[y_off::2, x_off::2]
            med = float(np.median(sub))
            norm_sub = sub / max(med, 1.0)
            # Guard against zero/negative dead pixels in flat
            norm_sub = np.clip(norm_sub, 0.2, 5.0)
            master_flat[y_off::2, x_off::2] = norm_sub
    np.save(mf_path, master_flat)
    print(f"[Step 1] Masters built in {time.perf_counter() - t0:.2f}s")
    return master_bias, master_dark, master_flat


def _sample_neighbor_median_8(arr: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Compute median of the 8 surrounding same-color Bayer neighbors (±2 px) at (ys, xs)."""
    nb = np.stack(
        [
            arr[ys - 2, xs],
            arr[ys + 2, xs],
            arr[ys, xs - 2],
            arr[ys, xs + 2],
            arr[ys - 2, xs - 2],
            arr[ys - 2, xs + 2],
            arr[ys + 2, xs - 2],
            arr[ys + 2, xs + 2],
        ],
        axis=0,
    )
    return np.median(nb, axis=0)


def select_hot_pixel_coords(
    master_dark: np.ndarray, min_residual_adu: float = HOT_PIXEL_MIN_RESIDUAL_ADU
) -> tuple[np.ndarray, np.ndarray]:
    """Identify true high-SNR hot pixels in Master Dark using local 8-neighbor residual.

    Filtering by Master Dark's own local high-frequency residual (>= min_residual_adu)
    eliminates random read-noise tail pixels and prevents regression dilution in LSM.
    """
    h, w = master_dark.shape
    interior = master_dark[2 : h - 2, 2 : w - 2]
    # Fast pre-filter before computing 8-neighbor medians
    cand_y, cand_x = np.where((interior >= min_residual_adu * 0.6) & (interior < SATURATION_ADU))
    cand_y = (cand_y + 2).astype(np.int32)
    cand_x = (cand_x + 2).astype(np.int32)
    d_res = master_dark[cand_y, cand_x] - _sample_neighbor_median_8(master_dark, cand_y, cand_x)
    keep = d_res >= min_residual_adu
    return cand_y[keep], cand_x[keep]


def solve_dark_scale_lsm(
    light_bias_sub: np.ndarray,
    master_dark: np.ndarray,
    hot_ys: np.ndarray,
    hot_xs: np.ndarray,
    raw_light: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve k = (D'^T L') / (D'^T D') via 2-stage Iterative Trimmed LSM without Y-truncation.

    Returns (k_opt, inlier_ys, inlier_xs).
    """
    nb_l = _sample_neighbor_median_8(light_bias_sub, hot_ys, hot_xs)
    sky_med = float(np.median(nb_l))
    # Exclude pixels saturated in light frame or sitting directly on bright star cores
    valid = (raw_light[hot_ys, hot_xs] < SATURATION_ADU) & (nb_l < sky_med + 5000.0)
    ys = hot_ys[valid]
    xs = hot_xs[valid]
    if len(ys) < 10:
        return 1.0, hot_ys, hot_xs

    d_tilde = (master_dark[ys, xs] - _sample_neighbor_median_8(master_dark, ys, xs)).astype(np.float64)
    l_tilde = (light_bias_sub[ys, xs] - nb_l[valid]).astype(np.float64)

    # Stage 1: Robust initial slope via median ratio, reject cosmic rays / star-wing outliers (>3 MAD)
    pos_d = d_tilde > 1e-6
    ys, xs, d_tilde, l_tilde = ys[pos_d], xs[pos_d], d_tilde[pos_d], l_tilde[pos_d]
    k0 = float(np.median(l_tilde / d_tilde))
    resid = np.abs(l_tilde - k0 * d_tilde)
    mad_r = float(np.median(resid)) * 1.4826
    inlier = resid <= max(3.0 * mad_r, 300.0)
    if np.sum(inlier) >= 10:
        d_in = d_tilde[inlier]
        l_in = l_tilde[inlier]
        in_ys = ys[inlier]
        in_xs = xs[inlier]
    else:
        d_in, l_in, in_ys, in_xs = d_tilde, l_tilde, ys, xs

    # Stage 2: Exact closed-form LSM on clean hot-pixel inliers
    denom = float(np.dot(d_in, d_in))
    if denom <= 1e-12:
        return 1.0, in_ys, in_xs
    k_opt = float(np.dot(d_in, l_in) / denom)
    return float(np.clip(k_opt, 0.0, 3.0)), in_ys, in_xs


def _diagonal_profile(img: np.ndarray, n_pts: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Sample smooth background along the main diagonal (using 64x64 local medians)."""
    lum = to_luminance(img)
    h, w = lum.shape
    half = 32
    xs = np.linspace(half, w - half - 1, n_pts).astype(int)
    ys = np.linspace(half, h - half - 1, n_pts).astype(int)
    vals = np.array(
        [np.median(lum[y - half : y + half, x - half : x + half]) for y, x in zip(ys, xs)],
        dtype=np.float32,
    )
    frac = np.linspace(0.0, 1.0, n_pts)
    return frac, vals


def run_step1(force: bool = False) -> dict:
    """Execute full Step 1 calibration, ablation comparisons, and figure generation."""
    t_total_start = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FITS_DIR.mkdir(parents=True, exist_ok=True)

    cal_mm_path = CACHE_DIR / "calibrated_lights.dat"
    meta_path = CACHE_DIR / "step1_meta.json"
    light_files = list_raf_files(LIGHTS_DIR)
    n_lights = len(light_files)

    if not force and cal_mm_path.exists() and meta_path.exists():
        print("[Step 1] Found cached calibrated_lights.dat and step1_meta.json. Skipping compute.")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    master_bias, master_dark, master_flat = build_or_load_masters(force=False)
    hot_ys, hot_xs = select_hot_pixel_coords(master_dark)
    print(
        f"[Step 1] Selected {len(hot_ys):,} true hot pixels "
        f"(Master Dark local residual >= {HOT_PIXEL_MIN_RESIDUAL_ADU:.0f} ADU)."
    )

    mm = np.memmap(cal_mm_path, dtype=np.float32, mode="w+", shape=(n_lights, IMG_H, IMG_W, 3))

    frame_records = []
    ablation_metrics = []
    ablation_data_for_plots = {}

    for idx, lf in enumerate(light_files):
        t_f0 = time.perf_counter()
        raw_l = read_raf_raw(lf, dtype=np.float32)
        l_bias_sub = raw_l - master_bias

        k_opt, in_ys, in_xs = solve_dark_scale_lsm(l_bias_sub, master_dark, hot_ys, hot_xs, raw_l)
        cal_cfa_lsm_flat = (l_bias_sub - k_opt * master_dark) / master_flat
        hp_lsm = compute_hotpixel_metrics(cal_cfa_lsm_flat, (in_ys, in_xs))
        rgb_cal = debayer_rggb_malvar(cal_cfa_lsm_flat)
        mm[idx] = rgb_cal
        dt = time.perf_counter() - t_f0

        rec = {
            "index": idx,
            "filename": lf.name,
            "k_lsm": round(k_opt, 5),
            "n_hot_inliers": int(len(in_ys)),
            "runtime_s": round(dt, 3),
            **hp_lsm,
        }
        frame_records.append(rec)
        print(
            f"  [{idx+1:2d}/{n_lights}] {lf.name}: k={k_opt:.4f} (inliers={len(in_ys)}), "
            f"hot_RMSE={hp_lsm['hot_pixel_rmse']:.2f}, dt={dt:.2f}s"
        )

        # Run internal ablations on frame 0 (DSCF1202) with independent timing
        if idx == 0:
            t_ab0 = time.perf_counter()
            rgb_raw = debayer_rggb_malvar(raw_l)
            ablation_metrics.append(evaluate_stage_image(rgb_raw, "Raw Single Light (DSCF1202)", 0.0))

            t_k1 = time.perf_counter()
            cal_cfa_k1 = (l_bias_sub - 1.0 * master_dark) / master_flat
            rgb_k1 = debayer_rggb_malvar(cal_cfa_k1)
            dt_k1 = time.perf_counter() - t_k1
            hp_k1 = compute_hotpixel_metrics(cal_cfa_k1, (in_ys, in_xs))
            m_k1 = evaluate_stage_image(rgb_k1, "Bias + Fixed Dark (k=1) + Flat", dt_k1)
            m_k1.update({"hot_pixel_rmse": hp_k1["hot_pixel_rmse"], "k_used": 1.0})
            ablation_metrics.append(m_k1)

            t_nf = time.perf_counter()
            cal_cfa_noflat = l_bias_sub - k_opt * master_dark
            rgb_noflat = debayer_rggb_malvar(cal_cfa_noflat)
            dt_nf = time.perf_counter() - t_nf
            m_noflat = evaluate_stage_image(rgb_noflat, "Bias + LSM Dark (No Flat)", dt_nf)
            m_noflat.update({"k_used": k_opt})
            ablation_metrics.append(m_noflat)

            m_full = evaluate_stage_image(rgb_cal, "Step 1: Bias + LSM Dark + Flat", dt)
            m_full.update({"hot_pixel_rmse": hp_lsm["hot_pixel_rmse"], "k_used": k_opt})
            ablation_metrics.append(m_full)

            # Save FITS and preview for frame 0
            write_fits(FITS_DIR / "step1_calibrated_001.fits", rgb_cal, {"K_LSM": round(k_opt, 5)})
            save_rgb_preview(
                rgb_cal,
                FIGURES_DIR / "step1_calibrated_001.png",
                title=f"Step 1 Calibrated DSCF1202 (k={k_opt:.4f})",
            )

            # Pick a strong clean hot pixel (away from 64px border) for 64x64 same-color zoom
            safe = (in_ys >= 66) & (in_ys < IMG_H - 66) & (in_xs >= 66) & (in_xs < IMG_W - 66)
            s_ys, s_xs = in_ys[safe], in_xs[safe]
            best_i = int(np.argmax(master_dark[s_ys, s_xs]))
            hy, hx = int(s_ys[best_i]), int(s_xs[best_i])

            def _same_color_64(arr: np.ndarray) -> np.ndarray:
                # 128x128 CFA slice sampled every 2px at (hy%2, hx%2) -> 64x64 single-color patch (no checkerboard)
                y_start = hy - 64
                x_start = hx - 64
                return arr[y_start : y_start + 128 : 2, x_start : x_start + 128 : 2].copy()

            ablation_data_for_plots = {
                "hot_center": (hy, hx),
                "k_frame0": k_opt,
                "patch_raw": _same_color_64(l_bias_sub),
                "patch_k1": _same_color_64(cal_cfa_k1),
                "patch_lsm": _same_color_64(cal_cfa_lsm_flat),
                "patch_dark": _same_color_64(master_dark),
                "diag_noflat": _diagonal_profile(rgb_noflat),
                "diag_flat": _diagonal_profile(rgb_cal),
                "ablation_hp_raw": compute_hotpixel_metrics(raw_l, (in_ys, in_xs)),
                "ablation_hp_k1": hp_k1,
                "ablation_hp_lsm": hp_lsm,
            }
            print(f"  [Step 1] Frame 0 ablations evaluated in {time.perf_counter() - t_ab0:.2f}s")

    mm.flush()
    del mm
    total_dt = time.perf_counter() - t_total_start

    # Generate Step 1 Figures
    _plot_step1_figures(frame_records, ablation_data_for_plots)

    summary = {
        "total_runtime_s": round(total_dt, 3),
        "n_lights": n_lights,
        "n_hot_pixels": int(len(hot_ys)),
        "hot_pixel_min_residual_adu": HOT_PIXEL_MIN_RESIDUAL_ADU,
        "frame_records": frame_records,
        "ablation_metrics": ablation_metrics,
        "hotpixel_ablation_frame0": {
            "raw": ablation_data_for_plots["ablation_hp_raw"],
            "fixed_k1": ablation_data_for_plots["ablation_hp_k1"],
            "lsm_opt": ablation_data_for_plots["ablation_hp_lsm"],
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Step 1] Completed all {n_lights} frames in {total_dt:.2f}s.")
    return summary


def _plot_step1_figures(frame_records: list[dict], plot_data: dict) -> None:
    """Create Fig 1-1 (k sequence), Fig 1-2 (hot-pixel zoom), and Fig 1-3 (vignetting profile)."""
    # Fig 1-1: k_i sequence (+ optional Siril k_i if siril_console_meta.json exists)
    names = [r["filename"].replace(".RAF", "") for r in frame_records]
    ks = [r["k_lsm"] for r in frame_records]
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.plot(range(len(ks)), ks, "o-", linewidth=2, color="#1f77b4", label="Hand-written Trimmed LSM $k_i$")

    siril_meta_path = SIRIL_DIR / "siril_console_meta.json"
    if siril_meta_path.exists():
        try:
            sm = json.loads(siril_meta_path.read_text(encoding="utf-8"))
            if "k_siril" in sm and len(sm["k_siril"]) == len(ks):
                ax.plot(range(len(ks)), sm["k_siril"], "s--", linewidth=1.8, color="#ff7f0e", label="Siril Dark Opt. $k_i$")
        except Exception:
            pass

    ax.axhline(1.0, color="gray", linestyle="--", label="Fixed Dark ($k=1.0$)")
    if len(ks) > 12:
        ax.axvline(11.5, color="#d62728", linestyle=":", label="Session Gap (1213 -> 1231)")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Dark Optimization Scale Factor $k_i$")
    ax.set_title("Step 1: LSM Optimal Dark Scaling Factor $k_i$ Across Exposure Sequence")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_1_dark_k_sequence.png")
    plt.close(fig)

    # Fig 1-2: 64x64 same-color hot-pixel 4-panel zoom with unified background-centered stretch
    hy, hx = plot_data["hot_center"]
    k0 = plot_data.get("k_frame0", 1.0)
    raw_c = plot_data["patch_raw"] - float(np.median(plot_data["patch_raw"]))
    dark_c = plot_data["patch_dark"] - float(np.median(plot_data["patch_dark"]))
    k1_c = plot_data["patch_k1"] - float(np.median(plot_data["patch_k1"]))
    lsm_c = plot_data["patch_lsm"] - float(np.median(plot_data["patch_lsm"]))
    mad_ref = max(float(np.median(np.abs(lsm_c))) * 1.4826, 20.0)
    vmin, vmax = -4.0 * mad_ref, 12.0 * mad_ref

    panels = [
        ("Raw - Bias (No Dark)", raw_c),
        ("Master Dark ($M_D$)", dark_c),
        ("Fixed Dark ($k=1.0$)", k1_c),
        (f"LSM Dark Opt. ($k={k0:.4f}$)", lsm_c),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), dpi=150)
    for ax, (title, p) in zip(axes, panels):
        im = ax.imshow(p, cmap="inferno", vmin=vmin, vmax=vmax)
        # Mark the exact center hot pixel at (32, 32)
        circ = plt.Circle((32, 32), radius=5.5, edgecolor="cyan", facecolor="none", linewidth=1.2, linestyle="--")
        ax.add_patch(circ)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Relative Intensity (ADU above local median)")
    fig.suptitle(
        f"Step 1 Hot-Pixel Suppression Zoom (64x64 Same-Color CFA around y={hy}, x={hx}, Unified Scale)",
        fontsize=11.5,
    )
    fig.savefig(FIGURES_DIR / "fig1_2_hotpixel_zoom.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 1-3: Diagonal background intensity profile (No Flat vs With Flat)
    frac_nf, val_nf = plot_data["diag_noflat"]
    frac_f, val_f = plot_data["diag_flat"]
    # Normalize each by its center value for direct flatness comparison
    c_idx = len(frac_nf) // 2
    norm_nf = val_nf / max(abs(val_nf[c_idx]), 1e-6)
    norm_f = val_f / max(abs(val_f[c_idx]), 1e-6)
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    ax.plot(frac_nf, norm_nf, "--", linewidth=2, color="#ff7f0e", label="Without Flat (Vignetting)")
    ax.plot(frac_f, norm_f, "-", linewidth=2, color="#2ca02c", label="With Master Flat Calibration")
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Normalized Diagonal Position (Top-Left = 0.0 -> Bottom-Right = 1.0)")
    ax.set_ylabel("Relative Background Intensity (Center = 1.0)")
    ax.set_title("Step 1: Full-Frame Vignetting Correction Profile (102MP GFX100S)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_3_vignetting_profile.png")
    plt.close(fig)


if __name__ == "__main__":
    run_step1(force=False)
