"""Module 3: MAD noise estimation, 3-sigma temporal outlier clipping, and MLE weighted stacking."""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange

from .config import (
    CACHE_DIR,
    FIGURES_DIR,
    FITS_DIR,
    IMG_H,
    IMG_W,
    ROIS,
    STACK_CHUNK_ROWS,
    STACK_SIGMA_HIGH,
    STACK_SIGMA_LOW,
)
from .io_utils import apply_stretch, get_zscale_limits, save_rgb_preview, write_fits
from .metrics import (
    clipped_bg_stats,
    compute_background_rms,
    compute_extended_nebula_snr,
    evaluate_stage_image,
    extract_roi,
    to_luminance,
)


@njit(parallel=True, fastmath=True, cache=True)
def _stack_chunk_channel_numba(
    chunk: np.ndarray,
    bg_meds: np.ndarray,
    ref_med: float,
    scales: np.ndarray,
    weights: np.ndarray,
    sig_low: float,
    sig_high: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """將單一通道的 (N, H_c, W) 分塊影像同時計算為 6 種疊加變體。

    先套用加法天光背景基底校正與乘法通量縮放正規化：
        v = (raw_v - bg_meds[i]) * scales[i] + ref_med
    使所有影格在進行 MLE 加權前具有相同的預期天文訊號平均值 mu。

    回傳:
        (直接等權原始平均影像, 中位數影像, 正規化等權平均影像,
         正規化等權+3-sigma截斷影像, 無截斷MLE影像, 3-sigma截斷MLE影像, 被截斷像素總數)。
    """
    n, hc, w = chunk.shape
    out_raw_mean = np.empty((hc, w), dtype=np.float32)
    out_med = np.empty((hc, w), dtype=np.float32)
    out_mean = np.empty((hc, w), dtype=np.float32)
    out_mean_c = np.empty((hc, w), dtype=np.float32)
    out_mle_nc = np.empty((hc, w), dtype=np.float32)
    out_mle_c = np.empty((hc, w), dtype=np.float32)
    total_clipped = 0

    for y in prange(hc):
        buf = np.empty(n, dtype=np.float32)
        abs_dev = np.empty(n, dtype=np.float32)
        row_clipped = 0
        for x in range(w):
            valid_cnt = 0
            sum_unnorm = 0.0
            sum_raw = 0.0
            sum_w_nc = 0.0
            sum_val_w_nc = 0.0

            for i in range(n):
                raw_v = chunk[i, y, x]
                # Exact 0.0 comes from warpAffine border padding; skip if exact 0.0
                if raw_v == 0.0:
                    continue
                sum_unnorm += raw_v
                v = (raw_v - bg_meds[i]) * scales[i] + ref_med
                buf[valid_cnt] = v
                valid_cnt += 1
                sum_raw += v
                wi = weights[i]
                sum_w_nc += wi
                sum_val_w_nc += wi * v

            if valid_cnt == 0:
                out_raw_mean[y, x] = 0.0
                out_med[y, x] = 0.0
                out_mean[y, x] = 0.0
                out_mean_c[y, x] = 0.0
                out_mle_nc[y, x] = 0.0
                out_mle_c[y, x] = 0.0
                continue

            out_raw_mean[y, x] = sum_unnorm / valid_cnt
            out_mean[y, x] = sum_raw / valid_cnt
            out_mle_nc[y, x] = sum_val_w_nc / max(sum_w_nc, 1e-12)

            # Insertion sort buf[:valid_cnt] in-place for exact median & MAD
            for a in range(1, valid_cnt):
                key = buf[a]
                b = a - 1
                while b >= 0 and buf[b] > key:
                    buf[b + 1] = buf[b]
                    b -= 1
                buf[b + 1] = key

            if (valid_cnt & 1) == 1:
                med = buf[valid_cnt // 2]
            else:
                med = 0.5 * (buf[valid_cnt // 2 - 1] + buf[valid_cnt // 2])
            out_med[y, x] = med

            if valid_cnt < 4:
                out_mean_c[y, x] = out_mean[y, x]
                out_mle_c[y, x] = out_mle_nc[y, x]
                continue

            # Compute MAD-based temporal std across aligned pixels
            for k in range(valid_cnt):
                abs_dev[k] = abs(buf[k] - med)
            for a in range(1, valid_cnt):
                key = abs_dev[a]
                b = a - 1
                while b >= 0 and abs_dev[b] > key:
                    abs_dev[b + 1] = abs_dev[b]
                    b -= 1
                abs_dev[b + 1] = key
            if (valid_cnt & 1) == 1:
                mad_v = abs_dev[valid_cnt // 2]
            else:
                mad_v = 0.5 * (abs_dev[valid_cnt // 2 - 1] + abs_dev[valid_cnt // 2])
            sig_t = 1.4826 * mad_v
            if sig_t < 1e-4:
                sig_t = 1e-4

            # 3-sigma temporal outlier clipping + equal-weight & MLE weighted average
            lo = med - sig_low * sig_t
            hi = med + sig_high * sig_t
            sum_val_eq_c = 0.0
            sum_w_c = 0.0
            sum_val_w_c = 0.0
            kept = 0
            for i in range(n):
                raw_v = chunk[i, y, x]
                if raw_v == 0.0:
                    continue
                v = (raw_v - bg_meds[i]) * scales[i] + ref_med
                if lo <= v <= hi:
                    sum_val_eq_c += v
                    wi = weights[i]
                    sum_w_c += wi
                    sum_val_w_c += wi * v
                    kept += 1
                else:
                    row_clipped += 1

            if kept > 0 and sum_w_c > 0.0:
                out_mean_c[y, x] = sum_val_eq_c / kept
                out_mle_c[y, x] = sum_val_w_c / sum_w_c
            else:
                out_mean_c[y, x] = med
                out_mle_c[y, x] = med

        total_clipped += row_clipped
    return out_raw_mean, out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c, total_clipped


def run_step3(force: bool = False) -> dict:
    """執行 Step 3 MAD 雜訊估計、MLE 加權疊加、消融實驗比較以及診斷圖表生成。"""
    t_total_start = time.perf_counter()
    aln_mm_path = CACHE_DIR / "aligned_lights.dat"
    step2_meta_path = CACHE_DIR / "step2_meta.json"
    stack_npy_path = CACHE_DIR / "stacked_mle.npy"
    meta_path = CACHE_DIR / "step3_meta.json"

    if not force and stack_npy_path.exists() and meta_path.exists():
        print("[Step 3] Found cached stacked_mle.npy and step3_meta.json. Skipping compute.")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    with open(step2_meta_path, "r", encoding="utf-8") as f:
        s2_meta = json.load(f)
    filenames = [r["filename"] for r in s2_meta["frame_records"]]
    n_lights = len(filenames)

    mm_aln = np.memmap(aln_mm_path, dtype=np.float32, mode="r", shape=(n_lights, IMG_H, IMG_W, 3))

    # 1. Estimate pure dark-sky pedestal/noise (ROI_bg) + multiplicative flux scale (p90 - p15)
    print("[Step 3] Estimating pure dark-sky noise, flux scale factors, and MLE weights across 16 aligned frames...")
    t_est0 = time.perf_counter()
    y0_b, y1_b, x0_b, x1_b = ROIS["ROI_bg"]
    y0_n, y1_n, x0_n, x1_n = ROIS["ROI_nebula"]

    bg_meds = np.zeros((n_lights, 3), dtype=np.float64)
    raw_bg_sigmas = np.zeros((n_lights, 3), dtype=np.float64)
    spreads = np.zeros((n_lights, 3), dtype=np.float64)

    for i in range(n_lights):
        bg_roi = mm_aln[i, y0_b:y1_b, x0_b:x1_b, :]
        # Strided interior sample for robust signal dynamic-range spread (captures thin-cloud attenuation)
        sample = mm_aln[i, 300 : IMG_H - 300 : 8, 300 : IMG_W - 300 : 8, :]
        for c in range(3):
            _, m_bg, s_bg = clipped_bg_stats(bg_roi[:, :, c])
            bg_meds[i, c] = m_bg
            raw_bg_sigmas[i, c] = max(s_bg, 1e-4)
            p15, p90 = np.percentile(sample[:, :, c], [15.0, 90.0])
            spreads[i, c] = max(float(p90 - p15), 1e-4)

    # Multiplicative flux scale relative to reference frame 0 so E[I'_{i,c}] == mu_c across all frames
    flux_scales = spreads[0:1, :] / spreads
    # Effective noise sigma after flux scaling: sigma'_{i,c} = s_{i,c} * sigma_{bg, i, c}
    eff_sigmas = raw_bg_sigmas * flux_scales
    inv_vars = 1.0 / (eff_sigmas**2)
    norm_weights = (inv_vars / np.sum(inv_vars, axis=0, keepdims=True)).astype(np.float32)

    bg_meds_f32 = bg_meds.astype(np.float32)
    flux_scales_f32 = flux_scales.astype(np.float32)
    est_dt = time.perf_counter() - t_est0

    for i, fn in enumerate(filenames):
        print(
            f"  [{i+1:2d}/{n_lights}] {fn}: scale(R,G,B)=({flux_scales[i,0]:.3f},{flux_scales[i,1]:.3f},{flux_scales[i,2]:.3f}), "
            f"eff_sig=({eff_sigmas[i,0]:.1f},{eff_sigmas[i,1]:.1f},{eff_sigmas[i,2]:.1f}), "
            f"w_norm=({norm_weights[i,0]:.4f},{norm_weights[i,1]:.4f},{norm_weights[i,2]:.4f})"
        )

    # 2. Streamed chunked stacking for all 6 ablation variants
    print("[Step 3] Streaming 102MP RGB chunks for Raw Mean / Median / Simple Mean / Equal+3-sigma / MLE (no-clip) / MLE (3-sigma)...")
    t_stk0 = time.perf_counter()
    stack_raw_mean = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)
    stack_med = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)
    stack_mean = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)
    stack_mean_c = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)
    stack_mle_nc = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)
    stack_mle_c = np.empty((IMG_H, IMG_W, 3), dtype=np.float32)

    total_clipped = 0
    for y0 in range(0, IMG_H, STACK_CHUNK_ROWS):
        y1 = min(y0 + STACK_CHUNK_ROWS, IMG_H)
        for c in range(3):
            chunk_c = np.ascontiguousarray(mm_aln[:, y0:y1, :, c])
            rm_out, m_out, mn_out, mnc_out, nc_out, cl_out, n_clp = _stack_chunk_channel_numba(
                chunk_c,
                bg_meds_f32[:, c],
                float(bg_meds_f32[0, c]),
                flux_scales_f32[:, c],
                norm_weights[:, c],
                STACK_SIGMA_LOW,
                STACK_SIGMA_HIGH,
            )
            stack_raw_mean[y0:y1, :, c] = rm_out
            stack_med[y0:y1, :, c] = m_out
            stack_mean[y0:y1, :, c] = mn_out
            stack_mean_c[y0:y1, :, c] = mnc_out
            stack_mle_nc[y0:y1, :, c] = nc_out
            stack_mle_c[y0:y1, :, c] = cl_out
            total_clipped += n_clp
        print(f"  Stacked rows {y0:4d}..{y1:4d} / {IMG_H}")

    stack_dt = time.perf_counter() - t_stk0
    total_pixels_eval = n_lights * IMG_H * IMG_W * 3
    clipped_ratio_pct = total_clipped / total_pixels_eval * 100.0

    # Save primary MLE stacked result & preview
    np.save(stack_npy_path, stack_mle_c)
    write_fits(FITS_DIR / "step3_stacked_mle.fits", stack_mle_c, {"NFRAMES": n_lights})
    save_rgb_preview(
        stack_mle_c,
        FIGURES_DIR / "step3_stacked_mle.png",
        title="Step 3: 16-Frame MLE + 3-Sigma Clipped Stack (NGC 7000 102MP)",
    )

    # 3. Progressive n=1..16 SNR growth curve on ROI_bg and ROI_nebula (MLE vs Equal-Weight)
    bg_raw_frames = mm_aln[:, y0_b:y1_b, x0_b:x1_b, :].astype(np.float32)
    neb_raw_frames = mm_aln[:, y0_n:y1_n, x0_n:x1_n, :].astype(np.float32)
    bg_frames = (
        (bg_raw_frames - bg_meds_f32[:, None, None, :])
        * flux_scales_f32[:, None, None, :]
        + bg_meds_f32[0:1, None, None, :]
    )
    neb_frames = (
        (neb_raw_frames - bg_meds_f32[:, None, None, :])
        * flux_scales_f32[:, None, None, :]
        + bg_meds_f32[0:1, None, None, :]
    )
    single_cal_0 = mm_aln[0].copy()
    del mm_aln

    snr_curve = []
    for n_sub in range(1, n_lights + 1):
        w_sub = norm_weights[:n_sub] / np.sum(norm_weights[:n_sub], axis=0, keepdims=True)
        bg_mix = np.sum(bg_frames[:n_sub] * w_sub[:, None, None, :], axis=0)
        neb_mix = np.sum(neb_frames[:n_sub] * w_sub[:, None, None, :], axis=0)

        bg_eq_mix = np.mean(bg_frames[:n_sub], axis=0)
        neb_eq_mix = np.mean(neb_frames[:n_sub], axis=0)

        bg_raw_mix = np.mean(bg_raw_frames[:n_sub], axis=0)
        neb_raw_mix = np.mean(neb_raw_frames[:n_sub], axis=0)

        _, neb_r, _ = clipped_bg_stats(neb_mix[:, :, 0])
        _, bg_r, std_r = clipped_bg_stats(bg_mix[:, :, 0])
        _, neb_l, _ = clipped_bg_stats(to_luminance(neb_mix))
        _, bg_l, std_l = clipped_bg_stats(to_luminance(bg_mix))

        _, eq_neb_r, _ = clipped_bg_stats(neb_eq_mix[:, :, 0])
        _, eq_bg_r, eq_std_r = clipped_bg_stats(bg_eq_mix[:, :, 0])
        _, eq_neb_l, _ = clipped_bg_stats(to_luminance(neb_eq_mix))
        _, eq_bg_l, eq_std_l = clipped_bg_stats(to_luminance(bg_eq_mix))

        _, raw_neb_r, _ = clipped_bg_stats(neb_raw_mix[:, :, 0])
        _, raw_bg_r, raw_std_r = clipped_bg_stats(bg_raw_mix[:, :, 0])
        _, raw_neb_l, _ = clipped_bg_stats(to_luminance(neb_raw_mix))
        _, raw_bg_l, raw_std_l = clipped_bg_stats(to_luminance(bg_raw_mix))

        snr_curve.append(
            {
                "n": n_sub,
                "snr_R": round(float((neb_r - bg_r) / max(std_r, 1e-8)), 3),
                "snr_L": round(float((neb_l - bg_l) / max(std_l, 1e-8)), 3),
                "bg_rms_L": round(float(std_l), 3),
                "eq_norm_snr_R": round(float((eq_neb_r - eq_bg_r) / max(eq_std_r, 1e-8)), 3),
                "eq_norm_snr_L": round(float((eq_neb_l - eq_bg_l) / max(eq_std_l, 1e-8)), 3),
                "eq_norm_bg_rms_L": round(float(eq_std_l), 3),
                "eq_raw_snr_R": round(float((raw_neb_r - raw_bg_r) / max(raw_std_r, 1e-8)), 3),
                "eq_raw_snr_L": round(float((raw_neb_l - raw_bg_l) / max(raw_std_l, 1e-8)), 3),
                "eq_raw_bg_rms_L": round(float(raw_std_l), 3),
            }
        )

    # 4. Evaluate all Step 3 ablations
    print("[Step 3] Evaluating ablation metrics (Direct Equal-Weight vs Median vs Simple Mean vs Equal+3s vs MLE)...")
    m_single = evaluate_stage_image(single_cal_0, "Single Calibrated Frame (DSCF1202)", 0.0)
    m_raw_eq = evaluate_stage_image(stack_raw_mean, "Direct Equal-Weight Raw Mean (No Norm / No MLE)", stack_dt)
    m_med = evaluate_stage_image(stack_med, "Median Stack (16 frames)", stack_dt)
    m_eq_nc = evaluate_stage_image(stack_mean, "Unweighted Simple Mean Stack (16 frames)", stack_dt)
    m_eq_c = evaluate_stage_image(stack_mean_c, "Equal-Weight Mean + 3-Sigma Clipping (No MLE)", est_dt + stack_dt)
    m_mle_nc = evaluate_stage_image(stack_mle_nc, "MLE Weighted Stack (No Clipping)", stack_dt)
    m_mle_c = evaluate_stage_image(stack_mle_c, "Step 3: MLE + 3-Sigma Clipping", est_dt + stack_dt)
    ablation_metrics = [m_single, m_raw_eq, m_med, m_eq_nc, m_eq_c, m_mle_nc, m_mle_c]

    # Theoretical MLE stacked noise vs observed ROI_bg noise per channel
    theoretical_vs_observed_noise = {}
    for idx_c, ch in enumerate(["R", "G", "B"]):
        pred_mle = float(np.sum(1.0 / (eff_sigmas[:, idx_c] ** 2)) ** -0.5)
        obs_nc = float(m_mle_nc[f"bg_rms_{ch}"])
        obs_c = float(m_mle_c[f"bg_rms_{ch}"])
        theoretical_vs_observed_noise[ch] = {
            "sigma_mle_pred": round(pred_mle, 3),
            "sigma_obs_equal_raw": round(float(m_raw_eq[f"bg_rms_{ch}"]), 3),
            "sigma_obs_equal_noclip": round(float(m_eq_nc[f"bg_rms_{ch}"]), 3),
            "sigma_obs_equal_clip": round(float(m_eq_c[f"bg_rms_{ch}"]), 3),
            "sigma_obs_mle_noclip": round(obs_nc, 3),
            "sigma_obs_mle_clip": round(obs_c, 3),
            "ratio_obs_to_pred_noclip": round(obs_nc / max(pred_mle, 1e-8), 4),
            "ratio_obs_to_pred_clip": round(obs_c / max(pred_mle, 1e-8), 4),
        }

    single_bg_rms = m_single["bg_rms_L"]
    mle_bg_rms = m_mle_c["bg_rms_L"]
    dr_gain_db = float(20.0 * np.log10(max(single_bg_rms, 1e-8) / max(mle_bg_rms, 1e-8)))
    snr_gain_factor = float(m_mle_c["snr_nebula_R"] / max(m_single["snr_nebula_R"], 1e-8))

    # Plot Step 3 Figures
    cygnus_crops = {
        "Single Calibrated": extract_roi(single_cal_0, ROIS["ROI_nebula"]),
        "Direct Equal-Weight": extract_roi(stack_raw_mean, ROIS["ROI_nebula"]),
        "Median Stack": extract_roi(stack_med, ROIS["ROI_nebula"]),
        "Simple Mean (Norm)": extract_roi(stack_mean, ROIS["ROI_nebula"]),
        "Equal-Weight + 3σ": extract_roi(stack_mean_c, ROIS["ROI_nebula"]),
        "MLE + 3σ Stack": extract_roi(stack_mle_c, ROIS["ROI_nebula"]),
    }
    _plot_step3_figures(filenames, eff_sigmas, norm_weights, snr_curve, cygnus_crops)

    del stack_raw_mean, stack_med, stack_mean, stack_mean_c, stack_mle_nc, stack_mle_c, single_cal_0
    total_dt = time.perf_counter() - t_total_start

    frame_records = []
    for i, fn in enumerate(filenames):
        frame_records.append(
            {
                "index": i,
                "filename": fn,
                "scale_R": round(float(flux_scales[i, 0]), 4),
                "scale_G": round(float(flux_scales[i, 1]), 4),
                "scale_B": round(float(flux_scales[i, 2]), 4),
                "raw_sigma_R": round(float(raw_bg_sigmas[i, 0]), 3),
                "raw_sigma_G": round(float(raw_bg_sigmas[i, 1]), 3),
                "raw_sigma_B": round(float(raw_bg_sigmas[i, 2]), 3),
                "sigma_R": round(float(eff_sigmas[i, 0]), 3),
                "sigma_G": round(float(eff_sigmas[i, 1]), 3),
                "sigma_B": round(float(eff_sigmas[i, 2]), 3),
                "weight_R": round(float(norm_weights[i, 0]), 5),
                "weight_G": round(float(norm_weights[i, 1]), 5),
                "weight_B": round(float(norm_weights[i, 2]), 5),
            }
        )

    summary = {
        "total_runtime_s": round(total_dt, 3),
        "stack_compute_s": round(est_dt + stack_dt, 3),
        "clipped_pixel_ratio_pct": round(clipped_ratio_pct, 4),
        "dr_improvement_db": round(dr_gain_db, 3),
        "snr_gain_factor_R": round(snr_gain_factor, 3),
        "theoretical_vs_observed_noise": theoretical_vs_observed_noise,
        "frame_records": frame_records,
        "snr_growth_curve": snr_curve,
        "ablation_metrics": ablation_metrics,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"[Step 3] Completed in {total_dt:.2f}s | SNR_R gain={snr_gain_factor:.2f}x, "
        f"DR gain={dr_gain_db:.2f} dB, clipped={clipped_ratio_pct:.3f}%"
    )
    return summary


def _plot_step3_figures(
    filenames: list[str],
    sigmas: np.ndarray,
    weights: np.ndarray,
    snr_curve: list[dict],
    cygnus_crops: dict,
) -> None:
    """繪製 Step 3 診斷圖表：Fig 3-1（MAD 雜訊與 MLE 權重）、Fig 3-2（SNR 成長曲線）與 Fig 3-3（天鵝座牆疊加比較）。"""
    short_names = [f.replace(".RAF", "") for f in filenames]
    x = np.arange(len(short_names))

    # Fig 3-1: Per-frame MAD noise & MLE weights
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), dpi=150, sharex=True)
    w = 0.25
    ax1.bar(x - w, sigmas[:, 0], width=w, color="#d62728", alpha=0.85, label="R")
    ax1.bar(x, sigmas[:, 1], width=w, color="#2ca02c", alpha=0.85, label="G")
    ax1.bar(x + w, sigmas[:, 2], width=w, color="#1f77b4", alpha=0.85, label="B")
    ax1.set_ylabel("Flux-Scaled Effective Noise $\\hat{\\sigma}'_{i,c}$ (ADU)")
    ax1.set_title("Step 3: Flux-Normalized Dark-Sky Noise & Derived MLE Weights")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - w, weights[:, 0], width=w, color="#d62728", alpha=0.85, label="R Weight")
    ax2.bar(x, weights[:, 1], width=w, color="#2ca02c", alpha=0.85, label="G Weight")
    ax2.bar(x + w, weights[:, 2], width=w, color="#1f77b4", alpha=0.85, label="B Weight")
    ax2.axhline(1.0 / len(short_names), color="black", linestyle="--", label="Equal Weight (1/N)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8)
    ax2.set_ylabel("Normalized MLE Weight $\\tilde{w}_{i,c}$")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_1_mle_weights.png")
    plt.close(fig)

    # Fig 3-2: SNR Growth Curve vs sqrt(n) (MLE vs Equal-Weight)
    ns = np.array([r["n"] for r in snr_curve], dtype=np.float64)
    snr_r = np.array([r["snr_R"] for r in snr_curve], dtype=np.float64)
    snr_l = np.array([r["snr_L"] for r in snr_curve], dtype=np.float64)
    eq_raw_r = np.array([r.get("eq_raw_snr_R", r["snr_R"]) for r in snr_curve], dtype=np.float64)
    eq_raw_l = np.array([r.get("eq_raw_snr_L", r["snr_L"]) for r in snr_curve], dtype=np.float64)
    theory_r = snr_r[0] * np.sqrt(ns)
    theory_l = snr_l[0] * np.sqrt(ns)

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.plot(ns, snr_r, "o-", color="#d62728", linewidth=2, label="Measured MLE SNR (R / H$\\alpha$)")
    ax.plot(ns, eq_raw_r, "^:", color="#ff7f0e", linewidth=1.8, label="Direct Equal-Weight SNR (No MLE, R)")
    ax.plot(ns, theory_r, "--", color="#d62728", alpha=0.6, label="Theoretical $\\sqrt{N}$ (R)")
    ax.plot(ns, snr_l, "s-", color="#1f77b4", linewidth=2, label="Measured MLE SNR (Luminance)")
    ax.plot(ns, eq_raw_l, "v:", color="#17becf", linewidth=1.8, label="Direct Equal-Weight SNR (No MLE, L)")
    ax.plot(ns, theory_l, "--", color="#1f77b4", alpha=0.6, label="Theoretical $\\sqrt{N}$ (Luminance)")
    ax.set_xlabel("Number of Stacked Frames $N$")
    ax.set_ylabel("Cygnus Wall Extended Nebula SNR")
    ax.set_title("Step 3: Extended Nebula SNR Scaling (MLE vs. Equal-Weight vs. $\\sqrt{N}$)")
    ax.set_xticks(ns)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_2_snr_growth_curve.png")
    plt.close(fig)

    # Fig 3-3: Cygnus Wall 512x512 Stacking Ablation
    ref_lim = get_zscale_limits(cygnus_crops["MLE + 3σ Stack"])
    n_panels = len(cygnus_crops)
    ncols = 3 if n_panels > 4 else n_panels
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.2 * nrows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (label, crop) in zip(axes_flat, cygnus_crops.items()):
        ax.imshow(apply_stretch(crop, limits=ref_lim, asinh_a=0.12))
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    for ax in axes_flat[n_panels:]:
        ax.axis("off")
    fig.suptitle("Step 3 Cygnus Wall (ROI_nebula 512x512) Stacking Ablation", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_3_cygnus_wall_stack_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    run_step3(force=False)
