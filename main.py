"""Main orchestrator for the 4-stage LSM / MLE / LMS 102MP NGC 7000 pipeline & reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CACHE_DIR, FIGURES_DIR, ROIS, SIRIL_DIR, TABLES_DIR
from src.io_utils import apply_stretch, get_zscale_limits, read_fits
from src.metrics import evaluate_stage_image, extract_roi
from src.step1_calibration_lsm import run_step1
from src.step2_align_lsm import run_step2
from src.step3_stack_mle import run_step3
from src.step4_denoise_lms import run_step4


def _find_siril_file(patterns: list[str]) -> Path | None:
    if not SIRIL_DIR.exists():
        return None
    for pat in patterns:
        matches = sorted(SIRIL_DIR.glob(pat))
        if matches:
            return matches[0]
    return None


def _scale_match_to_ref(img: np.ndarray, ref_med: float, ref_iqr: float) -> np.ndarray:
    """Linearly align Siril output scale (if normalized [0,1]) to reference ADU scale for fair RMS."""
    if img.ndim == 3:
        sample = img[::8, ::8, 1]
    else:
        sample = img[::8, ::8]
    med = float(np.median(sample))
    q75, q25 = np.percentile(sample, [75, 25])
    iqr = max(float(q75 - q25), 1e-8)
    # Only rescale if Siril exported normalized [0, 1] float FITS
    if abs(med) < 5.0 and ref_med > 50.0:
        return ((img - med) * (ref_iqr / iqr) + ref_med).astype(np.float32)
    return img


def build_tables_and_summary(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    """Generate Table A (Ablation), Table B (Siril Comparison), and Progression Zoom."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Table A: Cross-Stage Pipeline Progression & Ablation ----
    rows_a = []
    rows_a.extend(s1.get("ablation_metrics", []))
    rows_a.extend(s3.get("ablation_metrics", []))
    rows_a.extend(s4.get("full_frame_metrics", []))

    df_a = pd.DataFrame(rows_a)
    # Select & order core report columns cleanly
    pref_cols = [
        "stage",
        "runtime_s",
        "bg_rms_R",
        "bg_rms_G",
        "bg_rms_B",
        "bg_rms_L",
        "vignetting_nonuniformity_pct",
        "snr_nebula_R",
        "snr_nebula_L",
        "cnr_R",
        "center_fwhm_px",
        "corner_fwhm_px",
        "center_ecc",
        "corner_ecc",
        "epi_nebula",
    ]
    cols_a = [c for c in pref_cols if c in df_a.columns]
    df_a = df_a[cols_a]
    df_a.to_csv(TABLES_DIR / "table_a_ablation.csv", index=False)
    (TABLES_DIR / "table_a_ablation.md").write_text(
        df_a.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )

    # Step 2 Alignment Ablation Table
    df_s2_ab = pd.DataFrame(
        [{"mode": k, **v} for k, v in s2.get("ablation_summary", {}).items()]
    )
    df_s2_ab.to_csv(TABLES_DIR / "table_step2_alignment_ablation.csv", index=False)
    (TABLES_DIR / "table_step2_alignment_ablation.md").write_text(
        df_s2_ab.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )

    # Step 4 ROI_lms_lab Hyperparameter Table
    df_s4_lab = pd.DataFrame(s4.get("lab_ablation_results", []))
    df_s4_lab.to_csv(TABLES_DIR / "table_step4_lms_lab.csv", index=False)
    (TABLES_DIR / "table_step4_lms_lab.md").write_text(
        df_s4_lab.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )

    # ---- Table B: Hand-written Pipeline vs. Siril Comparison ----
    # Reference ADU scale from Step 3 MLE stack
    stack_path = CACHE_DIR / "stacked_mle.npy"
    ref_sample = np.load(stack_path)[::16, ::16, 1]
    ref_med = float(np.median(ref_sample))
    q75, q25 = np.percentile(ref_sample, [75, 25])
    ref_iqr = max(float(q75 - q25), 1e-6)

    siril_console_path = SIRIL_DIR / "siril_console_meta.json"
    siril_console = (
        json.loads(siril_console_path.read_text(encoding="utf-8"))
        if siril_console_path.exists()
        else {}
    )

    s2_aff = s2.get("ablation_summary", {}).get("6-Param Affine LSM", {})
    s2_ours = {
        "runtime_s": s2.get("total_runtime_s", np.nan),
        "center_fwhm_px": s2_aff.get("center_fwhm_px", np.nan),
        "corner_fwhm_px": s2_aff.get("corner_fwhm_px", np.nan),
        "center_ecc": s2_aff.get("center_ecc", np.nan),
        "corner_ecc": s2_aff.get("corner_ecc", np.nan),
        "align_rmse_px": s2.get("mean_rmse_px", np.nan),
    }

    siril_checkpoints = [
        (
            "Stage 1: Calibrated Single Light",
            s1["ablation_metrics"][-1],
            ["*pp_light_00001*.fit*", "*pp_light*.fit*"],
            "stage1_runtime_s",
        ),
        (
            "Stage 2: Star Alignment (Affine)",
            s2_ours,
            [],
            "stage2_runtime_s",
        ),
        (
            "Stage 3: Stacked Output",
            s3["ablation_metrics"][-1],
            ["*siril_stacked*.fit*", "*stacked*.fit*"],
            "stage3_runtime_s",
        ),
        (
            "Stage 4: Denoised Output",
            s4["full_frame_metrics"][-1],
            ["*siril_denoised*.fit*", "*denoised*.fit*"],
            "stage4_runtime_s",
        ),
    ]

    rows_b = []
    siril_crops = {}
    for cp_name, ours_m, patterns, rt_key in siril_checkpoints:
        rows_b.append({"checkpoint": cp_name, "source": "Hand-written Pipeline", **ours_m})
        if cp_name.startswith("Stage 2"):
            s2_siril = siril_console.get("stage2_alignment")
            if s2_siril:
                rows_b.append(
                    {
                        "checkpoint": cp_name,
                        "source": "Siril Global Star Alignment",
                        "runtime_s": siril_console.get(rt_key, np.nan),
                        **s2_siril,
                    }
                )
            else:
                rows_b.append(
                    {
                        "checkpoint": cp_name,
                        "source": "Siril (Pending siril_console_meta.json)",
                    }
                )
            continue

        sf = _find_siril_file(patterns)
        if sf is not None:
            s_img, _ = read_fits(sf)
            s_img = _scale_match_to_ref(s_img, ref_med, ref_iqr)
            s_m = evaluate_stage_image(
                s_img,
                f"Siril ({sf.name})",
                runtime_s=float(siril_console.get(rt_key, 0.0)),
            )
            rows_b.append({"checkpoint": cp_name, "source": f"Siril ({sf.name})", **s_m})
            siril_crops[cp_name] = extract_roi(s_img, ROIS["ROI_nebula"]).copy()
        else:
            rows_b.append(
                {
                    "checkpoint": cp_name,
                    "source": "Siril (Pending FITS in data/siril_outputs/)",
                }
            )

    df_b = pd.DataFrame(rows_b)
    b_cols = (
        ["checkpoint", "source"]
        + [c for c in cols_a if c in df_b.columns and c != "stage"]
        + (["align_rmse_px"] if "align_rmse_px" in df_b.columns else [])
    )
    df_b = df_b[b_cols]
    df_b.to_csv(TABLES_DIR / "table_b_siril_comparison.csv", index=False)
    (TABLES_DIR / "table_b_siril_comparison.md").write_text(
        df_b.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8"
    )

    # ---- Final Multi-Stage Progression Zoom Figure (Cygnus Wall 300x300) ----
    # Subcrop right on the sharpest Cygnus Wall filament inside ROI_nebula
    y0, y1, x0, x1 = ROIS["ROI_nebula"]
    panels = []
    cal_mm = CACHE_DIR / "calibrated_lights.dat"
    if cal_mm.exists():
        mm = np.memmap(cal_mm, dtype=np.float32, mode="r", shape=(s1["n_lights"], 8746, 11662, 3))
        panels.append(("Step 1: Calibrated Single", mm[0, y0 + 100 : y0 + 400, x0 + 100 : x0 + 400].copy()))
        del mm
    if stack_path.exists():
        st = np.load(stack_path)
        panels.append(("Step 3: 16x MLE Stack", st[y0 + 100 : y0 + 400, x0 + 100 : x0 + 400].copy()))
        del st
    nlms_path = CACHE_DIR / "denoised_nlms.npy"
    if nlms_path.exists():
        dn = np.load(nlms_path)
        panels.append(("Step 4: Gated 2D-NLMS", dn[y0 + 100 : y0 + 400, x0 + 100 : x0 + 400].copy()))
        del dn
    if "Stage 4: Denoised Output" in siril_crops:
        sc = siril_crops["Stage 4: Denoised Output"]
        panels.append(("Siril Reference", sc[100:400, 100:400].copy()))

    if panels:
        ref_lim = get_zscale_limits(panels[-1][1] if len(panels) > 1 else panels[0][1])
        fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.5), dpi=150)
        if len(panels) == 1:
            axes = [axes]
        for ax, (title, p) in zip(axes, panels):
            ax.imshow(apply_stretch(p, limits=ref_lim, asinh_a=0.12))
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        fig.suptitle("NGC 7000 Cygnus Wall (300x300 Native Pixel Progression)", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "fig5_1_pipeline_progression_zoom.png")
        plt.close(fig)

    print("\n=== TABLE A: Pipeline Progression & Ablation Summary ===")
    print(df_a.to_string(index=False))
    print("\n=== TABLE: Step 2 Alignment Corner FWHM Ablation ===")
    print(df_s2_ab.to_string(index=False))
    print("\n=== TABLE: Step 4 ROI_lms_lab Hyperparameter Lab ===")
    print(df_s4_lab.to_string(index=False))
    print(f"\nSaved all tables to {TABLES_DIR} and figures to {FIGURES_DIR}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="102MP NGC 7000 Preprocessing Pipeline")
    parser.add_argument("--force", action="store_true", help="Force recompute from --from-step")
    parser.add_argument("--from-step", type=int, default=1, choices=[1, 2, 3, 4], help="Start/force from step N")
    parser.add_argument("--eval-siril", action="store_true", help="Only regenerate tables & Siril comparison")
    args = parser.parse_args()

    if args.eval_siril:
        s1 = json.loads((CACHE_DIR / "step1_meta.json").read_text(encoding="utf-8"))
        s2 = json.loads((CACHE_DIR / "step2_meta.json").read_text(encoding="utf-8"))
        s3 = json.loads((CACHE_DIR / "step3_meta.json").read_text(encoding="utf-8"))
        s4 = json.loads((CACHE_DIR / "step4_meta.json").read_text(encoding="utf-8"))
        build_tables_and_summary(s1, s2, s3, s4)
        return

    s1 = run_step1(force=(args.force and args.from_step <= 1))
    s2 = run_step2(force=(args.force and args.from_step <= 2))
    s3 = run_step3(force=(args.force and args.from_step <= 3))
    s4 = run_step4(force=(args.force and args.from_step <= 4))
    build_tables_and_summary(s1, s2, s3, s4)


if __name__ == "__main__":
    main()
