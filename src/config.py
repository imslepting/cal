"""Centralized configuration for the 102MP NGC 7000 preprocessing pipeline."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LIGHTS_DIR = DATA_DIR / "lights"
DARKS_DIR = DATA_DIR / "darks"
BIAS_DIR = DATA_DIR / "bias"
FLATS_DIR = DATA_DIR / "flats"
SIRIL_DIR = DATA_DIR / "siril_outputs"

RESULTS_DIR = ROOT_DIR / "results"
FITS_DIR = RESULTS_DIR / "fits"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"

# Sensor & Image Geometry (Fujifilm GFX100S visible RGGB area)
IMG_H = 8746
IMG_W = 11662
BAYER_PATTERN = "RGGB"

# Standardized NGC 7000 ROIs: (y0, y1, x0, x1) in full-resolution coordinates
# - ROI_bg: LDN 935 "Gulf of Mexico" dark dust bay (minimal stars/nebulosity)
# - ROI_nebula: Cygnus Wall high-brightness H-alpha ionization front
# - ROI_stars_center: Central 2048x2048 field for FWHM & eccentricity
# - ROI_stars_corners: 4 extreme 1500x1500 corners (with 150px border safety margin)
# - ROI_lms_lab: 1024x1024 mixed region straddling dark dust, bright stars, and Cygnus Wall
ROIS = {
    "ROI_bg": (1700, 2212, 5350, 5862),
    "ROI_nebula": (2000, 2512, 7100, 7612),
    "ROI_stars_center": (3349, 5397, 4807, 6855),
    "ROI_stars_corners": {
        "TL": (150, 1650, 150, 1650),
        "TR": (150, 1650, 10012, 11512),
        "BL": (7096, 8596, 150, 1650),
        "BR": (7096, 8596, 10012, 11512),
    },
    "ROI_lms_lab": (1600, 2624, 6000, 7024),
}

# Calibration / Step 1 Parameters
HOT_PIXEL_TOP_PERCENT = 0.003     # Legacy fallback threshold
HOT_PIXEL_MIN_RESIDUAL_ADU = 500.0  # True high-SNR hot pixels in Master Dark (eliminates noise-tail dilution)
SATURATION_ADU = 60000.0          # Exclude saturated star cores from dark LSM
CHUNK_ROWS = 1094                 # ~8 chunks of 8746 rows to keep RAM well below 8 GB

# Alignment / Step 2 Parameters
ALIGN_MAX_STARS = 240
ALIGN_GRID_DIV = 4           # 4x4 spatial grid to guarantee corner star coverage
ALIGN_INLIER_MAD_K = 2.5     # Robust trimmed LSM threshold

# Stacking / Step 3 Parameters
STACK_SIGMA_LOW = 3.0
STACK_SIGMA_HIGH = 3.0
STACK_CHUNK_ROWS = 512       # Streaming chunk size for 16-frame float32 RGB memmap

# Denoising / Step 4 Parameters
LMS_ETAS = [1e-4, 1e-3, 1e-2, 5e-2]
LMS_DIVERGE_ETA = 2.0        # Exceeds 2/lambda_max on bright stars to demonstrate true divergence
NLMS_ETA = 0.25
GNLMS_ETA = 0.40             # Noise-Gated 2D-NLMS step size
NLMS_EPS = 1e-5
LMS_WINDOW_SIZE = 3
