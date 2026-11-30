"""I/O utilities for .RAF reading, float32 Malvar-He-Cutler debayering, FITS R/W, and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rawpy
from astropy.io import fits
from astropy.visualization import ZScaleInterval
from numba import njit, prange

from .config import CHUNK_ROWS


def list_raf_files(directory: Path) -> list[Path]:
    """Return sorted list of .RAF files in a directory."""
    files = sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".raf"]
    )
    if not files:
        raise FileNotFoundError(f"No .RAF files found in {directory}")
    return files


def read_raf_raw(path: Path | str, dtype=np.float32) -> np.ndarray:
    """Read visible RGGB Bayer CFA array from a Fujifilm .RAF file."""
    with rawpy.imread(str(path)) as raw:
        arr = raw.raw_image_visible.astype(dtype, copy=True)
    return arr


def chunked_median_raf(
    paths: Sequence[Path],
    subtract_master: np.ndarray | None = None,
    chunk_rows: int = CHUNK_ROWS,
) -> np.ndarray:
    """Compute pixel-wise temporal median of .RAF frames in row chunks to bound RAM.

    Note: Reads each frame once into a temporary float32 memmap or streams strips.
    Because rawpy decompresses full frames, reading once into a disk-backed float32
    memmap and computing median per row-strip avoids 18x full-frame RAM usage.
    """
    n = len(paths)
    first = read_raf_raw(paths[0], dtype=np.float32)
    h, w = first.shape

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        mm_path = Path(tmpdir) / "stack.dat"
        mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, h, w))
        if subtract_master is not None:
            mm[0] = first - subtract_master
        else:
            mm[0] = first
        del first

        for i, p in enumerate(paths[1:], start=1):
            arr = read_raf_raw(p, dtype=np.float32)
            if subtract_master is not None:
                arr -= subtract_master
            mm[i] = arr
            del arr
        mm.flush()

        out = np.empty((h, w), dtype=np.float32)
        for y0 in range(0, h, chunk_rows):
            y1 = min(y0 + chunk_rows, h)
            out[y0:y1] = np.median(mm[:, y0:y1, :], axis=0)
        del mm
    return out


@njit(parallel=True, fastmath=True, cache=True)
def debayer_rggb_malvar(cfa: np.ndarray) -> np.ndarray:
    """5x5 Malvar-He-Cutler gradient-corrected linear RGGB debayering in float32.

    Operates directly in floating point so calibrated noise around zero is neither
    quantized nor clipped. Assumes cfa[0,0]=R, cfa[0,1]=G, cfa[1,0]=G, cfa[1,1]=B.
    """
    h, w = cfa.shape
    rgb = np.empty((h, w, 3), dtype=np.float32)

    for y in prange(h):
        # Clamp 2-pixel border safely via reflection-like index clamping
        ym1 = y - 1 if y >= 1 else 1
        ym2 = y - 2 if y >= 2 else (2 - y)
        yp1 = y + 1 if y + 1 < h else h - 2
        yp2 = y + 2 if y + 2 < h else 2 * h - y - 3
        y_even = (y & 1) == 0

        for x in range(w):
            xm1 = x - 1 if x >= 1 else 1
            xm2 = x - 2 if x >= 2 else (2 - x)
            xp1 = x + 1 if x + 1 < w else w - 2
            xp2 = x + 2 if x + 2 < w else 2 * w - x - 3
            x_even = (x & 1) == 0

            c = cfa[y, x]

            if y_even and x_even:
                # At R pixel
                r_val = c
                g_val = (
                    4.0 * c
                    + 2.0 * (cfa[ym1, x] + cfa[yp1, x] + cfa[y, xm1] + cfa[y, xp1])
                    - (cfa[ym2, x] + cfa[yp2, x] + cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125
                b_val = (
                    6.0 * c
                    + 2.0 * (cfa[ym1, xm1] + cfa[ym1, xp1] + cfa[yp1, xm1] + cfa[yp1, xp1])
                    - 1.5 * (cfa[ym2, x] + cfa[yp2, x] + cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125
            elif (not y_even) and (not x_even):
                # At B pixel
                b_val = c
                g_val = (
                    4.0 * c
                    + 2.0 * (cfa[ym1, x] + cfa[yp1, x] + cfa[y, xm1] + cfa[y, xp1])
                    - (cfa[ym2, x] + cfa[yp2, x] + cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125
                r_val = (
                    6.0 * c
                    + 2.0 * (cfa[ym1, xm1] + cfa[ym1, xp1] + cfa[yp1, xm1] + cfa[yp1, xp1])
                    - 1.5 * (cfa[ym2, x] + cfa[yp2, x] + cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125
            elif y_even and (not x_even):
                # At G pixel on R-row (R is left/right, B is top/bottom)
                g_val = c
                r_val = (
                    5.0 * c
                    + 4.0 * (cfa[y, xm1] + cfa[y, xp1])
                    - (
                        cfa[y, xm2]
                        + cfa[y, xp2]
                        + cfa[ym1, xm1]
                        + cfa[ym1, xp1]
                        + cfa[yp1, xm1]
                        + cfa[yp1, xp1]
                    )
                    + 0.5 * (cfa[ym2, x] + cfa[yp2, x])
                ) * 0.125
                b_val = (
                    5.0 * c
                    + 4.0 * (cfa[ym1, x] + cfa[yp1, x])
                    - (
                        cfa[ym2, x]
                        + cfa[yp2, x]
                        + cfa[ym1, xm1]
                        + cfa[ym1, xp1]
                        + cfa[yp1, xm1]
                        + cfa[yp1, xp1]
                    )
                    + 0.5 * (cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125
            else:
                # At G pixel on B-row (B is left/right, R is top/bottom)
                g_val = c
                b_val = (
                    5.0 * c
                    + 4.0 * (cfa[y, xm1] + cfa[y, xp1])
                    - (
                        cfa[y, xm2]
                        + cfa[y, xp2]
                        + cfa[ym1, xm1]
                        + cfa[ym1, xp1]
                        + cfa[yp1, xm1]
                        + cfa[yp1, xp1]
                    )
                    + 0.5 * (cfa[ym2, x] + cfa[yp2, x])
                ) * 0.125
                r_val = (
                    5.0 * c
                    + 4.0 * (cfa[ym1, x] + cfa[yp1, x])
                    - (
                        cfa[ym2, x]
                        + cfa[yp2, x]
                        + cfa[ym1, xm1]
                        + cfa[ym1, xp1]
                        + cfa[yp1, xm1]
                        + cfa[yp1, xp1]
                    )
                    + 0.5 * (cfa[y, xm2] + cfa[y, xp2])
                ) * 0.125

            rgb[y, x, 0] = r_val
            rgb[y, x, 1] = g_val
            rgb[y, x, 2] = b_val

    return rgb


def write_fits(path: Path | str, data: np.ndarray, header_info: dict | None = None) -> None:
    """Write 2D (H, W) or 3D RGB (H, W, 3) float32 array to standard FITS (C, H, W)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 3:
        # Siril/Astropy FITS standard for RGB is (3, H, W)
        arr = np.moveaxis(arr, -1, 0)
    hdu = fits.PrimaryHDU(arr)
    if header_info:
        for k, v in header_info.items():
            hdu.header[str(k)[:8].upper()] = v
    hdu.writeto(path, overwrite=True)


def read_fits(path: Path | str) -> tuple[np.ndarray, fits.Header]:
    """Read 2D or 3D FITS image and return (H, W) or (H, W, 3) float32 array."""
    with fits.open(path, memmap=False) as hdul:
        data = hdul[0].data.astype(np.float32)
        header = hdul[0].header.copy()
    if data.ndim == 3 and data.shape[0] == 3:
        data = np.moveaxis(data, 0, -1)
    return data, header


# Fujifilm GFX100S Daylight White Balance normalized to G=1.0 (from RAF metadata)
GFX100S_DAYLIGHT_WB = np.array([1.900273 / 0.946000, 1.0, 1.371683 / 0.946000], dtype=np.float32)


def get_zscale_limits(img: np.ndarray, contrast: float = 0.25) -> list[tuple[float, float]] | dict:
    """Compute display stretch parameters.

    For 2D grayscale images, returns [(vmin, vmax)] from ZScaleInterval.
    For 3D RGB astro images, performs Background Neutralization + GFX100S Daylight WB
    + Linked Luminance ZScale so sky background remains neutral dark gray and H-alpha
    nebula retains natural crimson color without unlinked per-channel color casts.
    """
    z = ZScaleInterval(contrast=contrast)
    if img.ndim == 2:
        step = max(1, min(img.shape) // 1024)
        return [z.get_limits(img[::step, ::step])]

    h, w, _ = img.shape
    step = max(1, min(h, w) // 1024)
    sample = img[::step, ::step, :].astype(np.float32)

    # Estimate dark-sky background floor per channel (use low quantile of interior)
    if h > 2000 and w > 2000:
        # Full-frame: sample LDN 935 dark Gulf of Mexico region (scaled)
        from .config import ROIS

        y0, y1, x0, x1 = ROIS["ROI_bg"]
        bg_patch = img[y0:y1:4, x0:x1:4, :].astype(np.float32)
        bg = np.array([np.percentile(bg_patch[:, :, c], 35) for c in range(3)], dtype=np.float32)
    else:
        # Crop / small preview: ignore exact 0.0 warp borders if any
        bg = np.zeros(3, dtype=np.float32)
        for c in range(3):
            vals = sample[:, :, c]
            nz = vals[vals != 0.0]
            ref_v = nz if len(nz) > 100 else vals.ravel()
            bg[c] = float(np.percentile(ref_v, 15))

    wb = GFX100S_DAYLIGHT_WB
    corr = (sample - bg[None, None, :]) * wb[None, None, :]
    lum = 0.2126 * corr[:, :, 0] + 0.7152 * corr[:, :, 1] + 0.0722 * corr[:, :, 2]

    # Measure background noise MAD so dark sky sits around ~0.04..0.06 (no crushed black)
    lum_low = lum[lum <= np.percentile(lum, 40)]
    if len(lum_low) > 50:
        l_med = float(np.median(lum_low))
        l_mad = float(np.median(np.abs(lum_low - l_med))) * 1.4826
    else:
        l_med = float(np.percentile(lum, 10))
        l_mad = float(np.std(lum)) * 0.2

    v_lo = l_med - 1.2 * max(l_mad, 15.0)
    v_hi = float(np.percentile(lum, 99.5))
    return {
        "mode": "astro_linked",
        "bg": bg,
        "wb": wb,
        "v_lo": float(v_lo),
        "v_hi": float(max(v_hi, v_lo + 100.0)),
    }


def apply_stretch(
    img: np.ndarray,
    limits: Sequence[tuple[float, float]] | dict | None = None,
    asinh_a: float = 0.06,
) -> np.ndarray:
    """Apply consistent linear-plus-gentle-asinh stretch to [0, 1] float32 for display."""
    arr = np.asarray(img, dtype=np.float32)
    if limits is None:
        limits = get_zscale_limits(arr)

    if arr.ndim == 2:
        vmin, vmax = limits[0]
        norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        if asinh_a > 0:
            norm = np.arcsinh(norm / asinh_a) / np.arcsinh(1.0 / asinh_a)
        return norm

    if isinstance(limits, dict) and limits.get("mode") == "astro_linked":
        bg = limits["bg"][None, None, :]
        wb = limits["wb"][None, None, :]
        v_lo = limits["v_lo"]
        v_hi = limits["v_hi"]
        corr = (arr - bg) * wb
        norm = np.clip((corr - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
        if asinh_a > 0:
            norm = np.arcsinh(norm / asinh_a) / np.arcsinh(1.0 / asinh_a)
        return norm.astype(np.float32)

    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        vmin, vmax = limits[c]
        norm = np.clip((arr[:, :, c] - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        if asinh_a > 0:
            norm = np.arcsinh(norm / asinh_a) / np.arcsinh(1.0 / asinh_a)
        out[:, :, c] = norm
    return out


def save_rgb_preview(
    img: np.ndarray,
    out_path: Path | str,
    max_width: int = 1800,
    limits: Sequence[tuple[float, float]] | dict | None = None,
    title: str | None = None,
    rois: dict | None = None,
) -> None:
    """Downsample and save an RGB/grayscale FITS/array as a stretched PNG preview."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if limits is None:
        limits = get_zscale_limits(img)
    h, w = img.shape[:2]
    scale = min(1.0, max_width / float(w))
    if scale < 1.0:
        small = cv2.resize(
            img,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = img
    stretched = apply_stretch(small, limits=limits, asinh_a=0.06)
    if title is None and rois is None:
        if stretched.ndim == 2:
            cv2.imwrite(str(out_path), (stretched * 255).astype(np.uint8))
        else:
            cv2.imwrite(str(out_path), (stretched[:, :, ::-1] * 255).astype(np.uint8))
        return

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)
    ax.imshow(stretched, cmap="gray" if stretched.ndim == 2 else None)
    if rois:
        import matplotlib.patches as patches

        colors = ["cyan", "magenta", "yellow", "lime", "orange"]
        idx = 0
        for name, val in rois.items():
            color = colors[idx % len(colors)]
            idx += 1
            if isinstance(val, dict):
                for sub_name, (y0, y1, x0, x1) in val.items():
                    rect = patches.Rectangle(
                        (x0 * scale, y0 * scale),
                        (x1 - x0) * scale,
                        (y1 - y0) * scale,
                        linewidth=1.5,
                        edgecolor=color,
                        facecolor="none",
                    )
                    ax.add_patch(rect)
                    ax.text(
                        x0 * scale + 5,
                        y0 * scale + 25,
                        f"{name}:{sub_name}",
                        color=color,
                        fontsize=8,
                        fontweight="bold",
                    )
            else:
                y0, y1, x0, x1 = val
                rect = patches.Rectangle(
                    (x0 * scale, y0 * scale),
                    (x1 - x0) * scale,
                    (y1 - y0) * scale,
                    linewidth=2.0,
                    edgecolor=color,
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    x0 * scale + 5,
                    max(15, y0 * scale - 8),
                    name,
                    color=color,
                    fontsize=9,
                    fontweight="bold",
                )
    if title:
        ax.set_title(title, fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
