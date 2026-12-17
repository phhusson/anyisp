"""Stage 0 deterministic Bayer RAW canonicalization and sensor normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import median_filter, zoom

# (dy, dx) top-left crop offset to turn each native Bayer CFA into canonical RGGB.
CFA_TO_RGGB_OFFSET_YX: dict[str, tuple[int, int]] = {
    "RGGB": (0, 0),
    "GRBG": (0, 1),
    "GBRG": (1, 0),
    "BGGR": (1, 1),
}

# Mapping from native 2x2 [c00, c01, c10, c11] order -> canonical [R, Gr, Gb, B] order.
CFA_TO_RGGB_CHANNEL_ORDER: dict[str, tuple[int, int, int, int]] = {
    "RGGB": (0, 1, 2, 3),
    "GRBG": (1, 0, 3, 2),
    "GBRG": (2, 3, 0, 1),
    "BGGR": (3, 2, 1, 0),
}


@dataclass
class NormalizedRaw:
    """Output of Stage 0 deterministic sensor normalization."""

    rggb: np.ndarray  # float32 [H/2, W/2, 4] in canonical [R, Gr, Gb, B] order
    sat_mask: np.ndarray  # float32 [H/2, W/2, 4], 1.0 where raw sensor pixel was saturated
    crop_offset_yx: tuple[int, int]  # (dy, dx) pixels trimmed from top/left for RGGB alignment
    white_level: float
    black_level_rggb: tuple[float, float, float, float]


def reorder_4ch_to_rggb(values: Sequence[float], cfa: str) -> tuple[float, float, float, float]:
    """Reorder a native 2x2 [c00, c01, c10, c11] vector into canonical [R, Gr, Gb, B]."""
    cfa_u = cfa.upper()
    if cfa_u not in CFA_TO_RGGB_CHANNEL_ORDER:
        raise ValueError(f"Unsupported CFA pattern: {cfa!r}")
    if len(values) != 4:
        raise ValueError(f"Expected 4 channel values, got {len(values)}")
    idx = CFA_TO_RGGB_CHANNEL_ORDER[cfa_u]
    return (float(values[idx[0]]), float(values[idx[1]]), float(values[idx[2]]), float(values[idx[3]]))


def canonicalize_to_rggb(raw: np.ndarray, cfa: str) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop 0-1 px from top/left (and trim bottom/right to even dimensions) to align CFA to RGGB."""
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D Bayer array, got shape {raw.shape}")
    cfa_u = cfa.upper()
    if cfa_u not in CFA_TO_RGGB_OFFSET_YX:
        raise ValueError(f"Unsupported CFA pattern: {cfa!r}")

    dy, dx = CFA_TO_RGGB_OFFSET_YX[cfa_u]
    h, w = raw.shape
    h_even = ((h - dy) // 2) * 2
    w_even = ((w - dx) // 2) * 2
    if h_even <= 0 or w_even <= 0:
        raise ValueError(f"RAW image too small ({h}x{w}) for CFA {cfa_u}")
    return raw[dy : dy + h_even, dx : dx + w_even], (dy, dx)


def pack_rggb(raw_rggb: np.ndarray) -> np.ndarray:
    """Pack a 2D RGGB Bayer image [H, W] into [H/2, W/2, 4] ([R, Gr, Gb, B])."""
    if raw_rggb.ndim != 2:
        raise ValueError(f"Expected 2D array, got {raw_rggb.shape}")
    h, w = raw_rggb.shape
    if (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(f"Expected even dimensions for RGGB packing, got {h}x{w}")
    return np.stack(
        [
            raw_rggb[0::2, 0::2],  # R
            raw_rggb[0::2, 1::2],  # Gr
            raw_rggb[1::2, 0::2],  # Gb
            raw_rggb[1::2, 1::2],  # B
        ],
        axis=-1,
    )


def unpack_rggb(rggb: np.ndarray) -> np.ndarray:
    """Unpack [H/2, W/2, 4] ([R, Gr, Gb, B]) back into a 2D Bayer mosaic [H, W]."""
    if rggb.ndim != 3 or rggb.shape[-1] != 4:
        raise ValueError(f"Expected [H/2, W/2, 4] RGGB array, got {rggb.shape}")
    hh, hw, _ = rggb.shape
    out = np.empty((hh * 2, hw * 2), dtype=rggb.dtype)
    out[0::2, 0::2] = rggb[..., 0]
    out[0::2, 1::2] = rggb[..., 1]
    out[1::2, 0::2] = rggb[..., 2]
    out[1::2, 1::2] = rggb[..., 3]
    return out


def apply_hot_pixel_correction(
    rggb: np.ndarray,
    hot_pixels: Sequence[tuple[int, int, int]] | None = None,
    auto_outlier_threshold: float | None = None,
) -> np.ndarray:
    """Replace calibrated hot pixels (ch, y, x) and/or isolated extreme spikes in RGGB space."""
    out = rggb.copy()
    hh, hw, _ = out.shape

    if hot_pixels:
        for ch, y, x in hot_pixels:
            if not (0 <= ch < 4 and 0 <= y < hh and 0 <= x < hw):
                continue
            neighbors = []
            if y > 0:
                neighbors.append(out[y - 1, x, ch])
            if y + 1 < hh:
                neighbors.append(out[y + 1, x, ch])
            if x > 0:
                neighbors.append(out[y, x - 1, ch])
            if x + 1 < hw:
                neighbors.append(out[y, x + 1, ch])
            if neighbors:
                out[y, x, ch] = float(np.median(neighbors))

    if auto_outlier_threshold is not None and auto_outlier_threshold > 0.0:
        for ch in range(4):
            plane = out[..., ch]
            med = median_filter(plane, size=3, mode="reflect")
            diff = np.abs(plane - med)
            mask = diff > auto_outlier_threshold
            if np.any(mask):
                out[..., ch] = np.where(mask, med, plane)

    return out


def apply_lsc_grid(rggb: np.ndarray, lsc_grid: np.ndarray) -> np.ndarray:
    """Apply a smooth 4-channel Lens Shading Correction grid [4, rows, cols] to RGGB [H/2, W/2, 4]."""
    if lsc_grid.ndim != 3 or lsc_grid.shape[0] != 4:
        raise ValueError(f"Expected LSC grid shape [4, rows, cols], got {lsc_grid.shape}")
    hh, hw, _ = rggb.shape
    _, gh, gw = lsc_grid.shape
    zoom_y = hh / float(gh)
    zoom_x = hw / float(gw)

    out = np.empty_like(rggb, dtype=np.float32)
    for ch in range(4):
        gain = zoom(lsc_grid[ch].astype(np.float32), (zoom_y, zoom_x), order=1, mode="nearest")
        # Guard against +/-1 rounding mismatch in scipy.ndimage.zoom
        gain = gain[:hh, :hw]
        if gain.shape != (hh, hw):
            padded = np.ones((hh, hw), dtype=np.float32)
            padded[: gain.shape[0], : gain.shape[1]] = gain
            gain = padded
        out[..., ch] = rggb[..., ch] * gain
    return out


def normalize_raw(
    raw_u16: np.ndarray,
    cfa: str,
    white_level: float,
    black_level_native: Sequence[float] | None = None,
    black_level_rggb: Sequence[float] | None = None,
    lsc_grid: np.ndarray | None = None,
    hot_pixels: Sequence[tuple[int, int, int]] | None = None,
    auto_hot_pixel_threshold: float | None = None,
    sat_margin: float = 2.0,
    clip_negative: bool = False,
) -> NormalizedRaw:
    """Run full Stage 0 deterministic sensor normalization on a 2D Bayer RAW array.

    Notes:
      - Saturation mask is computed BEFORE black-level/LSC scaling so clipped pixels are preserved.
      - By default `clip_negative=False` preserves negative zero-mean read noise around black level
        so downstream denoising does not suffer a positive shadow bias.
    """
    raw_rggb_2d, offset_yx = canonicalize_to_rggb(raw_u16, cfa)
    packed = pack_rggb(raw_rggb_2d).astype(np.float32)

    sat_thresh = max(float(white_level) - float(sat_margin), 1.0)
    sat_mask = (packed >= sat_thresh).astype(np.float32)

    if black_level_rggb is not None:
        bl = tuple(float(v) for v in black_level_rggb)
    elif black_level_native is not None:
        bl = reorder_4ch_to_rggb(black_level_native, cfa)
    else:
        bl = (0.0, 0.0, 0.0, 0.0)

    bl_arr = np.array(bl, dtype=np.float32)[None, None, :]
    denom = np.maximum(float(white_level) - bl_arr, 1.0)
    norm = (packed - bl_arr) / denom

    if clip_negative:
        norm = np.maximum(norm, 0.0)

    if hot_pixels or auto_hot_pixel_threshold:
        norm = apply_hot_pixel_correction(
            norm,
            hot_pixels=hot_pixels,
            auto_outlier_threshold=auto_hot_pixel_threshold,
        )

    if lsc_grid is not None:
        norm = apply_lsc_grid(norm, lsc_grid)

    return NormalizedRaw(
        rggb=norm.astype(np.float32),
        sat_mask=sat_mask,
        crop_offset_yx=offset_yx,
        white_level=float(white_level),
        black_level_rggb=(bl[0], bl[1], bl[2], bl[3]),
    )
