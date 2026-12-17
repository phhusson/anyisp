"""Tier 1 & Tier 2 calibration fitting from AnyISP Capture Kit sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from anyisp.io import CaptureSession, canonicalize_to_rggb, normalize_raw, pack_rggb, reorder_4ch_to_rggb

from .profile import CcmAnchor, DeviceProfile, NoisePoint

# Standard Bradford-adapted CIE XYZ (D50) -> Linear sRGB (D65)
M_XYZ_D50_TO_SRGB = np.array(
    [
        [3.1338561, -1.6168667, -0.4906146],
        [-0.9787684, 1.9161415, 0.0334540],
        [0.0719453, -0.2289914, 1.4052427],
    ],
    dtype=np.float64,
)

# CIE XYZ reference white points for standard DNG illuminants
XYZ_D50 = np.array([0.96422, 1.00000, 0.82521], dtype=np.float64)
XYZ_D65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
XYZ_STDA = np.array([1.09850, 1.00000, 0.35585], dtype=np.float64)

# DNG ReferenceIlluminant enum -> (CCT_K, Duv)
DNG_ILLUMINANT_MAP: dict[int, tuple[float, float]] = {
    1: (5500.0, 0.0),  # Daylight
    2: (4200.0, 0.006),  # Fluorescent
    3: (2856.0, 0.0),  # Tungsten
    10: (6500.0, 0.0),  # Cloudy
    11: (7500.0, 0.0),  # Shade
    17: (2856.0, 0.0),  # Standard Light A
    18: (4874.0, 0.0),  # Standard Light B
    19: (6774.0, 0.0),  # Standard Light C
    20: (5503.0, 0.0),  # D55
    21: (6504.0, 0.0),  # D65
    22: (7504.0, 0.0),  # D75
    23: (5003.0, 0.0),  # D50
}


def _illuminant_xyz(illum_code: int | None) -> np.ndarray:
    if illum_code in (3, 17):
        return XYZ_STDA
    if illum_code in (21, 10, 19, 22):
        return XYZ_D65
    return XYZ_D50


def is_plausible_sensor_ccm(ccm: np.ndarray) -> bool:
    """Reject fake/stubbed vendor HAL matrices (e.g., Qualcomm sRGB->XYZ stubs yielding near-identity)."""
    if ccm.shape != (3, 3) or not np.all(np.isfinite(ccm)):
        return False
    diag = np.diag(ccm)
    if float(np.min(diag)) < 1.15 or float(np.mean(diag)) < 1.25 or float(np.max(diag)) > 3.5:
        return False
    return float(np.linalg.cond(ccm.astype(np.float64))) < 12.0


def dng_forward_matrix_to_cam_to_srgb(forward_matrix: np.ndarray) -> np.ndarray:
    """Convert DNG ForwardMatrix (white-balanced Camera_RGB -> XYZ_D50) to Camera_RGB_WB -> Linear sRGB."""
    fm = np.asarray(forward_matrix, dtype=np.float64)
    cam_wb_to_srgb = M_XYZ_D50_TO_SRGB @ fm
    row_sums = cam_wb_to_srgb.sum(axis=1, keepdims=True)
    cam_wb_to_srgb = cam_wb_to_srgb / np.where(np.abs(row_sums) < 1e-6, 1.0, row_sums)
    return cam_wb_to_srgb.astype(np.float32)


def dng_color_matrix_to_cam_to_srgb(
    color_matrix_xyz_to_cam: np.ndarray,
    calibration_matrix: np.ndarray | None = None,
    illuminant_code: int | None = None,
) -> np.ndarray:
    """Convert DNG ColorMatrix (XYZ -> Camera_RGB) to white-balanced Camera_RGB -> Linear sRGB.

    Uses the illuminant's actual CIE XYZ white point (StdA / D65 / D50) so tungsten ColorMatrix2
    does not lose red/green separation.
    """
    m = np.asarray(color_matrix_xyz_to_cam, dtype=np.float64)
    if calibration_matrix is not None:
        m = np.asarray(calibration_matrix, dtype=np.float64) @ m
    m_inv = np.linalg.inv(m)
    xyz_wp = _illuminant_xyz(illuminant_code)
    c_neutral = m @ xyz_wp
    cam_wb_to_srgb = M_XYZ_D50_TO_SRGB @ m_inv @ np.diag(c_neutral)
    row_sums = cam_wb_to_srgb.sum(axis=1, keepdims=True)
    cam_wb_to_srgb = cam_wb_to_srgb / np.where(np.abs(row_sums) < 1e-6, 1.0, row_sums)
    return cam_wb_to_srgb.astype(np.float32)


def fit_lsc_from_flatfield(
    rggb_flat: np.ndarray,
    grid_rows: int = 13,
    grid_cols: int = 17,
    smooth_sigma: float = 0.45,
    max_gain: float = 4.0,
) -> np.ndarray:
    """Fit a smooth 4-channel Lens Shading Correction grid [4, grid_rows, grid_cols].

    - Knot centers are endpoint-aligned ([0 .. hh-1] x [0 .. hw-1]) matching bilinear zoom
      and Android Camera2 LensShadingMap conventions.
    - Cancels both radial/asymmetric luminance vignetting AND corner chroma shading.
    - Normalizes R and B individually to 1.0 at center (preserving center WB), while normalizing
      Gr and Gb to their shared center green mean (automatically fixing Gr/Gb green imbalance).
    """
    hh, hw, _ = rggb_flat.shape
    y_centers = np.linspace(0.0, hh - 1.0, grid_rows)
    x_centers = np.linspace(0.0, hw - 1.0, grid_cols)
    half_y = max(1, int(round(hh / (2.0 * max(grid_rows - 1, 1)))))
    half_x = max(1, int(round(hw / (2.0 * max(grid_cols - 1, 1)))))

    block_med = np.empty((4, grid_rows, grid_cols), dtype=np.float32)
    for r, yc in enumerate(y_centers):
        y0 = max(0, int(round(yc)) - half_y)
        y1 = min(hh, int(round(yc)) + half_y + 1)
        for c, xc in enumerate(x_centers):
            x0 = max(0, int(round(xc)) - half_x)
            x1 = min(hw, int(round(xc)) + half_x + 1)
            patch = rggb_flat[y0:y1, x0:x1, :]
            block_med[:, r, c] = np.median(patch.reshape(-1, 4), axis=0)

    # Smooth gently to suppress sensor noise without pulling down steep corner rolloff
    smooth = np.empty_like(block_med)
    for ch in range(4):
        smooth[ch] = gaussian_filter(block_med[ch], sigma=smooth_sigma, mode="nearest") if smooth_sigma > 0 else block_med[ch]

    # Reference center value (median of central 3x3 grid cells)
    cr0, cr1 = max(0, grid_rows // 2 - 1), min(grid_rows, grid_rows // 2 + 2)
    cc0, cc1 = max(0, grid_cols // 2 - 1), min(grid_cols, grid_cols // 2 + 2)
    center_vals = np.array([float(np.median(smooth[ch, cr0:cr1, cc0:cc1])) for ch in range(4)], dtype=np.float32)
    g_center = 0.5 * (center_vals[1] + center_vals[2])
    refs = np.array([center_vals[0], g_center, g_center, center_vals[3]], dtype=np.float32)

    grid = np.empty_like(smooth)
    for ch in range(4):
        safe_smooth = np.maximum(smooth[ch], max(refs[ch] / max_gain, 1e-5))
        grid[ch] = np.clip(refs[ch] / safe_smooth, 0.5, max_gain)
    return grid.astype(np.float32)


def _extract_matrix(obj: Any) -> np.ndarray | None:
    if isinstance(obj, dict) and isinstance(obj.get("matrix"), list):
        arr = np.asarray(obj["matrix"], dtype=np.float64)
        if arr.shape == (3, 3):
            return arr
    return None


def calibrate_from_session(
    session_dir: str | Path,
    import_oem_ccms: bool = True,
    lsc_rows: int = 13,
    lsc_cols: int = 17,
) -> DeviceProfile:
    """Fit a Tier 1 (+ optional OEM CCM Tier 2) DeviceProfile from an Android Capture Kit session."""
    session = CaptureSession(session_dir)
    cfa = session.cfa_pattern
    white_level = session.white_level
    static_bl_rggb = reorder_4ch_to_rggb(session.static_black_level_native, cfa)

    # 1. Analyze Dark Sweep frames: exact black level, zero-clamping detection, read/row/col noise, hot pixels
    dark_shots = session.dark_shots()
    zero_pedestal_clamped = False
    bl_rggb = static_bl_rggb
    noise_points: list[NoisePoint] = []
    hot_pixel_counts: dict[tuple[int, int, int], int] = {}

    # Deduplicate by actual settled sensitivity (keep last frame if an older app had pipeline lag)
    dark_by_iso: dict[int, Any] = {}
    for idx, shot in enumerate(dark_shots):
        iso_key = shot.sensitivity if shot.sensitivity is not None else -(idx + 1)
        dark_by_iso[iso_key] = shot

    bl_estimates = []
    for iso_key, shot in sorted(dark_by_iso.items(), key=lambda kv: kv[0]):
        raw_u16 = shot.load_raw16()
        raw_2d, _ = canonicalize_to_rggb(raw_u16, cfa)
        packed = pack_rggb(raw_2d).astype(np.float32)

        frac_zero = float(np.mean(packed == 0.0))
        if frac_zero > 0.30 and max(static_bl_rggb) < 1.0:
            zero_pedestal_clamped = True

        if zero_pedestal_clamped:
            ch_bl = np.zeros(4, dtype=np.float32)
            # Half-normal clipped at 0: E[X^2] = sigma^2 for X = max(N(0, sigma^2), 0) * 2
            # Because half the mass is clamped to 0, E[max(Z,0)^2] = 0.5 * sigma^2 -> sigma = sqrt(2 * mean(x^2))
            sigma_dn = float(np.sqrt(2.0 * float(np.mean(packed * packed))))
            centered = packed
        else:
            ch_bl = np.median(packed.reshape(-1, 4), axis=0).astype(np.float32)
            bl_estimates.append(ch_bl)
            centered = packed - ch_bl[None, None, :]
            # Robust MAD-based pixel noise std (fallback to std if quantized MAD == 0)
            mad = float(np.median(np.abs(centered)))
            sigma_dn = 1.4826 * mad if mad > 0.0 else float(np.std(centered))

        # Row and column banding estimates (in quadrature above white pixel noise)
        hh, hw, _ = centered.shape
        row_var = float(np.mean([np.var(centered[:, :, ch].mean(axis=1)) for ch in range(4)]))
        col_var = float(np.mean([np.var(centered[:, :, ch].mean(axis=0)) for ch in range(4)]))
        row_sigma_dn = float(np.sqrt(max(row_var - (sigma_dn * sigma_dn) / max(hw, 1), 0.0)))
        col_sigma_dn = float(np.sqrt(max(col_var - (sigma_dn * sigma_dn) / max(hh, 1), 0.0)))

        denom = max(white_level - float(np.mean(ch_bl)), 1.0)
        if shot.sensitivity is not None:
            noise_points.append(
                NoisePoint(
                    sensitivity=float(shot.sensitivity),
                    sigma_r_norm=sigma_dn / denom,
                    row_sigma_norm=row_sigma_dn / denom,
                    col_sigma_norm=col_sigma_dn / denom,
                )
            )

        # Hot pixel candidates: far above dark floor (at least 12 sigma and >= 3% of white level)
        hp_thresh = max(12.0 * max(sigma_dn, 1.0), 0.03 * denom)
        ys, xs, cs = np.where(centered > hp_thresh)
        if ys.size <= 4096:
            for ch, y, x in zip(cs.tolist(), ys.tolist(), xs.tolist()):
                key = (ch, y, x)
                hot_pixel_counts[key] = hot_pixel_counts.get(key, 0) + 1

    if zero_pedestal_clamped:
        bl_rggb = (0.0, 0.0, 0.0, 0.0)
    elif bl_estimates:
        med_bl = np.median(np.stack(bl_estimates, axis=0), axis=0)
        bl_rggb = tuple(float(v) for v in med_bl)

    min_votes = 2 if len(dark_by_iso) >= 2 else 1
    hot_pixels = sorted(k for k, cnt in hot_pixel_counts.items() if cnt >= min_votes)[:2048]

    # 2. Fit Lens Shading Correction (LSC) from Uniform White Flat-Field
    lsc_grid: np.ndarray | None = None
    lsc_notes: dict[str, Any] = {}
    ff_shot = session.flatfield_shot()
    if ff_shot is not None:
        ff_norm = normalize_raw(
            ff_shot.load_raw16(),
            cfa=cfa,
            white_level=white_level,
            black_level_rggb=bl_rggb,
            hot_pixels=hot_pixels,
            clip_negative=True,
        )
        lsc_grid = fit_lsc_from_flatfield(ff_norm.rggb, grid_rows=lsc_rows, grid_cols=lsc_cols)
        lsc_notes = {
            "source_shot": ff_shot.basename,
            "grid_shape": list(lsc_grid.shape),
            "min_gain": float(lsc_grid.min()),
            "max_gain": float(lsc_grid.max()),
        }

    # 3. Extract Neutral WB Reference from Gray Patch ROI (after BL + LSC)
    neutral_wb_ref: tuple[float, float, float] | None = None
    gray_notes: dict[str, Any] = {}
    gray_shot = session.gray_patch_shot()
    if gray_shot is not None and gray_shot.gray_roi_sensor_px is not None:
        g_norm = normalize_raw(
            gray_shot.load_raw16(),
            cfa=cfa,
            white_level=white_level,
            black_level_rggb=bl_rggb,
            lsc_grid=lsc_grid,
            hot_pixels=hot_pixels,
            clip_negative=True,
        )
        dy, dx = g_norm.crop_offset_yx
        left, top, right, bottom = gray_shot.gray_roi_sensor_px
        hh, hw, _ = g_norm.rggb.shape
        x0 = max(0, (left - dx) // 2)
        y0 = max(0, (top - dy) // 2)
        x1 = min(hw, max(x0 + 1, (right - dx) // 2))
        y1 = min(hh, max(y0 + 1, (bottom - dy) // 2))
        roi_patch = g_norm.rggb[y0:y1, x0:x1, :]
        meds = np.median(roi_patch.reshape(-1, 4), axis=0)
        g_med = 0.5 * (float(meds[1]) + float(meds[2]))
        if meds[0] > 1e-5 and meds[3] > 1e-5 and g_med > 1e-5:
            neutral_wb_ref = (g_med / float(meds[0]), 1.0, g_med / float(meds[3]))
            gray_notes = {
                "source_shot": gray_shot.basename,
                "roi_rggb_medians": [float(v) for v in meds],
                "oem_wb_gains": list(gray_shot.oem_wb_gains) if gray_shot.oem_wb_gains else None,
            }

    # 4. Optional OEM DNG ForwardMatrix1/2 (preferred per DNG Spec) or ColorMatrix1/2 import
    # Automatically rejects stubbed/fake HAL matrices (e.g., Qualcomm sRGB->XYZ stubs).
    ccms: list[CcmAnchor] = []
    if import_oem_ccms:
        cp = session.chars_parsed
        for idx_num in (1, 2):
            fm = _extract_matrix(cp.get(f"forward_matrix_{idx_num}"))
            cm = _extract_matrix(cp.get(f"color_transform_{idx_num}"))
            cal = _extract_matrix(cp.get(f"calibration_transform_{idx_num}"))
            illum_code = cp.get(f"reference_illuminant_{idx_num}")
            cct, duv = DNG_ILLUMINANT_MAP.get(int(illum_code) if illum_code is not None else 21, (5500.0, 0.0))

            ccm: np.ndarray | None = None
            src_name = ""
            if fm is not None:
                cand = dng_forward_matrix_to_cam_to_srgb(fm)
                if is_plausible_sensor_ccm(cand):
                    ccm = cand
                    src_name = f"oem_dng_forward_matrix_{idx_num}"
            if ccm is None and cm is not None:
                try:
                    cand = dng_color_matrix_to_cam_to_srgb(cm, cal, illuminant_code=illum_code)
                    if is_plausible_sensor_ccm(cand):
                        ccm = cand
                        src_name = f"oem_dng_color_transform_{idx_num}"
                except np.linalg.LinAlgError:
                    pass
            if ccm is not None:
                ccms.append(
                    CcmAnchor(
                        cct_k=cct,
                        duv=duv,
                        matrix_cam_to_srgb=ccm.tolist(),
                        source=src_name,
                    )
                )

    tier = 0
    if dark_shots or ff_shot or gray_shot:
        tier = 1
    if ccms and len(noise_points) >= 2:
        tier = 2

    return DeviceProfile(
        device_id=session.device_slug,
        camera_id=str(session.session_info.get("camera_id", "0")),
        cfa_pattern=cfa,
        white_level=white_level,
        black_level_rggb=bl_rggb,
        zero_pedestal_clamped=zero_pedestal_clamped,
        hot_pixels_rggb=hot_pixels,
        lsc_grid_rggb=lsc_grid.tolist() if lsc_grid is not None else None,
        neutral_wb_ref=neutral_wb_ref,
        noise_points=noise_points,
        ccms=ccms,
        calibration_tier=tier,
        notes={
            "session_name": session.session_dir.name,
            "device_info": session.device_info,
            "lsc": lsc_notes,
            "gray_patch": gray_notes,
        },
    )
