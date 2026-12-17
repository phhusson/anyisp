#!/usr/bin/env python3
"""Calibrate a DeviceProfile from an AnyISP Android capture session and render diagnostics.

Usage:
    python3 scripts/calibrate.py sessions/sessions/<session_dir> --render-diagnostics
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Allow running directly without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.io import CaptureSession, normalize_raw


def linear_srgb_to_u8(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def render_classical_baseline(
    rggb: np.ndarray,
    wb_gains: tuple[float, float, float],
    ccm: np.ndarray,
    exposure_scale: float | None = None,
) -> np.ndarray:
    """Fast half-res classical Stage 0 -> WB -> CCM -> filmic tone -> sRGB diagnostic render."""
    r = rggb[..., 0] * wb_gains[0]
    g = 0.5 * (rggb[..., 1] + rggb[..., 2]) * wb_gains[1]
    b = rggb[..., 3] * wb_gains[2]
    cam = np.stack([r, g, b], axis=-1)
    cam = np.maximum(cam, 0.0)

    if exposure_scale is None:
        # Auto-expose 98th percentile luminance nicely to ~0.85
        lum = 0.2126 * cam[..., 0] + 0.7152 * cam[..., 1] + 0.0722 * cam[..., 2]
        p98 = float(np.percentile(lum, 98.0))
        exposure_scale = 0.85 / max(p98, 1e-4)
        exposure_scale = float(np.clip(exposure_scale, 0.5, 12.0))

    lin_srgb = np.einsum("ij,...j->...i", ccm, cam * exposure_scale)
    lin_srgb = np.maximum(lin_srgb, 0.0)
    # Gentle Reinhard-like highlight rolloff (keeps DSLR-neutral contrast without hard clipping)
    lin_srgb = lin_srgb / (1.0 + 0.25 * lin_srgb) * 1.25
    return linear_srgb_to_u8(lin_srgb)


def save_resized(img_u8: np.ndarray, out_path: Path, max_w: int = 1024) -> None:
    im = Image.fromarray(img_u8)
    if im.width > max_w:
        im = im.resize((max_w, max(1, int(im.height * (max_w / im.width)))), Image.Resampling.BILINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def render_diagnostics(session: CaptureSession, profile: DeviceProfile, out_dir: Path) -> None:
    lsc = profile.lsc_array()

    # 1. Flat-field BEFORE vs AFTER LSC side-by-side
    ff = session.flatfield_shot()
    if ff is not None and lsc is not None:
        raw = ff.load_raw16()
        before = normalize_raw(raw, profile.cfa_pattern, profile.white_level, black_level_rggb=profile.black_level_rggb, clip_negative=True)
        after = normalize_raw(raw, profile.cfa_pattern, profile.white_level, black_level_rggb=profile.black_level_rggb, lsc_grid=lsc, clip_negative=True)

        def _ff_vis(arr: np.ndarray) -> np.ndarray:
            rgb = np.stack([arr[..., 0], 0.5 * (arr[..., 1] + arr[..., 2]), arr[..., 3]], axis=-1)
            m = rgb.reshape(-1, 3).mean(axis=0) + 1e-6
            rgb = rgb * (m[1] / m)[None, None, :]
            rgb = rgb / max(float(np.percentile(rgb, 99.0)), 1e-4) * 0.85
            return linear_srgb_to_u8(rgb)

        # Compute flatness metric (corner-to-center ratio before vs after)
        def _uniformity(arr: np.ndarray) -> float:
            g = 0.5 * (arr[..., 1] + arr[..., 2])
            p05, p95 = np.percentile(g, [5, 95])
            return float(p05 / max(p95, 1e-6))

        print(
            f"  LSC uniformity (p05/p95 green): BEFORE={_uniformity(before.rggb):.3f} -> "
            f"AFTER={_uniformity(after.rggb):.3f}"
        )
        side = np.concatenate([_ff_vis(before.rggb), _ff_vis(after.rggb)], axis=1)
        save_resized(side, out_dir / "diag_01_lsc_before_after.png", max_w=1600)

    # 2. Render gray patch + test scenes with calibrated profile
    ccm = profile.interpolate_ccm(cct_k=5000.0)
    shots = ([session.gray_patch_shot()] if session.gray_patch_shot() else []) + session.scene_shots()
    for shot in shots:
        if shot is None:
            continue
        norm = normalize_raw(
            shot.load_raw16(),
            cfa=profile.cfa_pattern,
            white_level=profile.white_level,
            black_level_rggb=profile.black_level_rggb,
            lsc_grid=lsc,
            hot_pixels=profile.hot_pixels_rggb,
        )
        wb = shot.oem_wb_gains or profile.neutral_wb_ref or (1.5, 1.0, 1.5)
        img_u8 = render_classical_baseline(norm.rggb, wb_gains=wb, ccm=ccm)
        save_resized(img_u8, out_dir / f"diag_{shot.basename}.png", max_w=1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate an AnyISP DeviceProfile from a capture session.")
    ap.add_argument("session_dir", type=Path, help="Path to captured session directory")
    ap.add_argument("--out", type=Path, default=None, help="Output device_profile.json path")
    ap.add_argument("--no-oem-ccm", action="store_true", help="Do not import OEM DNG ColorTransform1/2")
    ap.add_argument("--render-diagnostics", action="store_true", help="Render before/after LSC & scene PNGs")
    args = ap.parse_args()

    profile = calibrate_from_session(args.session_dir, import_oem_ccms=not args.no_oem_ccm)
    out_path = args.out or (args.session_dir / "device_profile.json")
    profile.save(out_path)

    print(f"Saved DeviceProfile -> {out_path}")
    print(f"  device_id           : {profile.device_id} (tier={profile.calibration_tier})")
    print(f"  cfa / white / bl    : {profile.cfa_pattern} / {profile.white_level:.0f} / {[round(v, 2) for v in profile.black_level_rggb]} (zero_clamped={profile.zero_pedestal_clamped})")
    print(f"  hot_pixels          : {len(profile.hot_pixels_rggb)}")
    print(f"  neutral_wb_ref      : {tuple(round(v, 3) for v in profile.neutral_wb_ref) if profile.neutral_wb_ref else None}")
    print(f"  ccms                : {len(profile.ccms)} anchor(s)")
    for pt in profile.noise_points:
        print(
            f"  noise @ ISO {pt.sensitivity:6.0f} : "
            f"sigma_r={pt.sigma_r_norm:.5f} ({pt.sigma_r_norm * profile.white_level:.2f} DN), "
            f"row_band={pt.row_sigma_norm * profile.white_level:.2f} DN, "
            f"col_band={pt.col_sigma_norm * profile.white_level:.2f} DN"
        )

    if args.render_diagnostics:
        session = CaptureSession(args.session_dir)
        diag_dir = args.session_dir / "calibration_diagnostics"
        render_diagnostics(session, profile, diag_dir)
        print(f"  diagnostics saved  -> {diag_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
