#!/usr/bin/env python3
"""Run trained AnyISP Stage 3 model on a captured Android session (full-res tiled inference).

Example:
    uv run --python 3.12 --with torch --with numpy --with scipy --with pillow \\
        python scripts/infer_stage3.py \\
        --checkpoint runs/stage3_base/best.pt \\
        --session sessions/sessions/motorola_motorola_razr_olson_cam0_20240322_230549 \\
        --denoise-strength 1.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.io import CaptureSession, normalize_raw
from anyisp.models import build_local_core
from anyisp.pipeline import build_stage3_input, run_tiled_local_core


def linear_srgb_to_u8(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full-res tiled AnyISP Stage 3 inference on a phone session.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--denoise-strength", type=float, default=1.0)
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_local_core(ckpt.get("preset", "base")).to(device)
    model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
    model.eval()

    session = CaptureSession(args.session)
    prof_path = args.session / "device_profile.json"
    profile = DeviceProfile.load(prof_path) if prof_path.is_file() else calibrate_from_session(args.session)
    lsc = profile.lsc_array()
    ccm = profile.interpolate_ccm(cct_k=5000.0)

    out_dir = args.out_dir or (args.session / "anyisp_stage3_renders")
    out_dir.mkdir(parents=True, exist_ok=True)

    for shot in session.scene_shots():
        norm = normalize_raw(
            shot.load_raw16(),
            cfa=profile.cfa_pattern,
            white_level=profile.white_level,
            black_level_rggb=profile.black_level_rggb,
            lsc_grid=lsc,
            hot_pixels=profile.hot_pixels_rggb,
        )
        wb = shot.oem_wb_gains or profile.neutral_wb_ref or (1.5, 1.0, 1.5)
        sigma_r = profile.predict_read_noise(shot.sensitivity)
        np_prof = shot.capture_result_parsed.get("noise_profile")
        if isinstance(np_prof, list) and len(np_prof) > 0 and isinstance(np_prof[0], list):
            sigma_s = max(float(np_prof[0][0]), 1e-5)
        else:
            sigma_s = max(1e-5 * (float(shot.sensitivity or 200.0) / 100.0), 1e-5)

        inp = build_stage3_input(
            norm.rggb,
            norm.sat_mask,
            wb_gains=wb,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            denoise_strength=args.denoise_strength,
        )
        pred_cam = run_tiled_local_core(model, inp, tile_size=args.tile_size, overlap=args.overlap, device=device)

        lum = 0.2126 * pred_cam[..., 0] + 0.7152 * pred_cam[..., 1] + 0.0722 * pred_cam[..., 2]
        p98 = float(np.percentile(np.maximum(lum, 0.0), 98.0))
        exp_scale = float(np.clip(0.85 / max(p98, 1e-4), 0.5, 16.0))
        lin_srgb = np.einsum("ij,...j->...i", ccm, np.maximum(pred_cam, 0.0) * exp_scale)
        lin_srgb = np.maximum(lin_srgb, 0.0)
        lin_srgb = lin_srgb / (1.0 + 0.25 * lin_srgb) * 1.25

        out_path = out_dir / f"{shot.basename}_anyisp.png"
        Image.fromarray(linear_srgb_to_u8(lin_srgb)).save(out_path)
        print(f"Saved {out_path} ({pred_cam.shape[1]}x{pred_cam.shape[0]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
