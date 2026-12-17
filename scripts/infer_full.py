#!/usr/bin/env python3
"""Run the COMPLETE modular AnyISP pipeline (Stage 0 -> Stage 1 -> Stage 3 -> Stage 4) on captured phones.

Zero OEM AWB / noise metadata required! Optionally renders side-by-side against each phone's stock OEM JPEG.

Example:
    uv run --python 3.12 --with torch --with numpy --with scipy --with pillow \\
        python scripts/infer_full.py \\
        --stage1-ckpt runs/stage1_global/best.pt \\
        --stage3-ckpt runs/stage3_base/best.pt \\
        --sessions sessions/ \\
        --out-dir runs/full_isp_renders
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.io import CaptureSession
from anyisp.pipeline import AnyISPPipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full end-to-end AnyISP inference on captured sessions.")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--stage3-ckpt", type=Path, required=True)
    ap.add_argument("--sessions", type=Path, required=True, help="Single session dir or parent folder of sessions")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/full_isp_renders"))
    ap.add_argument("--denoise-strength", type=float, default=1.0)
    ap.add_argument("--exposure-bias", type=float, default=0.0)
    ap.add_argument("--lut-strength", type=float, default=1.0)
    ap.add_argument("--contrast", type=float, default=1.0, help="DSLR S-curve contrast/black-toe strength (0..1.5)")
    ap.add_argument("--tier0", action="store_true", help="Ignore device calibration profile (pure zero-cal Tier 0)")
    ap.add_argument("--compare-oem", action="store_true", help="Also write side-by-side OEM JPEG vs AnyISP PNG")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = AnyISPPipeline.from_checkpoints(args.stage1_ckpt, args.stage3_ckpt, device=device)

    if (args.sessions / "session_info.json").is_file():
        session_dirs = [args.sessions]
    else:
        session_dirs = sorted(p.parent for p in args.sessions.rglob("session_info.json"))

    if not session_dirs:
        print(f"No sessions found under {args.sessions}", file=sys.stderr)
        return 1

    for sdir in session_dirs:
        session = CaptureSession(sdir)
        if args.tier0:
            profile = None
            dev_tag = f"{session.device_slug}_tier0"
        else:
            prof_path = sdir / "device_profile.json"
            profile = DeviceProfile.load(prof_path) if prof_path.is_file() else calibrate_from_session(sdir)
            dev_tag = profile.device_id

        dev_out = args.out_dir / dev_tag
        dev_out.mkdir(parents=True, exist_ok=True)
        print(f"=== Rendering {dev_tag} ({len(session.scene_shots())} scenes) ===")

        for shot in session.scene_shots():
            res = pipe.process_raw(
                shot.load_raw16(),
                cfa=session.cfa_pattern,
                white_level=session.white_level,
                black_level_native=session.static_black_level_native,
                profile=profile,
                gain_hint=None if args.tier0 else shot.sensitivity,
                denoise_strength=args.denoise_strength,
                exposure_bias_ev=args.exposure_bias,
                lut_strength=args.lut_strength,
                contrast=args.contrast,
                tile_size=args.tile_size,
                overlap=args.overlap,
            )
            im = Image.fromarray(res.srgb_u8)
            out_png = dev_out / f"{shot.basename}_anyisp.png"
            im.save(out_png)
            (dev_out / f"{shot.basename}_telemetry.json").write_text(
                json.dumps(res.telemetry, indent=2), encoding="utf-8"
            )

            wb = res.telemetry["predicted_wb_gains"]
            print(
                f"  {shot.basename:<24} AWB=({wb[0]:.2f},1.0,{wb[2]:.2f}) CCT={res.telemetry['estimated_cct_k']:.0f}K "
                f"blind_sigma=({res.telemetry['blind_sigma_s']:.5f}, {res.telemetry['blind_sigma_r']:.4f}) "
                f"EV={res.telemetry['exposure_log2']:+.2f}"
            )

            if args.compare_oem and shot.oem_jpeg_path and shot.oem_jpeg_path.is_file():
                with Image.open(shot.oem_jpeg_path) as oem_raw:
                    oem = oem_raw.convert("RGB")
                vis_w = min(1280, im.width)
                vis_h = max(1, int(im.height * (vis_w / im.width)))
                im_r = im.resize((vis_w, vis_h), Image.Resampling.BILINEAR)
                oem_r = oem.resize((vis_w, vis_h), Image.Resampling.BILINEAR)
                side = Image.new("RGB", (vis_w * 2, vis_h))
                side.paste(oem_r, (0, 0))
                side.paste(im_r, (vis_w, 0))
                side.save(dev_out / f"{shot.basename}_oem_vs_anyisp.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
