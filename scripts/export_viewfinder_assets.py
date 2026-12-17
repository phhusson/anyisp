#!/usr/bin/env python3
"""Export trained AnyISP 17x17x17 3D LUT assets and calibrated device profiles for the Android GLES 3.0 viewfinder.

Outputs into `android-viewfinder/app/src/main/assets/`:
  - `luts/anyisp_natural.lut17`  : 17x17x17 RGB8 binary 3D LUT (14,739 bytes, GL_TEXTURE_3D ready!)
  - `luts/anyisp_vivid.lut17`    : Slightly punchier LUT preset (from trained basis weights)
  - `luts/identity.lut17`        : Pure identity 3D LUT for A/B testing
  - `profiles/<device_id>.json`  : Compact calibrated device profiles (from `sessions/`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.models import Adaptive3DLUT


def save_lut17_rgb8(lut_cdhw: torch.Tensor, out_path: Path) -> None:
    """Save a [3, D, D, D] float LUT in [0, 1] as tightly-packed [D_B, D_G, D_R, 3] uint8 for GL_TEXTURE_3D."""
    # PyTorch Adaptive3DLUT has axes [3, D_B, D_G, D_R] -> transpose to [D_B, D_G, D_R, 3]
    arr = lut_cdhw.detach().cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 3, 0)
    u8 = (arr * 255.0).round().astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(np.ascontiguousarray(u8).tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="Export trained 3D LUTs and device profiles for Android viewfinder.")
    ap.add_argument("--stage1-ckpt", type=Path, default=Path("runs/hq_8h/stage1_global_hq/best.pt"))
    ap.add_argument("--sessions", type=Path, default=Path("sessions"))
    ap.add_argument("--assets-dir", type=Path, default=Path("android-viewfinder/app/src/main/assets"))
    args = ap.parse_args()

    luts_dir = args.assets_dir / "luts"
    profiles_dir = args.assets_dir / "profiles"
    luts_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export trained 17x17x17 3D LUTs from Stage 1 HQ checkpoint
    ck1 = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    num_bases = int(ck1.get("num_lut_bases", 7))
    lut_dim = int(ck1.get("lut_dim", 17))
    lut_mod = Adaptive3DLUT(num_bases=num_bases, lut_dim=lut_dim).eval()
    lut_mod.load_state_dict(ck1["lut_renderer"])

    # Compute mean LUT weight vector observed across real phones if telemetry exists, else uniform basis blend
    weight_samples = []
    for tf in sorted(Path("runs/hq_8h/full_isp_renders_hq").rglob("*_telemetry.json")):
        try:
            d = json.loads(tf.read_text(encoding="utf-8"))
            w = d.get("lut_weights")
            if isinstance(w, list) and len(w) == num_bases:
                weight_samples.append(w)
        except Exception:
            pass

    if weight_samples:
        mean_w = torch.tensor(np.mean(weight_samples, axis=0), dtype=torch.float32).unsqueeze(0)
        print(f"Averaged {len(weight_samples)} real-phone Stage 1 LUT weight vectors: {mean_w[0].tolist()}")
    else:
        mean_w = torch.full((1, num_bases), 1.0 / num_bases, dtype=torch.float32)

    with torch.no_grad():
        lut_id = lut_mod.combine_lut(torch.zeros_like(mean_w), lut_strength=0.0)[0]
        lut_natural = lut_mod.combine_lut(mean_w, lut_strength=1.0)[0]
        lut_vivid = lut_mod.combine_lut(mean_w, lut_strength=1.4)[0]

    save_lut17_rgb8(lut_id, luts_dir / "identity.lut17")
    save_lut17_rgb8(lut_natural, luts_dir / "anyisp_natural.lut17")
    save_lut17_rgb8(lut_vivid, luts_dir / "anyisp_vivid.lut17")
    print(f"Exported 3x {lut_dim}^3 RGB8 3D LUTs ({lut_dim**3 * 3} bytes each) -> {luts_dir}")

    # 2. Bundle calibrated device_profile.json files (compact JSON for fast mobile loading)
    count = 0
    if args.sessions.is_dir():
        for prof_path in sorted(args.sessions.rglob("device_profile.json")):
            data = json.loads(prof_path.read_text(encoding="utf-8"))
            dev_id = str(data.get("device_id", prof_path.parent.name))
            # Strip large diagnostic notes not needed on phone; keep device_info for matching
            dev_info = data.get("notes", {}).get("device_info", {})
            compact = {
                "device_id": dev_id,
                "camera_id": data.get("camera_id", "0"),
                "cfa_pattern": data.get("cfa_pattern", "RGGB"),
                "white_level": data.get("white_level", 1023.0),
                "black_level_rggb": data.get("black_level_rggb", [0.0, 0.0, 0.0, 0.0]),
                "zero_pedestal_clamped": data.get("zero_pedestal_clamped", False),
                "lsc_grid_rggb": data.get("lsc_grid_rggb"),
                "neutral_wb_ref": data.get("neutral_wb_ref"),
                "ccms": data.get("ccms", []),
                "match_keys": {
                    "resolved_manufacturer": dev_info.get("resolved_manufacturer") or dev_info.get("manufacturer"),
                    "resolved_model": dev_info.get("resolved_model") or dev_info.get("model"),
                    "resolved_device": dev_info.get("resolved_device") or dev_info.get("device"),
                    "soc_model": dev_info.get("soc_model") or dev_info.get("hardware"),
                    "board": dev_info.get("board"),
                },
            }
            out_file = profiles_dir / f"{dev_id}.json"
            out_file.write_text(json.dumps(compact, separators=(",", ":")), encoding="utf-8")
            count += 1
            print(f"  Bundled profile: {out_file.name} ({out_file.stat().st_size} bytes)")

    print(f"Done: bundled {count} calibrated device profiles -> {profiles_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
