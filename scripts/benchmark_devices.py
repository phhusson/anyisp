#!/usr/bin/env python3
"""Benchmark AnyISP across all captured Android devices (Tier 0 vs Calibrated, AWB error, LSC, ONNX speed).

Example:
    uv run --python 3.12 --with torch --with onnxruntime --with numpy --with scipy --with pillow \\
        python scripts/benchmark_devices.py \\
        --stage1-ckpt runs/hq_8h/stage1_global_hq/best.pt \\
        --stage3-ckpt runs/hq_8h/stage3_large_512_polish/best.pt \\
        --sessions sessions/ \\
        --onnx-hq exports/onnx_hq \\
        --onnx-mobile exports/onnx_mobile
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.io import CaptureSession, normalize_raw
from anyisp.pipeline import AnyISPPipeline


def wb_angular_error_deg(wb_a: tuple[float, float, float], wb_b: tuple[float, float, float]) -> float:
    va = np.array([1.0 / wb_a[0], 1.0 / wb_a[1], 1.0 / wb_a[2]], dtype=np.float64)
    vb = np.array([1.0 / wb_b[0], 1.0 / wb_b[1], 1.0 / wb_b[2]], dtype=np.float64)
    va /= np.linalg.norm(va) + 1e-12
    vb /= np.linalg.norm(vb) + 1e-12
    return float(math.degrees(math.acos(float(np.clip(np.dot(va, vb), -1.0, 1.0)))))


def measure_lsc_uniformity(session: CaptureSession, profile: DeviceProfile) -> tuple[float | None, float | None]:
    ff = session.flatfield_shot()
    lsc = profile.lsc_array()
    if ff is None or lsc is None:
        return None, None
    raw = ff.load_raw16()
    before = normalize_raw(
        raw, profile.cfa_pattern, profile.white_level, black_level_rggb=profile.black_level_rggb, clip_negative=True
    )
    after = normalize_raw(
        raw,
        profile.cfa_pattern,
        profile.white_level,
        black_level_rggb=profile.black_level_rggb,
        lsc_grid=lsc,
        clip_negative=True,
    )

    def _u(arr: np.ndarray) -> float:
        g = 0.5 * (arr[..., 1] + arr[..., 2])
        p05, p95 = np.percentile(g, [5, 95])
        return float(p05 / max(p95, 1e-6))

    return _u(before.rggb), _u(after.rggb)


def benchmark_onnx_dir(onnx_dir: Path, iters: int = 5) -> dict[str, Any]:
    import onnxruntime as ort

    res: dict[str, Any] = {}
    g_path = onnx_dir / "global_isp.onnx"
    l_path = onnx_dir / "local_isp.onnx"

    if g_path.is_file():
        sess = ort.InferenceSession(str(g_path), providers=["CPUExecutionProvider"])
        feed = {
            "img_global": np.random.rand(1, 8, 256, 256).astype(np.float32),
            "noise_crop": np.random.rand(1, 4, 128, 128).astype(np.float32),
            "gain_hint": np.zeros((1, 2), dtype=np.float32),
        }
        sess.run(None, feed)  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, feed)
        res["global_cpu_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 1)
        res["global_mb"] = round(g_path.stat().st_size / (1024 * 1024), 2)

    if l_path.is_file():
        sess = ort.InferenceSession(str(l_path), providers=["CPUExecutionProvider"])
        feed = {"rggb_noise_sat": np.random.rand(1, 9, 256, 256).astype(np.float32)}
        sess.run(None, feed)  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            sess.run(None, feed)
        res["local_tile_256_cpu_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 1)
        res["local_mb"] = round(l_path.stat().st_size / (1024 * 1024), 2)

    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark AnyISP across all real captured Android devices.")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--stage3-ckpt", type=Path, required=True)
    ap.add_argument("--sessions", type=Path, default=Path("sessions"))
    ap.add_argument("--onnx-hq", type=Path, default=Path("exports/onnx_hq"))
    ap.add_argument("--onnx-mobile", type=Path, default=Path("exports/onnx_mobile"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/hq_8h/benchmark"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = AnyISPPipeline.from_checkpoints(args.stage1_ckpt, args.stage3_ckpt, device=device)

    session_dirs = sorted(p.parent for p in args.sessions.rglob("session_info.json"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    all_awb_t0: list[float] = []
    all_awb_cal: list[float] = []

    for sdir in session_dirs:
        sess = CaptureSession(sdir)
        prof_path = sdir / "device_profile.json"
        profile = DeviceProfile.load(prof_path) if prof_path.is_file() else calibrate_from_session(sdir)

        lsc_before, lsc_after = measure_lsc_uniformity(sess, profile)
        awb_t0_errs: list[float] = []
        awb_cal_errs: list[float] = []
        gpu_times_ms: list[float] = []

        for shot in sess.scene_shots():
            raw = shot.load_raw16()
            # Tier 0 (driver metadata only: BL + CFA + white_level; no LSC, no dark sweep, canonical CCM)
            res_t0 = pipe.process_raw(
                raw,
                cfa=sess.cfa_pattern,
                white_level=sess.white_level,
                black_level_native=sess.static_black_level_native,
                profile=None,
                gain_hint=None,
            )
            # Calibrated Tier 1/2 (BL, hot pixels, LSC, optional valid CCM; STILL 100% blind AWB & noise!)
            t0 = time.perf_counter()
            res_cal = pipe.process_raw(
                raw,
                cfa=profile.cfa_pattern,
                white_level=profile.white_level,
                profile=profile,
                gain_hint=None,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            gpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

            if shot.oem_wb_gains is not None:
                e0 = wb_angular_error_deg(res_t0.telemetry["predicted_wb_gains"], shot.oem_wb_gains)
                e1 = wb_angular_error_deg(res_cal.telemetry["predicted_wb_gains"], shot.oem_wb_gains)
                awb_t0_errs.append(e0)
                awb_cal_errs.append(e1)
                all_awb_t0.append(e0)
                all_awb_cal.append(e1)

            # Save a 3-way (OEM | Tier 0 | Calibrated) comparison on indoor_led
            if shot.category_id == "scene_indoor_led" and shot.oem_jpeg_path and shot.oem_jpeg_path.is_file():
                w_vis = 640
                im_t0 = Image.fromarray(res_t0.srgb_u8)
                h_vis = max(1, int(im_t0.height * (w_vis / im_t0.width)))
                im_t0 = im_t0.resize((w_vis, h_vis), Image.Resampling.BILINEAR)
                im_cal = Image.fromarray(res_cal.srgb_u8).resize((w_vis, h_vis), Image.Resampling.BILINEAR)
                im_oem = Image.open(shot.oem_jpeg_path).convert("RGB").resize((w_vis, h_vis), Image.Resampling.BILINEAR)
                strip = Image.new("RGB", (w_vis * 3, h_vis))
                strip.paste(im_oem, (0, 0))
                strip.paste(im_t0, (w_vis, 0))
                strip.paste(im_cal, (w_vis * 2, 0))
                strip.save(args.out_dir / f"3way_{profile.device_id}_indoor_led.png")

        row = {
            "device_id": profile.device_id,
            "resolution": f"{sess.scene_shots()[0].width}x{sess.scene_shots()[0].height}" if sess.scene_shots() else "?",
            "cfa": profile.cfa_pattern,
            "bl_mode": "BL=0 (clamped)" if profile.zero_pedestal_clamped else f"BL={int(profile.black_level_rggb[0])}",
            "tier": profile.calibration_tier,
            "hot_pixels": len(profile.hot_pixels_rggb),
            "lsc_before": round(lsc_before, 3) if lsc_before is not None else None,
            "lsc_after": round(lsc_after, 3) if lsc_after is not None else None,
            "awb_vs_oem_t0_deg": round(float(np.mean(awb_t0_errs)), 2) if awb_t0_errs else None,
            "awb_vs_oem_cal_deg": round(float(np.mean(awb_cal_errs)), 2) if awb_cal_errs else None,
            "gpu_full_res_ms": round(float(np.mean(gpu_times_ms)), 0) if gpu_times_ms else None,
        }
        rows.append(row)
        print(
            f"{row['device_id']:<42} {row['resolution']:<10} {row['cfa']:<4} {row['bl_mode']:<14} "
            f"Tier {row['tier']} LSC:{row['lsc_before']}->{row['lsc_after']} "
            f"AWB_vs_OEM(T0/Cal): {row['awb_vs_oem_t0_deg']}°/{row['awb_vs_oem_cal_deg']}° "
            f"GPU:{row['gpu_full_res_ms']:.0f}ms"
        )

    onnx_bench = {}
    if args.onnx_hq.is_dir():
        onnx_bench["hq"] = benchmark_onnx_dir(args.onnx_hq)
    if args.onnx_mobile.is_dir():
        onnx_bench["mobile"] = benchmark_onnx_dir(args.onnx_mobile)

    summary = {
        "devices_count": len(rows),
        "overall_awb_vs_oem_t0_deg": round(float(np.mean(all_awb_t0)), 2) if all_awb_t0 else None,
        "overall_awb_vs_oem_cal_deg": round(float(np.mean(all_awb_cal)), 2) if all_awb_cal else None,
        "onnx_cpu_benchmarks": onnx_bench,
        "devices": rows,
    }
    out_json = args.out_dir / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 80)
    print(f"Overall Blind AWB vs OEM across {len(all_awb_cal)} real shots: Tier0={summary['overall_awb_vs_oem_t0_deg']} deg, Calibrated={summary['overall_awb_vs_oem_cal_deg']} deg")
    print("ONNX CPU benchmarks:", json.dumps(onnx_bench))
    print(f"Saved summary -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
