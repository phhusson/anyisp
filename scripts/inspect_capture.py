#!/usr/bin/env python3
"""Inspect, validate, and optionally preview AnyISP Android capture sessions.

Usage:
    python3 scripts/inspect_capture.py ./captures/<session_dir>
    python3 scripts/inspect_capture.py ./captures/ --previews
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def find_sessions(target: Path) -> list[Path]:
    if (target / "session_info.json").is_file():
        return [target]
    return sorted(p.parent for p in target.rglob("session_info.json"))


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_matrix(ccm: Any) -> str:
    if isinstance(ccm, dict) and "matrix" in ccm:
        rows = ccm["matrix"]
        return " | ".join("[" + ", ".join(f"{v:+.3f}" for v in row) + "]" for row in rows)
    return "None"


def render_quick_preview(
    raw_path: Path,
    meta: dict[str, Any],
    chars_parsed: dict[str, Any],
    out_png: Path,
) -> bool:
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    stats = meta["raw_stats"]
    w, h = int(stats["width"]), int(stats["height"])
    white = float(stats.get("white_level_used") or chars_parsed.get("white_level") or 1023)
    bl = chars_parsed.get("black_level_pattern")
    if isinstance(bl, list) and len(bl) == 4:
        bl_arr = np.array(bl, dtype=np.float32)
    else:
        bl_arr = np.zeros(4, dtype=np.float32)

    raw = np.fromfile(raw_path, dtype="<u2")
    if raw.size != w * h:
        return False
    raw = raw.reshape(h, w).astype(np.float32)

    # Half-res 2x2 Bayer unpack according to CFA pattern
    c00 = np.clip((raw[0::2, 0::2] - bl_arr[0]) / max(white - bl_arr[0], 1.0), 0.0, 1.0)
    c01 = np.clip((raw[0::2, 1::2] - bl_arr[1]) / max(white - bl_arr[1], 1.0), 0.0, 1.0)
    c10 = np.clip((raw[1::2, 0::2] - bl_arr[2]) / max(white - bl_arr[2], 1.0), 0.0, 1.0)
    c11 = np.clip((raw[1::2, 1::2] - bl_arr[3]) / max(white - bl_arr[3], 1.0), 0.0, 1.0)

    cfa = str(meta.get("cfa_pattern") or chars_parsed.get("cfa_pattern") or "RGGB").upper()
    if cfa == "RGGB":
        r, g, b = c00, 0.5 * (c01 + c10), c11
    elif cfa == "BGGR":
        r, g, b = c11, 0.5 * (c01 + c10), c00
    elif cfa == "GRBG":
        r, g, b = c01, 0.5 * (c00 + c11), c10
    elif cfa == "GBRG":
        r, g, b = c10, 0.5 * (c00 + c11), c01
    else:
        r, g, b = c00, 0.5 * (c01 + c10), c11

    rgb = np.stack([r, g, b], axis=-1)

    # Simple grey-world preview WB + auto-stretch for dark/bright sanity checks
    if meta.get("category_id") != "dark_sweep":
        means = rgb.reshape(-1, 3).mean(axis=0) + 1e-6
        wb = means[1] / means
        rgb = rgb * wb[None, None, :]
        p99 = float(np.percentile(rgb, 99.0))
        if p99 > 1e-4:
            rgb = rgb / p99
    else:
        # Boost dark frames 20x so banding/hot pixels are visible
        rgb = rgb * 20.0

    rgb = np.clip(rgb, 0.0, 1.0) ** (1.0 / 2.2)
    img = Image.fromarray((rgb * 255.0).round().astype(np.uint8))

    # Draw Gray ROI box directly in sensor coordinates (scaled by 0.5 for half-res)
    roi = meta.get("gray_roi", {}).get("raw_sensor_px")
    if isinstance(roi, dict):
        draw = ImageDraw.Draw(img)
        box = [
            roi["left"] // 2,
            roi["top"] // 2,
            roi["right"] // 2,
            roi["bottom"] // 2,
        ]
        draw.rectangle(box, outline=(0, 229, 255), width=max(2, w // 800))

    # Downscale preview to max 1024px wide to stay lightweight
    if img.width > 1024:
        new_h = max(1, int(img.height * (1024 / img.width)))
        img = img.resize((1024, new_h), Image.Resampling.BILINEAR)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return True


def inspect_session(session_dir: Path, make_previews: bool) -> int:
    errors = 0
    info = load_json(session_dir / "session_info.json")
    dev = info.get("device", {})
    chars_path = session_dir / "device_characteristics.json"
    chars = load_json(chars_path) if chars_path.is_file() else {}
    chars_parsed = chars.get("parsed", {})

    manuf = dev.get("resolved_manufacturer") or dev.get("manufacturer")
    model = dev.get("resolved_model") or dev.get("model")
    device_codename = dev.get("resolved_device") or dev.get("device")
    soc = dev.get("soc_model") or dev.get("hardware")
    print("=" * 78)
    print(f"Session: {session_dir.name}")
    print(
        f"Device : {manuf} {model} "
        f"(device={device_codename}, soc={soc}, Android {dev.get('android_release')} / SDK {dev.get('sdk_int')})"
    )
    print(
        f"Camera : id={info.get('camera_id')} facing={chars_parsed.get('lens_facing')} "
        f"CFA={chars_parsed.get('cfa_pattern')} white={chars_parsed.get('white_level')} "
        f"BL={chars_parsed.get('black_level_pattern')} hw={chars_parsed.get('hardware_level')}"
    )
    print(f"CCM 1  : {fmt_matrix(chars_parsed.get('color_transform_1'))}")
    print(f"CCM 2  : {fmt_matrix(chars_parsed.get('color_transform_2'))}")

    meta_files = sorted(session_dir.glob("*_meta.json"))
    print(f"Shots  : {len(meta_files)} metadata files found")
    print("-" * 78)

    for mf in meta_files:
        meta = load_json(mf)
        base = meta["basename"]
        cat = meta["category_id"]
        stats = meta.get("raw_stats", {})
        w, h = int(stats.get("width", 0)), int(stats.get("height", 0))
        raw_path = session_dir / f"{base}.raw16"
        expected_bytes = w * h * 2

        status_flags = []
        if not raw_path.is_file():
            status_flags.append("MISSING_RAW16")
            errors += 1
        elif raw_path.stat().st_size != expected_bytes:
            status_flags.append(f"SIZE_MISMATCH({raw_path.stat().st_size}!={expected_bytes})")
            errors += 1

        cr = meta.get("capture_result", {}).get("parsed", {})
        iso = cr.get("sensitivity")
        exp_ns = cr.get("exposure_time_ns")
        exp_ms = f"{exp_ns / 1e6:.2f}ms" if isinstance(exp_ns, (int, float)) else "--"
        p99_pct = 100.0 * float(stats.get("p99_fraction_of_white", 0.0))
        clip_pct = 100.0 * float(stats.get("clipped_fraction", 0.0))

        files_info = meta.get("files", {})
        has_dng = "DNG" if files_info.get("dng") else "---"
        has_jpg = "JPG" if files_info.get("oem_jpeg") else "---"
        has_lsc = "LSC" if cr.get("lens_shading_map") else "---"

        roi_str = ""
        if "gray_roi" in meta:
            roi = meta["gray_roi"]["raw_sensor_px"]
            roi_str = f" ROI=[{roi['left']},{roi['top']},{roi['right']},{roi['bottom']}]"

        flag_str = " [" + ", ".join(status_flags) + "]" if status_flags else ""
        print(
            f"  {base:<28} ({cat:<17}) {w}x{h} ISO={str(iso):<5} {exp_ms:<8} "
            f"p99={p99_pct:5.1f}% clip={clip_pct:4.2f}% {has_dng}/{has_jpg}/{has_lsc}{roi_str}{flag_str}"
        )

        if make_previews and raw_path.is_file() and raw_path.stat().st_size == expected_bytes:
            out_png = session_dir / "previews" / f"{base}_preview.png"
            ok = render_quick_preview(raw_path, meta, chars_parsed, out_png)
            if not ok:
                print("    (preview skipped — install numpy + pillow to enable PNG previews)")

    checklist = info.get("checklist", {})
    missing_req = [
        k for k, v in checklist.items() if not v.get("optional") and len(v.get("shots", [])) == 0
    ]
    if missing_req:
        print(f"Missing required checklist items: {', '.join(missing_req)}")
    else:
        print("All required checklist items captured!")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect AnyISP Android capture sessions.")
    ap.add_argument("path", type=Path, help="Session folder or parent directory containing sessions")
    ap.add_argument(
        "--previews",
        action="store_true",
        help="Render quick half-res PNG previews (with gray ROI box) into <session>/previews/",
    )
    args = ap.parse_args()

    sessions = find_sessions(args.path)
    if not sessions:
        print(f"No session_info.json found under {args.path}", file=sys.stderr)
        return 1

    total_errors = 0
    for s in sessions:
        total_errors += inspect_session(s, make_previews=args.previews)

    print("=" * 78)
    print(f"Checked {len(sessions)} session(s), {total_errors} file error(s).")
    return 1 if total_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
