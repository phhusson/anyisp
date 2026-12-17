"""Loader for AnyISP Android Capture Kit sessions (.raw16 + Camera2 JSON metadata)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CapturedShot:
    """One captured frame from an AnyISP Capture Kit session."""

    session_dir: Path
    basename: str
    category_id: str
    meta: dict[str, Any]

    @property
    def raw16_path(self) -> Path:
        return self.session_dir / f"{self.basename}.raw16"

    @property
    def dng_path(self) -> Path | None:
        p = self.session_dir / f"{self.basename}.dng"
        return p if p.is_file() else None

    @property
    def oem_jpeg_path(self) -> Path | None:
        p = self.session_dir / f"{self.basename}.jpg"
        return p if p.is_file() else None

    @property
    def width(self) -> int:
        return int(self.meta["raw_stats"]["width"])

    @property
    def height(self) -> int:
        return int(self.meta["raw_stats"]["height"])

    @property
    def cfa_pattern(self) -> str:
        return str(self.meta.get("cfa_pattern", "RGGB")).upper()

    @property
    def white_level(self) -> float:
        return float(self.meta["raw_stats"].get("white_level_used", 1023.0))

    @property
    def capture_result_parsed(self) -> dict[str, Any]:
        return self.meta.get("capture_result", {}).get("parsed", {})

    @property
    def sensitivity(self) -> int | None:
        v = self.capture_result_parsed.get("sensitivity")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def exposure_time_ns(self) -> int | None:
        v = self.capture_result_parsed.get("exposure_time_ns")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def dynamic_black_level(self) -> list[float] | None:
        v = self.capture_result_parsed.get("dynamic_black_level")
        if isinstance(v, list) and len(v) == 4:
            return [float(x) for x in v]
        return None

    @property
    def oem_wb_gains(self) -> tuple[float, float, float] | None:
        v = self.capture_result_parsed.get("color_correction_gains")
        if isinstance(v, list) and len(v) == 4:
            g = 0.5 * (float(v[1]) + float(v[2]))
            if g > 1e-6:
                return (float(v[0]) / g, 1.0, float(v[3]) / g)
        return None

    @property
    def oem_lsc_map(self) -> np.ndarray | None:
        m = self.capture_result_parsed.get("lens_shading_map")
        if not isinstance(m, dict):
            return None
        rows = int(m["rows"])
        cols = int(m["cols"])
        vals = np.asarray(m["values_r_ge_go_b"], dtype=np.float32)
        if vals.size != rows * cols * 4:
            return None
        # Reshape to [rows, cols, 4] then transpose to [4, rows, cols]
        return vals.reshape(rows, cols, 4).transpose(2, 0, 1)

    @property
    def gray_roi_sensor_px(self) -> tuple[int, int, int, int] | None:
        roi = self.meta.get("gray_roi", {}).get("raw_sensor_px")
        if not isinstance(roi, dict):
            return None
        return (int(roi["left"]), int(roi["top"]), int(roi["right"]), int(roi["bottom"]))

    def load_raw16(self) -> np.ndarray:
        """Load the tightly-packed little-endian uint16 Bayer image as [H, W]."""
        raw = np.fromfile(self.raw16_path, dtype="<u2")
        expected = self.width * self.height
        if raw.size != expected:
            raise ValueError(
                f"{self.raw16_path}: expected {expected} uint16 pixels ({self.width}x{self.height}), "
                f"got {raw.size}"
            )
        return raw.reshape(self.height, self.width)


class CaptureSession:
    """Self-describing Android Capture Kit session folder."""

    def __init__(self, session_dir: str | Path) -> None:
        self.session_dir = Path(session_dir)
        info_path = self.session_dir / "session_info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Not a valid AnyISP capture session: missing {info_path}")
        self.session_info: dict[str, Any] = json.loads(info_path.read_text(encoding="utf-8"))

        chars_path = self.session_dir / "device_characteristics.json"
        self.characteristics: dict[str, Any] = (
            json.loads(chars_path.read_text(encoding="utf-8")) if chars_path.is_file() else {}
        )
        self.chars_parsed: dict[str, Any] = self.characteristics.get("parsed", {})

        self.shots: list[CapturedShot] = []
        for meta_path in sorted(self.session_dir.glob("*_meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.shots.append(
                CapturedShot(
                    session_dir=self.session_dir,
                    basename=str(meta["basename"]),
                    category_id=str(meta["category_id"]),
                    meta=meta,
                )
            )

    @property
    def device_info(self) -> dict[str, Any]:
        return self.session_info.get("device", {})

    @property
    def device_slug(self) -> str:
        dev = self.device_info
        manuf = dev.get("resolved_manufacturer") or dev.get("manufacturer") or "unknown"
        model = dev.get("resolved_model") or dev.get("model") or "unknown"
        codename = dev.get("resolved_device") or dev.get("device") or dev.get("soc_model") or "unknown"
        cam = self.session_info.get("camera_id", "0")
        raw = f"{manuf}_{model}_{codename}_cam{cam}".lower()
        return "".join(c if c.isalnum() else "_" for c in raw).strip("_")

    @property
    def cfa_pattern(self) -> str:
        return str(self.chars_parsed.get("cfa_pattern", "RGGB")).upper()

    @property
    def white_level(self) -> float:
        v = self.chars_parsed.get("white_level")
        return float(v) if isinstance(v, (int, float)) else 1023.0

    @property
    def static_black_level_native(self) -> list[float]:
        bl = self.chars_parsed.get("black_level_pattern")
        if isinstance(bl, list) and len(bl) == 4:
            return [float(x) for x in bl]
        return [0.0, 0.0, 0.0, 0.0]

    def shots_by_category(self, category_id: str) -> list[CapturedShot]:
        return [s for s in self.shots if s.category_id == category_id]

    def dark_shots(self) -> list[CapturedShot]:
        return self.shots_by_category("dark_sweep")

    def flatfield_shot(self) -> CapturedShot | None:
        s = self.shots_by_category("flatfield_white")
        return s[-1] if s else None

    def gray_patch_shot(self) -> CapturedShot | None:
        s = self.shots_by_category("gray_patch")
        return s[-1] if s else None

    def scene_shots(self) -> list[CapturedShot]:
        return [s for s in self.shots if s.category_id.startswith("scene_") or s.category_id in ("color_chart", "extra")]
