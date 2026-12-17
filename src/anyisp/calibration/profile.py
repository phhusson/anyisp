"""Device calibration profile schema (Tier 0 / Tier 1 / Tier 2) and CCM/noise interpolation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Average mobile CMOS Camera-RGB (white-balanced) -> Linear sRGB fallback matrix (Tier 0/1)
CANONICAL_MOBILE_CCM = np.array(
    [
        [1.62, -0.52, -0.10],
        [-0.22, 1.44, -0.22],
        [0.04, -0.42, 1.38],
    ],
    dtype=np.float32,
)


@dataclass
class CcmAnchor:
    """Illuminant-anchored 3x3 Camera-RGB (white-balanced) -> Linear sRGB matrix."""

    cct_k: float
    duv: float
    matrix_cam_to_srgb: list[list[float]]
    source: str = "calibrated"


@dataclass
class NoisePoint:
    """Measured read noise and banding at one driver sensitivity/gain setting."""

    sensitivity: float
    sigma_r_norm: float  # pixel read noise std in normalized [0, 1] RAW units
    row_sigma_norm: float  # horizontal row-banding std in normalized [0, 1] units
    col_sigma_norm: float  # vertical column-banding std in normalized [0, 1] units


@dataclass
class DeviceProfile:
    """Per-device sensor physics calibration profile (device_profile.json)."""

    device_id: str
    camera_id: str
    cfa_pattern: str
    white_level: float
    black_level_rggb: tuple[float, float, float, float]
    zero_pedestal_clamped: bool = False
    hot_pixels_rggb: list[tuple[int, int, int]] = field(default_factory=list)
    lsc_grid_rggb: list[list[list[float]]] | None = None  # [4, rows, cols]
    neutral_wb_ref: tuple[float, float, float] | None = None  # (g_R, 1.0, g_B)
    noise_points: list[NoisePoint] = field(default_factory=list)
    ccms: list[CcmAnchor] = field(default_factory=list)
    calibration_tier: int = 1
    schema_version: int = 1
    notes: dict[str, Any] = field(default_factory=dict)

    def lsc_array(self) -> np.ndarray | None:
        if self.lsc_grid_rggb is None:
            return None
        return np.asarray(self.lsc_grid_rggb, dtype=np.float32)

    def interpolate_ccm(self, cct_k: float = 5500.0, duv: float = 0.0) -> np.ndarray:
        """Return a white-point-preserving 3x3 Camera-RGB -> Linear sRGB matrix for (cct_k, duv)."""
        if not self.ccms:
            return CANONICAL_MOBILE_CCM.copy()
        if len(self.ccms) == 1:
            return _normalize_ccm_rows(np.asarray(self.ccms[0].matrix_cam_to_srgb, dtype=np.float32))

        target_mired = 1e6 / max(float(cct_k), 1000.0)

        # Standard 2-anchor DNG interpolation in inverse temperature (mireds)
        if len(self.ccms) == 2:
            a, b = sorted(self.ccms, key=lambda c: 1e6 / max(c.cct_k, 1000.0))
            ma = 1e6 / max(a.cct_k, 1000.0)
            mb = 1e6 / max(b.cct_k, 1000.0)
            if abs(mb - ma) < 1e-3:
                t = 0.5
            else:
                t = float(np.clip((target_mired - ma) / (mb - ma), 0.0, 1.0))
            mat_a = np.asarray(a.matrix_cam_to_srgb, dtype=np.float32)
            mat_b = np.asarray(b.matrix_cam_to_srgb, dtype=np.float32)
            return _normalize_ccm_rows((1.0 - t) * mat_a + t * mat_b)

        # General N-anchor inverse-distance weighting in normalized (mired, duv) chromaticity space
        weights = []
        mats = []
        for anchor in self.ccms:
            m = 1e6 / max(anchor.cct_k, 1000.0)
            dm = (target_mired - m) / 100.0  # 100 mireds ~ 1 unit
            dd = (float(duv) - float(anchor.duv)) / 0.01  # 0.01 Duv ~ 1 unit
            dist2 = dm * dm + dd * dd
            if dist2 < 1e-8:
                return _normalize_ccm_rows(np.asarray(anchor.matrix_cam_to_srgb, dtype=np.float32))
            weights.append(1.0 / dist2)
            mats.append(np.asarray(anchor.matrix_cam_to_srgb, dtype=np.float32))
        w = np.asarray(weights, dtype=np.float32)
        w /= w.sum()
        blended = sum(wi * mi for wi, mi in zip(w, mats))
        return _normalize_ccm_rows(blended)

    def predict_read_noise(self, sensitivity: float | None) -> float:
        """Estimate normalized pixel read-noise std for a given driver sensitivity."""
        if not self.noise_points:
            return 0.002
        pts = sorted(self.noise_points, key=lambda p: p.sensitivity)
        if sensitivity is None or len(pts) == 1:
            return float(pts[0].sigma_r_norm)
        xs = np.array([p.sensitivity for p in pts], dtype=np.float64)
        ys = np.array([p.sigma_r_norm for p in pts], dtype=np.float64)
        if sensitivity <= xs[0]:
            return float(ys[0])
        if sensitivity <= xs[-1]:
            return float(np.interp(sensitivity, xs, ys))
        # Mild linear extrapolation above max measured sensitivity
        slope = (ys[-1] - ys[0]) / max(xs[-1] - xs[0], 1e-6)
        return float(max(ys[-1] + slope * (sensitivity - xs[-1]), ys[-1]))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DeviceProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["black_level_rggb"] = tuple(float(x) for x in data["black_level_rggb"])
        data["hot_pixels_rggb"] = [tuple(int(v) for v in hp) for hp in data.get("hot_pixels_rggb", [])]
        if data.get("neutral_wb_ref") is not None:
            data["neutral_wb_ref"] = tuple(float(x) for x in data["neutral_wb_ref"])
        data["noise_points"] = [NoisePoint(**np_item) for np_item in data.get("noise_points", [])]
        data["ccms"] = [CcmAnchor(**c) for c in data.get("ccms", [])]
        return cls(**data)


def _normalize_ccm_rows(mat: np.ndarray) -> np.ndarray:
    sums = mat.sum(axis=1, keepdims=True)
    sums = np.where(np.abs(sums) < 1e-6, 1.0, sums)
    return (mat / sums).astype(np.float32)
