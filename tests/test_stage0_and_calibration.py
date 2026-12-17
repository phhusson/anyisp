"""Unit tests for Stage 0 Bayer normalization and Tier 1/2 calibration."""

from __future__ import annotations

import numpy as np
import pytest

from anyisp.calibration import (
    CcmAnchor,
    DeviceProfile,
    NoisePoint,
    dng_color_matrix_to_cam_to_srgb,
    fit_lsc_from_flatfield,
)
from anyisp.io import (
    apply_lsc_grid,
    canonicalize_to_rggb,
    normalize_raw,
    pack_rggb,
    reorder_4ch_to_rggb,
    unpack_rggb,
)


@pytest.mark.parametrize("cfa", ["RGGB", "GRBG", "GBRG", "BGGR"])
def test_cfa_canonicalization_maps_channels_correctly(cfa: str) -> None:
    """Create a synthetic Bayer image where R=100, Gr=200, Gb=300, B=400 in native CFA order."""
    h, w = 16, 20
    # Native 2x2 channel labels
    labels = {
        "RGGB": (100, 200, 300, 400),
        "GRBG": (200, 100, 400, 300),
        "GBRG": (300, 400, 100, 200),
        "BGGR": (400, 300, 200, 100),
    }[cfa]

    raw = np.zeros((h, w), dtype=np.uint16)
    raw[0::2, 0::2] = labels[0]
    raw[0::2, 1::2] = labels[1]
    raw[1::2, 0::2] = labels[2]
    raw[1::2, 1::2] = labels[3]

    rggb_2d, offset_yx = canonicalize_to_rggb(raw, cfa)
    packed = pack_rggb(rggb_2d)

    assert np.all(packed[..., 0] == 100), f"{cfa}: R channel mismatch"
    assert np.all(packed[..., 1] == 200), f"{cfa}: Gr channel mismatch"
    assert np.all(packed[..., 2] == 300), f"{cfa}: Gb channel mismatch"
    assert np.all(packed[..., 3] == 400), f"{cfa}: B channel mismatch"

    # Also verify 4-channel vector reordering matches
    reordered = reorder_4ch_to_rggb(labels, cfa)
    assert reordered == (100.0, 200.0, 300.0, 400.0)

    # Roundtrip pack/unpack
    assert np.array_equal(unpack_rggb(packed), rggb_2d)


def test_normalize_raw_saturation_mask_and_hot_pixel() -> None:
    raw = np.full((16, 16), 544, dtype=np.uint16)  # (544 - 64) / (1023 - 64) = 0.5005
    raw[4, 4] = 1023  # Saturated R pixel
    raw[6, 6] = 980  # Hot R pixel

    norm = normalize_raw(
        raw,
        cfa="RGGB",
        white_level=1023.0,
        black_level_native=[64, 64, 64, 64],
        hot_pixels=[(0, 3, 3)],  # packed coord (6/2, 6/2) = (3, 3), ch=0 (R)
    )
    assert norm.sat_mask[2, 2, 0] == 1.0
    assert norm.sat_mask[0, 0, 0] == 0.0
    # Hot pixel at (3, 3) should be replaced cleanly by neighbor median (~0.5)
    assert abs(float(norm.rggb[3, 3, 0]) - 0.5005) < 0.01


def test_lsc_fit_flattens_vignetting_and_chroma_shading() -> None:
    hh, hw = 128, 160
    yy = np.linspace(-1.0, 1.0, hh, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, hw, dtype=np.float32)[None, :]
    r2 = (xx * xx + yy * yy) * 0.5

    # Synthetic white flat-field with strong luminance + chroma vignetting + Gr/Gb imbalance
    flat = np.empty((hh, hw, 4), dtype=np.float32)
    flat[..., 0] = 0.45 * (1.0 - 0.55 * r2)  # R falls off 55%
    flat[..., 1] = 0.70 * (1.0 - 0.45 * r2)  # Gr falls off 45%
    flat[..., 2] = 0.67 * (1.0 - 0.45 * r2)  # Gb slightly imbalanced
    flat[..., 3] = 0.55 * (1.0 - 0.35 * r2)  # B falls off 35% -> cool corners

    grid = fit_lsc_from_flatfield(flat, grid_rows=13, grid_cols=17)
    corrected = apply_lsc_grid(flat, grid)

    # Uniformity (p05 / p95) should jump from ~0.55 to >0.95
    for ch in range(4):
        p05, p95 = np.percentile(corrected[..., ch], [5, 95])
        assert p05 / p95 > 0.94

    # Gr and Gb means should now match closely
    assert abs(float(corrected[..., 1].mean()) - float(corrected[..., 2].mean())) < 0.01


def test_dng_color_matrix_and_profile_roundtrip(tmp_path) -> None:
    # Real S24 Exynos ColorTransform1 (D65) & ColorTransform2 (StdA)
    cm_d65 = np.array([[0.8574, -0.2539, -0.0986], [-0.4512, 1.3154, 0.1045], [-0.1143, 0.2949, 0.4268]])
    cm_a = np.array([[1.6748, -0.9033, -0.1982], [-0.4287, 1.5146, -0.1230], [-0.0312, 0.2236, 0.4756]])

    ccm_d65 = dng_color_matrix_to_cam_to_srgb(cm_d65)
    ccm_a = dng_color_matrix_to_cam_to_srgb(cm_a)
    assert np.allclose(ccm_d65.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(ccm_a.sum(axis=1), 1.0, atol=1e-5)

    profile = DeviceProfile(
        device_id="test_dev",
        camera_id="0",
        cfa_pattern="GBRG",
        white_level=1023.0,
        black_level_rggb=(0.0, 0.0, 0.0, 0.0),
        zero_pedestal_clamped=True,
        noise_points=[
            NoisePoint(100.0, 0.001, 0.0001, 0.0),
            NoisePoint(1600.0, 0.004, 0.0002, 0.0),
        ],
        ccms=[
            CcmAnchor(6504.0, 0.0, ccm_d65.tolist(), "d65"),
            CcmAnchor(2856.0, 0.0, ccm_a.tolist(), "stda"),
        ],
    )

    p = tmp_path / "device_profile.json"
    profile.save(p)
    loaded = DeviceProfile.load(p)
    assert loaded.device_id == "test_dev"
    assert loaded.zero_pedestal_clamped is True
    assert abs(loaded.predict_read_noise(850.0) - 0.0025) < 1e-5

    ccm_mid = loaded.interpolate_ccm(cct_k=4200.0)
    assert ccm_mid.shape == (3, 3)
    assert np.allclose(ccm_mid.sum(axis=1), 1.0, atol=1e-5)
