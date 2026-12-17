"""Unit tests for the randomized CMOS sensor physics forward simulator."""

from __future__ import annotations

import numpy as np

from anyisp.simulator import SensorPhysicsSimulator, SimulatorConfig, sample_random_ccm, sample_random_illuminant_wb


def test_camera_bank_sampling_is_well_conditioned() -> None:
    rng = np.random.default_rng(42)
    for _ in range(50):
        ccm = sample_random_ccm(rng)
        assert ccm.shape == (3, 3)
        assert np.allclose(ccm.sum(axis=1), 1.0, atol=1e-5)
        assert np.linalg.cond(ccm.astype(np.float64)) < 10.0

        wb, cct, duv = sample_random_illuminant_wb(rng)
        assert 1.0 < wb[0] < 3.6
        assert wb[1] == 1.0
        assert 1.0 < wb[2] < 4.5
        assert 2200.0 <= cct <= 9600.0
        assert -0.02 <= duv <= 0.025


def test_simulator_pedestal_and_zero_clamped_modes() -> None:
    h, w = 64, 64
    clean = np.full((h, w, 3), 0.25, dtype=np.float32)
    clean[:16, :16, :] = 1.8  # Deliberate HDR highlight patch -> should trigger saturation mask
    clean[48:, 48:, :] = 0.0  # Pure black patch -> tests pedestal vs zero-clamping

    # 1. Zero-clamped mode (Samsung Exynos style)
    sim_zero = SensorPhysicsSimulator(SimulatorConfig(zero_pedestal_prob=1.0, exposure_log2_range=(0.0, 0.0)))
    s_zero = sim_zero.simulate(clean, rng=np.random.default_rng(7))
    assert s_zero.noisy_rggb.shape == (h // 2, w // 2, 4)
    assert s_zero.clean_cam_rgb_wb.shape == (h, w, 3)
    assert s_zero.zero_pedestal_clamped is True
    assert float(s_zero.noisy_rggb.min()) >= 0.0
    assert float(s_zero.sat_mask[:8, :8, :].mean()) > 0.25  # Highlight region flagged saturated

    # 2. Pedestal mode (Moto/Qualcomm style: preserves negative read-noise swings around BL)
    sim_ped = SensorPhysicsSimulator(
        SimulatorConfig(
            zero_pedestal_prob=0.0,
            exposure_log2_range=(0.0, 0.0),
            log_sigma_r_range=(np.log(0.01), np.log(0.02)),
        )
    )
    s_ped = sim_ped.simulate(clean, rng=np.random.default_rng(11))
    assert s_ped.zero_pedestal_clamped is False
    assert float(s_ped.noisy_rggb[24:, 24:, :].min()) < 0.0  # Negative zero-mean noise preserved!
