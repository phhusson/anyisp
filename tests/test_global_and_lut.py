"""Unit tests for Stage 1 GlobalContextNet, Stage 4 Adaptive3DLUT, and global input extraction."""

from __future__ import annotations

import numpy as np
import pytest


def test_extract_global_and_noise_inputs_preserves_native_noise() -> None:
    pytest.importorskip("torch")
    from anyisp.pipeline.full_isp import extract_global_and_noise_inputs

    rng = np.random.default_rng(0)
    rggb = rng.normal(0.2, 0.03, size=(600, 800, 4)).astype(np.float32)
    sat = np.zeros_like(rggb)

    img_g, noise_c = extract_global_and_noise_inputs(rggb, sat)
    assert img_g.shape == (8, 256, 256)
    assert noise_c.shape == (4, 128, 128)
    # Downsampling reduces variance on img_g, while native noise_crop preserves full pixel std (~0.03)!
    assert float(noise_c.std()) > 0.025
    assert float(img_g[:4].std()) < float(noise_c.std()) * 0.9


def test_global_net_and_3d_lut_forward_shapes() -> None:
    torch = pytest.importorskip("torch")
    from anyisp.losses import GlobalAndRenderLoss, awb_angular_error_deg
    from anyisp.models import Adaptive3DLUT, GlobalContextNet, estimate_cct_from_wb

    cct_warm, _ = estimate_cct_from_wb(1.25, 3.2)
    cct_cool, _ = estimate_cct_from_wb(2.3, 1.3)
    assert cct_warm < 4000.0
    assert cct_cool > 5500.0

    gnet = GlobalContextNet(num_lut_bases=5, width=32)
    lut = Adaptive3DLUT(num_bases=5, lut_dim=17)

    img_g = torch.rand(2, 8, 256, 256)
    noise_c = torch.rand(2, 4, 128, 128)
    hint = torch.zeros(2, 2)
    awb, noise, exp_ev, weights = gnet(img_g, noise_c, hint)

    assert awb.shape == (2, 2)
    assert noise.shape == (2, 2)
    assert exp_ev.shape == (2, 1)
    assert weights.shape == (2, 5)

    lin_srgb = torch.rand(2, 3, 64, 64)
    out = lut(lin_srgb, exp_ev, weights)
    assert out.shape == (2, 3, 64, 64)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    # Zero angular error when prediction == GT
    assert float(awb_angular_error_deg(awb, awb).max()) < 0.05

    crit = GlobalAndRenderLoss()
    loss, parts = crit(awb, awb.detach(), noise, noise.detach(), out, out.detach(), lut.regularization_loss())
    assert torch.isfinite(loss)
    assert parts["awb_deg"] < 0.05
