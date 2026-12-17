"""On-the-fly randomized CMOS sensor physics forward simulator for device-agnostic training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from anyisp.calibration.profile import CANONICAL_MOBILE_CCM
from anyisp.io.bayer import pack_rggb

from .camera_bank import sample_random_ccm, sample_random_illuminant_wb


@dataclass
class SimulatorConfig:
    """Physical randomization ranges calibrated against real mobile CMOS sensors."""

    # Exposure scaling (values > 1.0 induce realistic clipped highlights before sensor saturation)
    exposure_log2_range: tuple[float, float] = (-1.5, 0.85)

    # Heteroscedastic shot noise variance sigma_s (Var(y) = sigma_s * y + sigma_r^2)
    log_sigma_s_range: tuple[float, float] = (np.log(1e-5), np.log(2.5e-2))

    # Pixel read noise std sigma_r in normalized [0, 1] RAW units
    # Calibrated against Moto Razr (0.0007..0.0031) & S24 Exynos (0.0006..0.0023), extended to extreme low-light
    log_sigma_r_range: tuple[float, float] = (np.log(3e-4), np.log(3.5e-2))

    # Row/column banding noise fraction relative to read noise
    row_banding_prob: float = 0.70
    row_banding_ratio_range: tuple[float, float] = (0.04, 0.45)
    col_banding_prob: float = 0.35
    col_banding_ratio_range: tuple[float, float] = (0.02, 0.20)

    # Heavy-tailed read noise mixing probability (models Tukey-Lambda / RTS CMOS tails)
    heavy_tail_prob: float = 0.35

    # Zero-pedestal clamping probability (models Samsung Exynos-style BL=0 hardware-subtracted HALs)
    zero_pedestal_prob: float = 0.30

    # Mild Gr/Gb green imbalance std
    green_imbalance_std: float = 0.012

    # Residual uncorrected vignetting (simulates Tier 0 / imperfect Tier 1 LSC)
    residual_vignette_prob: float = 0.35
    residual_vignette_strength: tuple[float, float] = (0.05, 0.35)

    # Mild optics blur + subpixel lateral chromatic aberration (applied selectively for speed)
    optics_blur_prob: float = 0.25
    lateral_ca_prob: float = 0.25

    # Occasional uncorrected hot pixels (Tier 0 robustness)
    hot_pixel_prob: float = 0.25
    hot_pixel_density: float = 1e-4

    # Bit-depth choices (10-, 12-, 14-bit)
    bit_depths: tuple[int, ...] = (10, 10, 12, 14)

    # Metadata & calibration dropout (teaches one model to work smoothly across Tier 0 / 1 / 2)
    gain_hint_drop_prob: float = 0.35
    ccm_drop_prob: float = 0.40


@dataclass
class SimulatedSample:
    """Synthetic virtual-sensor RAW observation and multi-stage ground truth."""

    noisy_rggb: np.ndarray  # float32 [H/2, W/2, 4] (pre-WB Stage-0 normalized RAW)
    sat_mask: np.ndarray  # float32 [H/2, W/2, 4] (1.0 where raw sensor clipped at 1.0)
    clean_cam_rgb_wb: np.ndarray  # float32 [H, W, 3] (ground-truth clean WB linear Camera RGB)
    clean_linear_srgb: np.ndarray  # float32 [H, W, 3] (ground-truth clean Linear sRGB)
    wb_gains: tuple[float, float, float]  # (g_R, 1.0, g_B)
    cct_k: float
    duv: float
    ccm_cam_to_srgb: np.ndarray  # float32 [3, 3] exact sensor CCM
    ccm_provided: np.ndarray  # float32 [3, 3] CCM handed to Stage 4 (exact or fallback)
    has_calibrated_ccm: bool
    sigma_s: float
    sigma_r: float
    row_sigma: float
    col_sigma: float
    gain_hint: float | None
    zero_pedestal_clamped: bool
    bit_depth: int


class SensorPhysicsSimulator:
    """Forward camera physics simulator turning clean linear sRGB/HDR images into unseen-sensor RAW."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.cfg = config or SimulatorConfig()

    def simulate(
        self,
        clean_linear_srgb: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> SimulatedSample:
        """Synthesize a noisy, quantized virtual-sensor RGGB RAW from a clean linear sRGB image [H, W, 3]."""
        if rng is None:
            rng = np.random.default_rng()
        if clean_linear_srgb.ndim != 3 or clean_linear_srgb.shape[-1] != 3:
            raise ValueError(f"Expected [H, W, 3] linear sRGB image, got {clean_linear_srgb.shape}")

        h, w, _ = clean_linear_srgb.shape
        h_even = (h // 2) * 2
        w_even = (w // 2) * 2
        img_srgb = np.maximum(clean_linear_srgb[:h_even, :w_even, :].astype(np.float32), 0.0)

        # 1. Random exposure scaling (permits HDR > 1.0 values to train highlight recovery)
        ev_shift = float(rng.uniform(*self.cfg.exposure_log2_range))
        exp_scale = float(2.0**ev_shift)
        gt_srgb = img_srgb * exp_scale

        # 2. Sample virtual sensor spectral matrix (Camera-RGB_WB -> Linear sRGB) & invert
        ccm = sample_random_ccm(rng)
        srgb_to_cam = np.linalg.inv(ccm.astype(np.float64)).astype(np.float32)
        gt_cam_wb = np.einsum("ij,...j->...i", srgb_to_cam, gt_srgb)
        gt_cam_wb = np.maximum(gt_cam_wb, 0.0)

        # 3. Optional mild optics degradation (applied to sensor observation, NOT ground truth)
        obs_cam_wb = gt_cam_wb
        if rng.random() < self.cfg.optics_blur_prob:
            blur_sigma = float(rng.uniform(0.25, 0.75))
            obs_cam_wb = np.stack(
                [gaussian_filter(obs_cam_wb[..., c], sigma=blur_sigma, mode="reflect") for c in range(3)],
                axis=-1,
            )
        if rng.random() < self.cfg.lateral_ca_prob:
            # Subtle sub-pixel R/B lateral shift (<= 0.7 px)
            dy_r, dx_r = rng.uniform(-0.6, 0.6, size=2)
            dy_b, dx_b = rng.uniform(-0.6, 0.6, size=2)
            obs_cam_wb = obs_cam_wb.copy()
            obs_cam_wb[..., 0] = shift(obs_cam_wb[..., 0], shift=(dy_r, dx_r), order=1, mode="nearest")
            obs_cam_wb[..., 2] = shift(obs_cam_wb[..., 2], shift=(dy_b, dx_b), order=1, mode="nearest")

        # 4. Sample illuminant inverse WB gains -> un-white-balanced sensor linear light
        wb_gains, cct_k, duv = sample_random_illuminant_wb(rng)
        inv_wb = np.array([1.0 / wb_gains[0], 1.0 / wb_gains[1], 1.0 / wb_gains[2]], dtype=np.float32)
        sensor_rgb = obs_cam_wb * inv_wb[None, None, :]

        # 5. Mosaic into RGGB [H/2, W/2, 4] + optional Gr/Gb green imbalance
        raw_2d = np.empty((h_even, w_even), dtype=np.float32)
        raw_2d[0::2, 0::2] = sensor_rgb[0::2, 0::2, 0]  # R
        raw_2d[0::2, 1::2] = sensor_rgb[0::2, 1::2, 1]  # Gr
        raw_2d[1::2, 0::2] = sensor_rgb[1::2, 0::2, 1]  # Gb
        raw_2d[1::2, 1::2] = sensor_rgb[1::2, 1::2, 2]  # B
        clean_rggb = pack_rggb(raw_2d)

        if self.cfg.green_imbalance_std > 0.0:
            imb = float(np.clip(rng.normal(1.0, self.cfg.green_imbalance_std), 0.94, 1.06))
            clean_rggb[..., 2] *= imb

        # Optional residual uncorrected vignetting (simulates Tier 0 / imperfect LSC)
        if rng.random() < self.cfg.residual_vignette_prob:
            hh, hw, _ = clean_rggb.shape
            yy = np.linspace(-1.0, 1.0, hh, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, hw, dtype=np.float32)[None, :]
            r2 = np.clip((xx * xx + yy * yy) * 0.5, 0.0, 1.0)
            base_k = float(rng.uniform(*self.cfg.residual_vignette_strength))
            for ch in range(4):
                ch_k = float(np.clip(base_k * rng.uniform(0.85, 1.15), 0.0, 0.55))
                clean_rggb[..., ch] *= 1.0 - ch_k * r2

        # 6. Realistic CMOS noise (correlated shot + read noise like real ISO scaling)
        u = float(rng.uniform(0.0, 1.0))
        log_ss_lo, log_ss_hi = self.cfg.log_sigma_s_range
        log_sr_lo, log_sr_hi = self.cfg.log_sigma_r_range
        # Shot & read noise are positively correlated across ISO, with sensor-dependent jitter
        sigma_s = float(np.exp(log_ss_lo + u * (log_ss_hi - log_ss_lo) + rng.normal(0.0, 0.35)))
        sigma_r = float(np.exp(log_sr_lo + u * (log_sr_hi - log_sr_lo) + rng.normal(0.0, 0.40)))
        sigma_s = float(np.clip(sigma_s, np.exp(log_ss_lo), np.exp(log_ss_hi)))
        sigma_r = float(np.clip(sigma_r, np.exp(log_sr_lo), np.exp(log_sr_hi)))

        # Pre-clip signal at sensor full-well capacity (1.0) BEFORE shot/read noise
        sig = np.clip(clean_rggb, 0.0, 1.0)
        shot_std = np.sqrt(np.maximum(sigma_s * sig, 0.0))
        noise = rng.normal(0.0, 1.0, size=sig.shape).astype(np.float32) * shot_std

        if rng.random() < self.cfg.heavy_tail_prob:
            # 70% Gaussian + 30% Laplace mixture (same variance sigma_r^2, heavier tails)
            g_noise = rng.normal(0.0, sigma_r, size=sig.shape).astype(np.float32)
            l_noise = rng.laplace(0.0, sigma_r / np.sqrt(2.0), size=sig.shape).astype(np.float32)
            mask = rng.random(size=sig.shape) < 0.30
            noise = noise + np.where(mask, l_noise, g_noise)
        else:
            noise = noise + rng.normal(0.0, sigma_r, size=sig.shape).astype(np.float32)

        row_sigma = 0.0
        col_sigma = 0.0
        if rng.random() < self.cfg.row_banding_prob:
            row_sigma = sigma_r * float(rng.uniform(*self.cfg.row_banding_ratio_range))
            noise = noise + rng.normal(0.0, row_sigma, size=(sig.shape[0], 1, 4)).astype(np.float32)
        if rng.random() < self.cfg.col_banding_prob:
            col_sigma = sigma_r * float(rng.uniform(*self.cfg.col_banding_ratio_range))
            noise = noise + rng.normal(0.0, col_sigma, size=(1, sig.shape[1], 4)).astype(np.float32)

        noisy = sig + noise

        # Occasional hot pixels (Tier 0 resilience)
        if rng.random() < self.cfg.hot_pixel_prob:
            hp_mask = rng.random(size=noisy.shape) < self.cfg.hot_pixel_density
            if np.any(hp_mask):
                hp_vals = rng.uniform(0.3, 1.0, size=noisy.shape).astype(np.float32)
                noisy = np.where(hp_mask, np.maximum(noisy, hp_vals), noisy)

        # 7. Sensor quantization, saturation mask, and pedestal vs zero-clamping
        bit_depth = int(rng.choice(self.cfg.bit_depths))
        white_level = float((1 << bit_depth) - 1)
        zero_pedestal_clamped = bool(rng.random() < self.cfg.zero_pedestal_prob)

        if zero_pedestal_clamped:
            noisy = np.clip(noisy, 0.0, 1.0)
        else:
            # Allow negative read-noise swings around pedestal (like BL=64 on Qualcomm/Moto)
            noisy = np.clip(noisy, -0.1, 1.0)

        noisy_q = np.round(noisy * white_level) / white_level
        sat_thresh = (white_level - 2.0) / white_level
        sat_mask = ((clean_rggb >= 1.0) | (noisy_q >= sat_thresh)).astype(np.float32)

        # 8. Simulated untrusted/uncalibrated gain hint & CCM calibration dropout
        if rng.random() < self.cfg.gain_hint_drop_prob:
            gain_hint = None
        else:
            # Arbitrary monotonic proxy for analog gain with realistic per-device calibration error
            gain_hint = float(np.clip((sigma_s / 1e-4) * np.exp(rng.normal(0.0, 0.35)), 0.1, 1000.0))

        has_calibrated_ccm = bool(rng.random() >= self.cfg.ccm_drop_prob)
        if has_calibrated_ccm:
            # Slight illuminant mismatch jitter (~1-2%) even when calibrated
            ccm_provided = ccm + rng.normal(0.0, 0.015, size=(3, 3)).astype(np.float32)
            ccm_provided = ccm_provided / ccm_provided.sum(axis=1, keepdims=True)
        else:
            ccm_provided = CANONICAL_MOBILE_CCM.copy()

        return SimulatedSample(
            noisy_rggb=noisy_q.astype(np.float32),
            sat_mask=sat_mask,
            clean_cam_rgb_wb=gt_cam_wb.astype(np.float32),
            clean_linear_srgb=gt_srgb.astype(np.float32),
            wb_gains=wb_gains,
            cct_k=cct_k,
            duv=duv,
            ccm_cam_to_srgb=ccm.astype(np.float32),
            ccm_provided=ccm_provided.astype(np.float32),
            has_calibrated_ccm=has_calibrated_ccm,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            row_sigma=row_sigma,
            col_sigma=col_sigma,
            gain_hint=gain_hint,
            zero_pedestal_clamped=zero_pedestal_clamped,
            bit_depth=bit_depth,
        )
