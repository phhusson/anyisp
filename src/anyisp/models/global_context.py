"""Stage 1 Global Context Branch (AWB + Blind Noise + Exposure + 3D LUT weights) & Stage 4 Renderer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def estimate_cct_from_wb(g_r: float, g_b: float) -> tuple[float, float]:
    """Approximate (CCT_K, Duv) illuminant coordinates from white-balance gains (g_R, 1.0, g_B).

    Used to interpolate dual/multi-illuminant CCMs in DeviceProfile when no OEM CCT is given.
    High g_b / g_r -> warm tungsten (~2800K); low g_b / g_r -> cool daylight/shade (~7000K).
    """
    ratio = math.log(max(g_b, 0.2) / max(g_r, 0.2))
    # Empirical mobile CMOS mapping: log(g_b/g_r) in [-0.7 (cool 8500K) .. +1.0 (warm 2500K)]
    t = max(0.0, min(1.0, (ratio + 0.65) / 1.65))
    mired = (1e6 / 8500.0) + t * ((1e6 / 2500.0) - (1e6 / 8500.0))
    cct_k = 1e6 / mired
    # Rough Duv proxy from geometric mean of (g_r, g_b): greener light -> higher both gains
    geom = math.sqrt(max(g_r * g_b, 0.1))
    duv = max(-0.015, min(0.020, (math.log(geom / 1.75)) / 14.0))
    return float(cct_k), float(duv)


def _identity_3d_lut(lut_dim: int) -> torch.Tensor:
    """Create identity 3D LUT of shape [3, D, D, D] where grid axes are (B, G, R) for grid_sample."""
    lin = torch.linspace(0.0, 1.0, lut_dim)
    # grid_sample with 5D input [N, C, D_z, H_y, W_x] expects grid coords (x=R, y=G, z=B)
    b, g, r = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([r, g, b], dim=0)  # [3, D, D, D]


class Adaptive3DLUT(nn.Module):
    """Stage 4 Image-Adaptive Basis 3D LUT renderer (smooth, resolution-independent, GLES3/ONNX friendly).

    Learns K residual 3D LUT bases around an identity 3D LUT, weighted per image by Stage 1.
    Operates in smooth gamma-compressed space (y = x^(1/2.2)) so the 17x17x17 LUT allocates
    dense resolution to shadows and midtones instead of wasting bins on bright highlights.
    """

    def __init__(self, num_bases: int = 5, lut_dim: int = 17) -> None:
        super().__init__()
        self.num_bases = num_bases
        self.lut_dim = lut_dim

        self.register_buffer("identity_lut", _identity_3d_lut(lut_dim))  # [3, D, D, D]
        # Learnable residual basis LUTs initialized near zero so training starts from clean identity
        self.basis_residuals = nn.Parameter(torch.zeros(num_bases, 3, lut_dim, lut_dim, lut_dim))
        with torch.no_grad():
            # Give basis 0 a gentle filmic S-curve hint and others small orthogonal tilts for symmetry breaking
            id_lut = self.identity_lut
            s_curve = id_lut + 0.04 * torch.sin(2.0 * math.pi * id_lut) - id_lut  # subtle S-curve residual
            self.basis_residuals[0].copy_(s_curve)
            if num_bases > 1:
                self.basis_residuals[1:].normal_(0.0, 0.005)

    def combine_lut(self, weights: torch.Tensor, lut_strength: float = 1.0) -> torch.Tensor:
        """Compute per-image 3D LUT [B, 3, D, D, D] from Stage 1 weights [B, K]."""
        # weights: [B, K], basis_residuals: [K, 3, D, D, D]
        delta = torch.einsum("bk,kcdhw->bcdhw", weights, self.basis_residuals)
        return (self.identity_lut.unsqueeze(0) + lut_strength * delta).clamp(0.0, 1.2)

    def apply_lut(self, rgb_gamma: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
        """Apply per-image 3D LUT [B, 3, D, D, D] to [B, 3, H, W] values in [0, 1] via trilinear interpolation."""
        b, _, h, w = rgb_gamma.shape
        # Map [0, 1] -> [-1, 1] for F.grid_sample (x=R, y=G, z=B)
        coords = rgb_gamma.clamp(0.0, 1.0) * 2.0 - 1.0  # [B, 3, H, W]
        grid = coords.permute(0, 2, 3, 1).unsqueeze(1)  # [B, 1, H, W, 3]
        out = F.grid_sample(
            lut,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )  # [B, 3, 1, H, W]
        return out.squeeze(2)

    def forward(
        self,
        lin_srgb: torch.Tensor,
        exposure_log2: torch.Tensor,
        lut_weights: torch.Tensor,
        exposure_bias_ev: float = 0.0,
        lut_strength: float = 1.0,
        contrast: float = 1.0,
    ) -> torch.Tensor:
        """Render Linear sRGB [B, 3, H, W] -> display sRGB [B, 3, H, W] in [0, 1].

        Applies a subtle photographic DSLR filmic S-curve (black-point veiling-glare toe +
        midtone contrast + smooth highlight shoulder) and exact sRGB OETF before the 3D LUT.
        Set `contrast=0.0` for pure linear->sRGB (used when training against already-curved sRGB).
        """
        exp_scale = torch.pow(2.0, (exposure_log2 + exposure_bias_ev).clamp(-3.0, 4.5)).view(-1, 1, 1, 1)
        scaled = F.relu(lin_srgb) * exp_scale

        if contrast > 0.0:
            # Gentle DSLR black toe removes ~1.5% indoor veiling glare -> deep rich blacks
            toe = min(0.015 * contrast, 0.04)
            scaled = F.relu(scaled - toe) / (1.0 - toe)
            scaled = torch.pow(scaled.clamp(min=1e-7), 1.0 + 0.12 * contrast)

        # Smooth highlight shoulder (linear near 0, rolls off HDR >1.0 highlights without hard clipping)
        rolled = (scaled * 1.16) / (1.0 + 0.16 * scaled)
        rolled = rolled.clamp(0.0, 1.0)

        # Exact sRGB OETF (linear toe below 0.0031308 keeps deep shadows clean instead of milky)
        srgb_pre = torch.where(
            rolled <= 0.0031308,
            12.92 * rolled,
            1.055 * torch.pow(rolled.clamp(min=1e-7), 1.0 / 2.4) - 0.055,
        )
        lut = self.combine_lut(lut_weights, lut_strength=lut_strength)
        out = self.apply_lut(srgb_pre, lut)
        return out.clamp(0.0, 1.0)

    def regularization_loss(self) -> torch.Tensor:
        """Smoothness (3D TV) + monotonicity penalty ensuring banding-free, well-behaved 3D LUTs."""
        # Full combined identity + each basis for monotonicity check
        luts = self.identity_lut.unsqueeze(0) + self.basis_residuals  # [K, 3, D, D, D]

        # 3D Total Variation (L2 smoothness across adjacent LUT knots)
        dz = self.basis_residuals[:, :, 1:, :, :] - self.basis_residuals[:, :, :-1, :, :]
        dy = self.basis_residuals[:, :, :, 1:, :] - self.basis_residuals[:, :, :, :-1, :]
        dx = self.basis_residuals[:, :, :, :, 1:] - self.basis_residuals[:, :, :, :, :-1]
        tv = (dz * dz).mean() + (dy * dy).mean() + (dx * dx).mean()

        # Monotonicity: R output should increase along R axis (x), G along G axis (y), B along B axis (z)
        mono_r = F.relu(-(luts[:, 0, :, :, 1:] - luts[:, 0, :, :, :-1])).mean()
        mono_g = F.relu(-(luts[:, 1, :, 1:, :] - luts[:, 1, :, :-1, :])).mean()
        mono_b = F.relu(-(luts[:, 2, 1:, :, :] - luts[:, 2, :-1, :, :])).mean()
        return tv + 10.0 * (mono_r + mono_g + mono_b)


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GlobalContextNet(nn.Module):
    """Stage 1 Global Context Branch (~240k params, <2ms mobile CPU, ONNX-safe).

    Inputs:
      - img_global: [B, 8, 256, 256]  (4ch downsampled pre-WB RGGB + 4ch downsampled sat_mask)
      - noise_crop: [B, 4, 128, 128]  (native-resolution un-averaged RGGB crop from 4 quadrants)
      - gain_hint:  [B, 2]            ([has_hint in {0, 1}, log1p(uncalibrated_gain_hint)])

    Outputs (dict of tensors):
      - awb_log_gains:   [B, 2]       (log(g_R), log(g_B)) with g_G = 1.0
      - noise_log_params:[B, 2]       (log(sigma_s), log(sigma_r)) in normalized [0, 1] RAW units
      - exposure_log2:   [B, 1]       global EV exposure shift
      - lut_weights:     [B, K]       adaptive 3D LUT basis weights
    """

    def __init__(self, num_lut_bases: int = 5, width: int = 32) -> None:
        super().__init__()
        self.num_lut_bases = num_lut_bases

        # Scene encoder (sees full 256x256 image -> AWB, exposure, tone/color LUT)
        # Takes 4ch linear + 4ch log-compressed + 4ch sat_mask = 12ch
        self.scene_enc = nn.Sequential(
            _ConvBlock(12, width, stride=2),  # 128x128
            _ConvBlock(width, width * 2, stride=2),  # 64x64
            _ConvBlock(width * 2, width * 3, stride=2),  # 32x32
            _ConvBlock(width * 3, width * 4, stride=2),  # 16x16
            nn.Conv2d(width * 4, width * 4, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.SiLU(inplace=True),
        )
        scene_dim = width * 4 * 2  # concat(mean, std)

        # Native-resolution high-pass noise encoder (preserves exact pixel noise & banding!)
        # Fixed 3x3 high-pass kernel (pixel - local 3x3 mean) implemented as depthwise conv
        hp_kernel = torch.full((4, 1, 3, 3), -1.0 / 9.0)
        hp_kernel[:, :, 1, 1] = 8.0 / 9.0
        self.register_buffer("hp_kernel", hp_kernel)

        # Takes 4ch raw + 4ch |highpass| + 4ch highpass^2 = 12ch
        self.noise_enc = nn.Sequential(
            _ConvBlock(12, 24, stride=2),  # 64x64
            _ConvBlock(24, 48, stride=2),  # 32x32
            _ConvBlock(48, 64, stride=2),  # 16x16
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.SiLU(inplace=True),
        )
        noise_dim = 64 * 2 + 2  # concat(mean, std, gain_hint[2])

        # Dedicated prediction heads
        self.awb_head = nn.Sequential(
            nn.Linear(scene_dim + 4, 64),  # +4 global channel log-means (classic grey-world anchor!)
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.noise_head = nn.Sequential(
            nn.Linear(noise_dim + 8, 64),  # +8 raw/highpass summary stats (log-variance anchor!)
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.tone_head = nn.Sequential(
            nn.Linear(scene_dim + 2, 64),  # conditioned on predicted AWB
            nn.SiLU(inplace=True),
            nn.Linear(64, 1 + num_lut_bases),
        )

        # Initialize bias of noise head around typical mobile sensor mid-ISO (~sigma_s=5e-4, sigma_r=2e-3)
        with torch.no_grad():
            self.noise_head[-1].bias.copy_(torch.tensor([math.log(5e-4), math.log(2e-3)]))
            self.awb_head[-1].bias.copy_(torch.tensor([math.log(1.65), math.log(1.65)]))
            self.tone_head[-1].bias.zero_()

    def _pool_mean_std(self, feat: torch.Tensor) -> torch.Tensor:
        mean = feat.mean(dim=(-2, -1))
        var = ((feat - mean.unsqueeze(-1).unsqueeze(-1)) ** 2).mean(dim=(-2, -1))
        std = torch.sqrt(var + 1e-6)
        return torch.cat([mean, std], dim=1)

    def forward(
        self,
        img_global: torch.Tensor,
        noise_crop: torch.Tensor,
        gain_hint: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns tuple (awb_log_gains, noise_log_params, exposure_log2, lut_weights) for clean ONNX export."""
        rggb_g = img_global[:, :4]
        sat_g = img_global[:, 4:8]

        # Log-compressed scene representation makes dark night scenes & bright daylight equally legible
        log_rggb = torch.log1p(50.0 * F.relu(rggb_g)) / math.log(51.0)
        scene_in = torch.cat([rggb_g, log_rggb, sat_g], dim=1)
        scene_feat = self._pool_mean_std(self.scene_enc(scene_in))

        # Grey-world log-channel anchor (gives AWB head immediate exact ratios)
        ch_means = torch.log(F.relu(rggb_g).mean(dim=(-2, -1)) + 1e-4)  # [B, 4]
        awb_log_gains = self.awb_head(torch.cat([scene_feat, ch_means], dim=1)).clamp(-0.5, 1.7)

        # Native-res high-pass residual branch for blind shot + read noise estimation
        hp = F.conv2d(noise_crop, self.hp_kernel, padding=1, groups=4)
        hp_abs = torch.abs(hp)
        hp_sq = hp * hp
        noise_in = torch.cat([noise_crop, hp_abs * 10.0, torch.log1p(1000.0 * hp_sq)], dim=1)
        noise_feat = self._pool_mean_std(self.noise_enc(noise_in))

        # Explicit dark-vs-bright highpass log-std summary anchors
        crop_mean = F.relu(noise_crop).mean(dim=(-2, -1))  # [B, 4]
        hp_log_std = 0.5 * torch.log(hp_sq.mean(dim=(-2, -1)) + 1e-10)  # [B, 4]
        noise_vec = torch.cat([noise_feat, gain_hint, crop_mean, hp_log_std], dim=1)
        noise_log_params = self.noise_head(noise_vec)
        # Clamp to physically valid range
        log_ss = noise_log_params[:, 0:1].clamp(math.log(5e-6), math.log(5e-2))
        log_sr = noise_log_params[:, 1:2].clamp(math.log(1e-4), math.log(8e-2))
        noise_log_params = torch.cat([log_ss, log_sr], dim=1)

        tone_out = self.tone_head(torch.cat([scene_feat, awb_log_gains.detach()], dim=1))
        exposure_log2 = tone_out[:, 0:1].clamp(-2.5, 3.5)
        lut_weights = tone_out[:, 1:]

        return awb_log_gains, noise_log_params, exposure_log2, lut_weights
