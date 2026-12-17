"""Stage 3 Local Neural Core: ONNX-clean lightweight U-Net for Demosaic + Denoise + Highlight Recovery."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NAFBlockLite(nn.Module):
    """Normalization-free, ONNX-safe residual block inspired by NAFNet / ConvNeXt-lite.

    Uses only Conv2d, DWConv2d, SiLU, global mean pooling, Sigmoid, Mul, Add.
    No LayerNorm / BatchNorm -> clean tiling, zero batch-stat drift, trivial ONNX/mobile export.
    """

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        mid = channels * dw_expand
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.dw = nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid)
        self.act1 = nn.SiLU(inplace=True)
        # Simplified Channel Attention (pure global mean + 1x1 conv + sigmoid)
        self.sca = nn.Conv2d(mid, mid, kernel_size=1)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1)

        ffn_mid = channels * ffn_expand
        self.ffn1 = nn.Conv2d(channels, ffn_mid, kernel_size=1)
        self.act2 = nn.SiLU(inplace=True)
        self.ffn2 = nn.Conv2d(ffn_mid, channels, kernel_size=1)

        # Learnable LayerScale residual weights stabilize deep norm-free training
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act1(self.dw(self.pw1(x)))
        w = torch.sigmoid(self.sca(y.mean(dim=(-2, -1), keepdim=True)))
        y = self.pw2(y * w)
        x = x + y * self.beta

        z = self.ffn2(self.act2(self.ffn1(x)))
        return x + z * self.gamma


class LocalCoreNet(nn.Module):
    """Stage 3 tiled local restoration network: WB-scaled RGGB + noise + sat_mask -> Linear Camera RGB.

    Input:  [B, 9, H/2, W/2]
            ch 0..3: WB-scaled linear RGGB (unclipped >1.0 highlights preserved)
            ch 4:    expected noise std map sigma(y) (scaled by user denoise_strength)
            ch 5..8: per-channel pre-WB sensor saturation mask (0 or 1)
    Output: [B, 3, H, W]
            clean, demosaiced, denoised, highlight-reconstructed Linear Camera RGB (WB-scaled)
    """

    def __init__(
        self,
        in_channels: int = 9,
        width: int = 32,
        enc_blocks: tuple[int, ...] = (2, 2, 3),
        middle_blocks: int = 2,
        dec_blocks: tuple[int, ...] = (2, 2, 2),
    ) -> None:
        super().__init__()
        assert len(enc_blocks) == len(dec_blocks)
        self.in_channels = in_channels
        self.num_scales = len(enc_blocks)

        self.intro = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = width
        for num_b in enc_blocks:
            self.encoders.append(nn.Sequential(*[NAFBlockLite(ch) for _ in range(num_b)]))
            self.downs.append(nn.Conv2d(ch, ch * 2, kernel_size=2, stride=2))
            ch *= 2

        self.middle = nn.Sequential(*[NAFBlockLite(ch) for _ in range(middle_blocks)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for num_b in dec_blocks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlockLite(ch) for _ in range(num_b)]))

        # Full-res 2x upsample via PixelShuffle + tiny full-res residual refinement conv
        full_ch = max(12, width // 2)
        self.up_out = nn.Sequential(
            nn.Conv2d(width, full_ch * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
            nn.Conv2d(full_ch, 3, kernel_size=3, padding=1),
        )

    def _bilinear_rgb_skip(self, rggb_wb: torch.Tensor) -> torch.Tensor:
        r = rggb_wb[:, 0:1]
        g = 0.5 * (rggb_wb[:, 1:2] + rggb_wb[:, 2:3])
        b = rggb_wb[:, 3:4]
        rgb_half = torch.cat([r, g, b], dim=1)
        return F.interpolate(rgb_half, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad spatial dims to multiple of 2^num_scales (ONNX-safe when input is already a multiple)
        mult = 1 << self.num_scales
        _, _, hh, hw = x.shape
        pad_h = (mult - (hh % mult)) % mult
        pad_w = (mult - (hw % mult)) % mult
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x

        skip_rgb = self._bilinear_rgb_skip(x_in[:, :4])

        feat = self.intro(x_in)
        skips: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            feat = enc(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.middle(feat)

        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            feat = up(feat)
            feat = feat + skip
            feat = dec(feat)

        residual = self.up_out(feat)
        out = skip_rgb + residual

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, : hh * 2, : hw * 2]
        return out


def build_local_core(preset: str = "base") -> LocalCoreNet:
    presets = {
        "tiny": dict(width=20, enc_blocks=(1, 1, 2), middle_blocks=1, dec_blocks=(1, 1, 1)),
        "small": dict(width=24, enc_blocks=(1, 2, 2), middle_blocks=2, dec_blocks=(2, 2, 1)),
        "base": dict(width=32, enc_blocks=(2, 2, 3), middle_blocks=2, dec_blocks=(2, 2, 2)),
        "large": dict(width=48, enc_blocks=(2, 3, 4), middle_blocks=3, dec_blocks=(3, 2, 2)),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {list(presets)}")
    return LocalCoreNet(**presets[preset])
