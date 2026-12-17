"""Multi-task losses and metrics for Stage 1 (AWB + Blind Noise + Exposure) & Stage 4 (3D LUT)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def awb_angular_error_deg(pred_log_gains: torch.Tensor, gt_log_gains: torch.Tensor) -> torch.Tensor:
    """Compute per-sample AWB angular error in degrees between predicted & GT illuminant vectors.

    White-balance gains (g_R, 1, g_B) correspond to illuminant chromaticity (1/g_R, 1, 1/g_B).
    """
    ones = torch.ones_like(pred_log_gains[:, 0:1])
    pred_illum = torch.cat([torch.exp(-pred_log_gains[:, 0:1]), ones, torch.exp(-pred_log_gains[:, 1:2])], dim=1)
    gt_illum = torch.cat([torch.exp(-gt_log_gains[:, 0:1]), ones, torch.exp(-gt_log_gains[:, 1:2])], dim=1)

    pred_u = F.normalize(pred_illum, dim=1)
    gt_u = F.normalize(gt_illum, dim=1)
    cos_sim = (pred_u * gt_u).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_sim) * (180.0 / math.pi)


class GlobalAndRenderLoss(nn.Module):
    """Joint multi-task loss for Stage 1 AWB + Blind Noise + Stage 4 DSLR 3D LUT Rendering."""

    def __init__(
        self,
        w_awb: float = 1.5,
        w_noise: float = 0.6,
        w_render: float = 2.0,
        w_lut_reg: float = 0.05,
    ) -> None:
        super().__init__()
        self.w_awb = w_awb
        self.w_noise = w_noise
        self.w_render = w_render
        self.w_lut_reg = w_lut_reg

    def forward(
        self,
        pred_awb_log: torch.Tensor,
        gt_awb_log: torch.Tensor,
        pred_noise_log: torch.Tensor,
        gt_noise_log: torch.Tensor,
        pred_srgb: torch.Tensor,
        target_srgb: torch.Tensor,
        lut_reg_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. AWB: smooth angular error + log-gain L1
        ang_deg = awb_angular_error_deg(pred_awb_log, gt_awb_log)
        loss_awb = (ang_deg / 10.0).mean() + F.smooth_l1_loss(pred_awb_log, gt_awb_log, beta=0.1)

        # 2. Blind Noise: log-space SmoothL1 on (log_sigma_s, log_sigma_r)
        loss_noise = F.smooth_l1_loss(pred_noise_log, gt_noise_log, beta=0.25)

        # 3. DSLR Tone / 3D LUT Rendering: L1 + chroma cosine similarity
        loss_render_l1 = F.l1_loss(pred_srgb, target_srgb)
        p_norm = F.normalize(pred_srgb + 1e-3, dim=1)
        t_norm = F.normalize(target_srgb + 1e-3, dim=1)
        loss_chroma = (1.0 - (p_norm * t_norm).sum(dim=1)).mean()
        loss_render = loss_render_l1 + 0.25 * loss_chroma

        total = (
            self.w_awb * loss_awb
            + self.w_noise * loss_noise
            + self.w_render * loss_render
            + self.w_lut_reg * lut_reg_loss
        )
        metrics = {
            "total": float(total.detach().item()),
            "awb_deg": float(ang_deg.detach().mean().item()),
            "noise_log_l1": float(F.l1_loss(pred_noise_log, gt_noise_log).detach().item()),
            "render_l1": float(loss_render_l1.detach().item()),
        }
        return total, metrics
