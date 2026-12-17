"""Loss functions and metrics for Stage 3 linear restoration (Demosaic + Denoise + Highlight Recovery)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mu_law_compress(x: torch.Tensor, mu: float = 500.0) -> torch.Tensor:
    """Smooth perceptual tone compression for linear light (gives shadows proper gradient weight)."""
    # Preserve sign gracefully if prediction dips slightly negative, avoiding NaN grads near 0
    pos = F.relu(x)
    neg = -F.relu(-x)
    denom = math.log(1.0 + mu)
    return (torch.log1p(mu * pos) - torch.log1p(-mu * neg)) / denom


def _charbonnier(diff: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return torch.sqrt(diff * diff + eps * eps)


def _spatial_gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


class DualDomainRestorationLoss(nn.Module):
    """Combines linear + mu-law Charbonnier + mu-law edge gradient + optional FFT amplitude loss."""

    def __init__(
        self,
        mu: float = 500.0,
        w_linear: float = 0.35,
        w_mu: float = 1.0,
        w_grad: float = 0.30,
        w_fft: float = 0.05,
        highlight_boost: float = 0.75,
    ) -> None:
        super().__init__()
        self.mu = mu
        self.w_linear = w_linear
        self.w_mu = w_mu
        self.w_grad = w_grad
        self.w_fft = w_fft
        self.highlight_boost = highlight_boost

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sat_mask_half: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Build per-pixel weight map (1.0 normal, up to 1 + highlight_boost where any channel saturated)
        if sat_mask_half is not None and self.highlight_boost > 0.0:
            any_sat = sat_mask_half.amax(dim=1, keepdim=True)
            any_sat_full = F.interpolate(any_sat, size=pred.shape[-2:], mode="nearest")
            weight = 1.0 + self.highlight_boost * any_sat_full
        else:
            weight = None

        # 1. Linear-space Charbonnier (preserves highlight & midtone photometric accuracy)
        loss_lin_map = _charbonnier(pred - target, eps=1e-4)
        loss_lin = (loss_lin_map * weight).mean() if weight is not None else loss_lin_map.mean()

        # 2. Mu-law compressed Charbonnier (crucial for clean ISO 3200 shadows & zero banding)
        pred_mu = mu_law_compress(pred, self.mu)
        targ_mu = mu_law_compress(target, self.mu)
        loss_mu_map = _charbonnier(pred_mu - targ_mu, eps=1e-4)
        loss_mu = (loss_mu_map * weight).mean() if weight is not None else loss_mu_map.mean()

        # 3. Edge/gradient loss in mu-law domain (sharpens demosaicing & kills zippering/moire)
        pdx, pdy = _spatial_gradients(pred_mu)
        tdx, tdy = _spatial_gradients(targ_mu)
        loss_grad = _charbonnier(pdx - tdx, eps=1e-4).mean() + _charbonnier(pdy - tdy, eps=1e-4).mean()

        # 4. 2D FFT amplitude loss in mu-law domain (preserves crisp micro-texture & suppresses moire)
        if self.w_fft > 0.0:
            # Run FFT in float32 for numerical stability under bf16/fp16 AMP
            p_fft = torch.fft.rfft2(pred_mu.float(), norm="ortho")
            t_fft = torch.fft.rfft2(targ_mu.float(), norm="ortho")
            loss_fft = F.l1_loss(torch.abs(p_fft), torch.abs(t_fft))
        else:
            loss_fft = pred.new_zeros(())

        total = self.w_linear * loss_lin + self.w_mu * loss_mu + self.w_grad * loss_grad + self.w_fft * loss_fft
        parts = {
            "total": float(total.detach().item()),
            "linear": float(loss_lin.detach().item()),
            "mu": float(loss_mu.detach().item()),
            "grad": float(loss_grad.detach().item()),
            "fft": float(loss_fft.detach().item()),
        }
        return total, parts


@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """Compute PSNR on clipped [0, max_val] linear or gamma-encoded tensors."""
    p = pred.clamp(0.0, max_val)
    t = target.clamp(0.0, max_val)
    mse = F.mse_loss(p, t).item()
    if mse <= 1e-12:
        return 60.0
    return 10.0 * math.log10((max_val * max_val) / mse)
