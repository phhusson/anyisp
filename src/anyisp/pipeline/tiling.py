"""Overlapped tiled inference engine for seam-free full-resolution (12MP-48MP) Stage 3 execution."""

from __future__ import annotations

import numpy as np
import torch


def build_stage3_input(
    rggb_norm: np.ndarray,
    sat_mask: np.ndarray,
    wb_gains: tuple[float, float, float],
    sigma_s: float,
    sigma_r: float,
    denoise_strength: float = 1.0,
) -> np.ndarray:
    """Build the 9-channel Stage 3 input tensor [H/2, W/2, 9] from Stage 0 outputs + WB + noise params.

    Channels:
      0..3: WB-scaled RGGB (NOT hard-clipped at 1.0 so highlight recovery retains headroom)
      4:    Expected pixelwise noise std sigma(y) in WB-scaled space (scaled by denoise_strength)
      5..8: Per-channel pre-WB saturation mask
    """
    g = np.array([wb_gains[0], wb_gains[1], wb_gains[1], wb_gains[2]], dtype=np.float32)
    rggb_wb = rggb_norm.astype(np.float32) * g[None, None, :]

    # Compute expected noise std per channel in WB-scaled space and take RMS across the 4 Bayer channels
    raw_pos = np.maximum(rggb_norm.astype(np.float32), 0.0)
    var_ch = (float(sigma_s) * raw_pos + float(sigma_r) ** 2) * (g[None, None, :] ** 2)
    noise_map = np.sqrt(np.maximum(var_ch.mean(axis=-1, keepdims=True), 1e-12)) * float(denoise_strength)
    noise_map = np.clip(noise_map, 0.0, 0.5).astype(np.float32)

    return np.concatenate([rggb_wb, noise_map, sat_mask.astype(np.float32)], axis=-1)


def _hann_2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32)
    return np.outer(wy, wx) + 1e-4


@torch.no_grad()
def run_tiled_local_core(
    model: torch.nn.Module,
    inp_hwc: np.ndarray,
    tile_size: int = 256,
    overlap: int = 32,
    device: str | torch.device = "cuda",
    use_amp: bool = True,
) -> np.ndarray:
    """Run LocalCoreNet over an arbitrary-resolution [H/2, W/2, 9] input with Hann-feathered tiling.

    Returns:
      Linear Camera RGB [H, W, 3] float32 with zero tile-boundary seams.
    """
    model.eval()
    hh, hw, ch = inp_hwc.shape
    out_h, out_w = hh * 2, hw * 2
    accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
    w_accum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    step = max(16, tile_size - overlap)
    ys = list(range(0, max(1, hh - tile_size + 1), step))
    if ys[-1] + tile_size < hh:
        ys.append(max(0, hh - tile_size))
    xs = list(range(0, max(1, hw - tile_size + 1), step))
    if xs[-1] + tile_size < hw:
        xs.append(max(0, hw - tile_size))

    dev = torch.device(device)
    amp_enabled = use_amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    for y0 in ys:
        y1 = min(hh, y0 + tile_size)
        for x0 in xs:
            x1 = min(hw, x0 + tile_size)
            patch = inp_hwc[y0:y1, x0:x1, :]
            ph, pw, _ = patch.shape
            tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)[None])).to(dev)

            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                pred = model(tensor)

            pred_np = pred[0].float().cpu().numpy().transpose(1, 2, 0)  # [2*ph, 2*pw, 3]
            win = _hann_2d(ph * 2, pw * 2)[..., None]

            oy0, oy1 = y0 * 2, y1 * 2
            ox0, ox1 = x0 * 2, x1 * 2
            accum[oy0:oy1, ox0:ox1] += pred_np * win
            w_accum[oy0:oy1, ox0:ox1] += win

    return accum / np.maximum(w_accum, 1e-6)
