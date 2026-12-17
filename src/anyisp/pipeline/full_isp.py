"""Full modular AnyISP pipeline: Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 (Tiled) -> Stage 4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import zoom

from anyisp.calibration import CANONICAL_MOBILE_CCM, DeviceProfile
from anyisp.io import normalize_raw
from anyisp.models import Adaptive3DLUT, GlobalContextNet, LocalCoreNet, build_local_core, estimate_cct_from_wb

from .tiling import build_stage3_input, run_tiled_local_core


def extract_global_and_noise_inputs(
    rggb_norm: np.ndarray,
    sat_mask: np.ndarray,
    global_size: int = 256,
    noise_crop_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Stage 1 fixed-shape inputs from arbitrary-resolution Stage 0 RGGB [H/2, W/2, 4].

    Returns:
      img_global: [8, global_size, global_size] float32 (downsampled RGGB + sat_mask)
      noise_crop: [4, noise_crop_size, noise_crop_size] float32 (native-res 4-quadrant mosaic
                  preserving exact un-averaged shot noise, read noise, and row/column banding!)
    """
    hh, hw, _ = rggb_norm.shape

    # 1. Downsample full frame to [global_size, global_size] for global scene context
    if hh == global_size and hw == global_size:
        rggb_g = rggb_norm.astype(np.float32)
        sat_g = sat_mask.astype(np.float32)
    else:
        zy = global_size / float(hh)
        zx = global_size / float(hw)
        rggb_g = np.empty((global_size, global_size, 4), dtype=np.float32)
        sat_g = np.empty((global_size, global_size, 4), dtype=np.float32)
        for c in range(4):
            rggb_g[..., c] = zoom(rggb_norm[..., c].astype(np.float32), (zy, zx), order=1, mode="nearest")
            sat_g[..., c] = zoom(sat_mask[..., c].astype(np.float32), (zy, zx), order=1, mode="nearest")

    img_global = np.concatenate([rggb_g, sat_g], axis=-1).transpose(2, 0, 1)  # [8, G, G]

    # 2. Extract 4 native-resolution un-averaged patches (one per quadrant: 2x2 mosaic of q x q)
    # Guarantees the blind noise estimator sees BOTH shadows (read noise) and midtones (shot noise)
    q = noise_crop_size // 2
    src = rggb_norm.astype(np.float32)
    if hh < noise_crop_size or hw < noise_crop_size:
        pad_h = max(0, noise_crop_size - hh)
        pad_w = max(0, noise_crop_size - hw)
        src = np.pad(src, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        hh, hw, _ = src.shape

    centers_y = (int(hh * 0.25), int(hh * 0.75))
    centers_x = (int(hw * 0.25), int(hw * 0.75))
    mosaic = np.empty((noise_crop_size, noise_crop_size, 4), dtype=np.float32)
    for qi, cy in enumerate(centers_y):
        y0 = max(0, min(hh - q, cy - q // 2))
        for qj, cx in enumerate(centers_x):
            x0 = max(0, min(hw - q, cx - q // 2))
            mosaic[qi * q : (qi + 1) * q, qj * q : (qj + 1) * q, :] = src[y0 : y0 + q, x0 : x0 + q, :]

    noise_crop = mosaic.transpose(2, 0, 1)  # [4, 128, 128]
    return np.ascontiguousarray(img_global), np.ascontiguousarray(noise_crop)


@dataclass
class ISPResult:
    """Output of the complete modular AnyISP pipeline."""

    srgb_u8: np.ndarray  # uint8 [H, W, 3] display-ready sRGB
    linear_cam_rgb: np.ndarray  # float32 [H, W, 3] clean linear camera RGB (Stage 3 tap)
    telemetry: dict[str, Any]  # AWB gains, CCT/Duv, blind noise estimates, exposure, CCM


class AnyISPPipeline:
    """End-to-end modular Neural ISP combining Stage 0, Stage 1, Stage 3 (tiled), and Stage 4."""

    def __init__(
        self,
        global_net: GlobalContextNet,
        lut_renderer: Adaptive3DLUT,
        local_core: LocalCoreNet,
        device: str | torch.device = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.global_net = global_net.to(self.device).eval()
        self.lut_renderer = lut_renderer.to(self.device).eval()
        self.local_core = local_core.to(self.device).eval()

    @classmethod
    def from_checkpoints(
        cls,
        stage1_ckpt: str | Path,
        stage3_ckpt: str | Path,
        device: str | torch.device = "cuda",
    ) -> "AnyISPPipeline":
        dev = torch.device(device)
        ck1 = torch.load(stage1_ckpt, map_location=dev, weights_only=False)
        ck3 = torch.load(stage3_ckpt, map_location=dev, weights_only=False)

        global_net = GlobalContextNet(
            num_lut_bases=int(ck1.get("num_lut_bases", 5)),
            width=int(ck1.get("width", 32)),
        )
        global_net.load_state_dict(ck1["global_net"])

        lut_renderer = Adaptive3DLUT(
            num_bases=int(ck1.get("num_lut_bases", 5)),
            lut_dim=int(ck1.get("lut_dim", 17)),
        )
        lut_renderer.load_state_dict(ck1["lut_renderer"])

        local_core = build_local_core(ck3.get("preset", "base"))
        local_core.load_state_dict(ck3.get("ema_model", ck3["model"]))

        return cls(global_net=global_net, lut_renderer=lut_renderer, local_core=local_core, device=dev)

    @torch.no_grad()
    def process_raw(
        self,
        raw_u16: np.ndarray,
        cfa: str,
        white_level: float = 1023.0,
        black_level_native: list[float] | tuple[float, float, float, float] | None = None,
        profile: DeviceProfile | None = None,
        gain_hint: float | None = None,
        wb_override: tuple[float, float, float] | None = None,
        ccm_override: np.ndarray | None = None,
        denoise_strength: float = 1.0,
        exposure_bias_ev: float = 0.0,
        lut_strength: float = 1.0,
        contrast: float = 1.0,
        tile_size: int = 256,
        overlap: int = 32,
        stage4_chunk_rows: int = 512,
    ) -> ISPResult:
        """Run full modular RAW16 -> sRGB inference with zero OEM metadata required."""
        # Stage 0: Deterministic sensor normalization
        norm = normalize_raw(
            raw_u16,
            cfa=profile.cfa_pattern if profile else cfa,
            white_level=profile.white_level if profile else white_level,
            black_level_native=None if profile else black_level_native,
            black_level_rggb=profile.black_level_rggb if profile else None,
            lsc_grid=profile.lsc_array() if profile else None,
            hot_pixels=profile.hot_pixels_rggb if profile else None,
        )

        # Stage 1: Global Context Branch (runs ONCE on 256x256 + 128x128 native noise crop)
        img_g, noise_c = extract_global_and_noise_inputs(norm.rggb, norm.sat_mask)
        t_img_g = torch.from_numpy(img_g[None]).to(self.device)
        t_noise_c = torch.from_numpy(noise_c[None]).to(self.device)
        if gain_hint is None:
            t_hint = torch.zeros((1, 2), dtype=torch.float32, device=self.device)
        else:
            t_hint = torch.tensor([[1.0, math.log1p(max(float(gain_hint), 0.0))]], dtype=torch.float32, device=self.device)

        awb_log, noise_log, exp_log2, lut_w = self.global_net(t_img_g, t_noise_c, t_hint)

        pred_wb = (float(torch.exp(awb_log[0, 0]).item()), 1.0, float(torch.exp(awb_log[0, 1]).item()))
        wb_used = wb_override if wb_override is not None else pred_wb
        sigma_s = float(torch.exp(noise_log[0, 0]).item())
        sigma_r = float(torch.exp(noise_log[0, 1]).item())

        # If profile has calibrated dark-frame read noise and gain_hint is a sensitivity, floor sigma_r safely
        if profile is not None and profile.noise_points and gain_hint is not None:
            cal_sr = profile.predict_read_noise(gain_hint)
            sigma_r = max(sigma_r, 0.5 * cal_sr)

        # Stage 2 + Stage 3: Tiled Local Neural Core -> clean linear Camera RGB
        inp_stage3 = build_stage3_input(
            norm.rggb,
            norm.sat_mask,
            wb_gains=wb_used,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            denoise_strength=denoise_strength,
        )
        lin_cam_rgb = run_tiled_local_core(
            self.local_core,
            inp_stage3,
            tile_size=tile_size,
            overlap=overlap,
            device=self.device,
        )

        # Stage 4: CCT/Duv-interpolated 3x3 CCM + Exposure + Adaptive 3D LUT -> sRGB
        cct_k, duv = estimate_cct_from_wb(wb_used[0], wb_used[2])
        if ccm_override is not None:
            ccm = np.asarray(ccm_override, dtype=np.float32)
        elif profile is not None:
            ccm = profile.interpolate_ccm(cct_k=cct_k, duv=duv)
        else:
            ccm = CANONICAL_MOBILE_CCM.copy()

        # Process Stage 4 in horizontal strips so 16MP+ images keep GPU RAM tiny
        h_full, w_full, _ = lin_cam_rgb.shape
        out_u8 = np.empty((h_full, w_full, 3), dtype=np.uint8)
        for y0 in range(0, h_full, stage4_chunk_rows):
            y1 = min(h_full, y0 + stage4_chunk_rows)
            strip_cam = np.maximum(lin_cam_rgb[y0:y1], 0.0)
            strip_srgb_lin = np.einsum("ij,...j->...i", ccm, strip_cam).astype(np.float32)
            t_lin = torch.from_numpy(np.ascontiguousarray(strip_srgb_lin.transpose(2, 0, 1)[None])).to(self.device)
            t_out = self.lut_renderer(
                t_lin,
                exposure_log2=exp_log2,
                lut_weights=lut_w,
                exposure_bias_ev=exposure_bias_ev,
                lut_strength=lut_strength,
                contrast=contrast,
            )
            arr = t_out[0].float().cpu().numpy().transpose(1, 2, 0)
            out_u8[y0:y1] = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)

        telemetry = {
            "predicted_wb_gains": pred_wb,
            "used_wb_gains": wb_used,
            "estimated_cct_k": round(cct_k, 1),
            "estimated_duv": round(duv, 5),
            "blind_sigma_s": sigma_s,
            "blind_sigma_r": sigma_r,
            "exposure_log2": float(exp_log2[0, 0].item()),
            "exposure_bias_ev": exposure_bias_ev,
            "lut_weights": [round(float(v), 4) for v in lut_w[0].cpu().tolist()],
            "ccm_used": ccm.tolist(),
        }
        return ISPResult(srgb_u8=out_u8, linear_cam_rgb=lin_cam_rgb, telemetry=telemetry)
