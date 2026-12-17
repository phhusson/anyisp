"""Dataset for Phase 2 training of Stage 1 (Global AWB + Blind Noise + Exposure) & Stage 4 (3D LUT)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import zoom
from torch.utils.data import Dataset

from anyisp.pipeline.full_isp import extract_global_and_noise_inputs
from anyisp.simulator import SensorPhysicsSimulator, SimulatorConfig


def target_linear_to_dslr_srgb(lin_srgb: np.ndarray) -> np.ndarray:
    """Convert original well-exposed clean linear RGB/HDR -> natural DSLR/FiveK target sRGB [0, 1].

    For DIV2K images (already normalized in [0, 1] linear light), this recovers the exact
    original crisp DSLR photograph. For Poly Haven HDRIs (>1.0 highlights), applies a gentle
    filmic shoulder above ~0.75 so bright lights roll off naturally without harsh clipping.
    """
    x = np.maximum(lin_srgb.astype(np.float32), 0.0)
    # Only apply soft highlight shoulder if image actually contains HDR values > 1.05
    if float(x.max()) > 1.05:
        x = x / (1.0 + 0.15 * x) * 1.15
    x = np.clip(x, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _resize_rgb(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w, _ = img.shape
    if h == out_h and w == out_w:
        return img.astype(np.float32)
    out = np.empty((out_h, out_w, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = zoom(img[..., c].astype(np.float32), (out_h / h, out_w / w), order=1, mode="nearest")
    return np.maximum(out, 0.0)


class GlobalContextDataset(Dataset):
    """Full-scene + native-resolution simulator dataset for Stage 1 + Stage 4 training.

    Unlike Stage 3 (small crops), Stage 1 needs full-scene context (AWB & exposure) AND
    un-downsampled pixel noise (blind shot/read noise estimation). We simulate at 512x512 RGB
    (= 256x256 RGGB), feed the full 256x256 RGGB to the scene branch, and extract a 4-quadrant
    native-resolution 128x128 RGGB patch for the noise branch.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        samples_per_epoch: int | None = None,
        sim_config: SimulatorConfig | None = None,
        cache_in_ram: bool = False,
        seed: int = 42,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        # Exclude pure procedural geometric patterns from AWB/tone training (keep real DIV2K + PolyHaven!)
        all_items: list[dict[str, Any]] = manifest[split]
        real_items = [it for it in all_items if it.get("source") != "synthetic"]
        self.items = real_items if real_items else all_items

        self.split = split
        self.samples_per_epoch = samples_per_epoch or (len(self.items) * (4 if split == "train" else 2))
        self.simulator = SensorPhysicsSimulator(
            sim_config
            or SimulatorConfig(
                # Disable slow optics blur/CA during global-branch training (irrelevant at 256x256 global scale)
                optics_blur_prob=0.0,
                lateral_ca_prob=0.0,
            )
        )
        self.seed = seed
        self._cache: list[np.ndarray] | None = None
        if cache_in_ram:
            self._cache = [np.load(self.root_dir / it["path"]) for it in self.items]

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_image(self, idx: int) -> np.ndarray:
        if self._cache is not None:
            return self._cache[idx].astype(np.float32)
        return np.load(self.root_dir / self.items[idx]["path"]).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.split == "val":
            rng = np.random.default_rng(self.seed + index * 7919)
            img_idx = index % len(self.items)
        else:
            rng = np.random.default_rng()
            img_idx = int(rng.integers(0, len(self.items)))

        img_full = self._load_image(img_idx)
        # Random horizontal flip for train augmentation; resize full scene to 512x512 RGB (256x256 RGGB)
        if self.split == "train" and rng.random() < 0.5:
            img_full = img_full[:, ::-1, :]

        # Take a wide scene crop (75%-100% of original FOV) so Stage 1 sees realistic full-scene composition
        h, w, _ = img_full.shape
        if self.split == "train":
            frac = float(rng.uniform(0.75, 1.0))
            ch = max(64, int(round(h * frac)))
            cw = max(64, int(round(w * frac)))
            y0 = int(rng.integers(0, h - ch + 1))
            x0 = int(rng.integers(0, w - cw + 1))
            scene = img_full[y0 : y0 + ch, x0 : x0 + cw, :]
        else:
            scene = img_full

        orig_512 = _resize_rgb(scene, 512, 512)
        # Target natural DSLR sRGB (BEFORE random simulator exposure shift -> trains true Auto-Exposure!)
        target_srgb_256 = target_linear_to_dslr_srgb(_resize_rgb(orig_512, 256, 256))

        # Run randomized sensor physics simulator (injects random exposure, CCM, WB, shot/read/banding noise!)
        sim = self.simulator.simulate(orig_512, rng=rng)

        # Build exact Stage 1 inputs: img_global [8, 256, 256], noise_crop [4, 128, 128]
        img_global, noise_crop = extract_global_and_noise_inputs(sim.noisy_rggb, sim.sat_mask)

        # Optional untrusted gain hint [has_hint, log1p(gain_hint)]
        if sim.gain_hint is None:
            gain_hint = np.array([0.0, 0.0], dtype=np.float32)
        else:
            gain_hint = np.array([1.0, float(np.log1p(sim.gain_hint))], dtype=np.float32)

        # Linear sRGB handed to Stage 4 (after Stage 3 clean cam RGB + provided/fallback CCM)
        cam_256 = _resize_rgb(sim.clean_cam_rgb_wb, 256, 256)
        lin_srgb_in_256 = np.einsum("ij,...j->...i", sim.ccm_provided, cam_256).astype(np.float32)
        lin_srgb_in_256 = np.maximum(lin_srgb_in_256, 0.0)

        awb_log_gt = np.array([np.log(sim.wb_gains[0]), np.log(sim.wb_gains[2])], dtype=np.float32)
        noise_log_gt = np.array([np.log(sim.sigma_s), np.log(sim.sigma_r)], dtype=np.float32)

        return {
            "img_global": torch.from_numpy(img_global),  # [8, 256, 256]
            "noise_crop": torch.from_numpy(noise_crop),  # [4, 128, 128]
            "gain_hint": torch.from_numpy(gain_hint),  # [2]
            "lin_srgb_in": torch.from_numpy(np.ascontiguousarray(lin_srgb_in_256.transpose(2, 0, 1))),  # [3, 256, 256]
            "target_srgb": torch.from_numpy(np.ascontiguousarray(target_srgb_256.transpose(2, 0, 1))),  # [3, 256, 256]
            "awb_log_gt": torch.from_numpy(awb_log_gt),  # [2]
            "noise_log_gt": torch.from_numpy(noise_log_gt),  # [2]
        }
