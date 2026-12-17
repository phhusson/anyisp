"""PyTorch Dataset pairing clean linear RGB/HDR images with the on-the-fly sensor physics simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from anyisp.pipeline.tiling import build_stage3_input
from anyisp.simulator import SensorPhysicsSimulator, SimulatorConfig


class SimulatedRawDataset(Dataset):
    """Samples random crops from clean linear images and synthesizes virtual-sensor RAW on the fly."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        patch_size: int = 256,
        samples_per_epoch: int | None = None,
        sim_config: SimulatorConfig | None = None,
        cache_in_ram: bool = False,
        seed: int = 42,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = manifest[split]
        if not self.items:
            raise ValueError(f"No items found for split={split!r} in {self.manifest_path}")

        self.split = split
        self.patch_size = (patch_size // 2) * 2
        self.samples_per_epoch = samples_per_epoch or (len(self.items) * (8 if split == "train" else 2))
        self.simulator = SensorPhysicsSimulator(sim_config or SimulatorConfig())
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
            rng = np.random.default_rng(self.seed + index * 9973)
            img_idx = index % len(self.items)
        else:
            # Worker-safe fresh entropy per sample
            rng = np.random.default_rng()
            img_idx = int(rng.integers(0, len(self.items)))

        img = self._load_image(img_idx)
        h, w, _ = img.shape
        ps = self.patch_size

        # Pad if image is smaller than requested patch size
        if h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            h, w, _ = img.shape

        if self.split == "val":
            y0 = (h - ps) // 2
            x0 = (w - ps) // 2
        else:
            y0 = int(rng.integers(0, h - ps + 1))
            x0 = int(rng.integers(0, w - ps + 1))

        crop = img[y0 : y0 + ps, x0 : x0 + ps, :]

        # Geometric augmentation for training
        if self.split == "train":
            if rng.random() < 0.5:
                crop = crop[:, ::-1, :]
            if rng.random() < 0.5:
                crop = crop[::-1, :, :]
            k = int(rng.integers(0, 4))
            if k > 0:
                crop = np.rot90(crop, k, axes=(0, 1))
            crop = np.ascontiguousarray(crop)

        sim = self.simulator.simulate(crop, rng=rng)

        # Mild noise-map & WB perturbation during training so Stage 3 stays robust to imperfect Stage 1 estimates
        if self.split == "train":
            sigma_s_in = sim.sigma_s * float(np.exp(rng.normal(0.0, 0.15)))
            sigma_r_in = sim.sigma_r * float(np.exp(rng.normal(0.0, 0.15)))
            wb_in = sim.wb_gains
        else:
            sigma_s_in = sim.sigma_s
            sigma_r_in = sim.sigma_r
            wb_in = sim.wb_gains

        inp_hwc = build_stage3_input(
            rggb_norm=sim.noisy_rggb,
            sat_mask=sim.sat_mask,
            wb_gains=wb_in,
            sigma_s=sigma_s_in,
            sigma_r=sigma_r_in,
        )

        return {
            "input": torch.from_numpy(np.ascontiguousarray(inp_hwc.transpose(2, 0, 1))),  # [9, H/2, W/2]
            "target": torch.from_numpy(np.ascontiguousarray(sim.clean_cam_rgb_wb.transpose(2, 0, 1))),  # [3, H, W]
            "sat_mask": torch.from_numpy(np.ascontiguousarray(sim.sat_mask.transpose(2, 0, 1))),  # [4, H/2, W/2]
        }
