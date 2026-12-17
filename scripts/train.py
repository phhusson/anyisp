#!/usr/bin/env python3
"""Train AnyISP Stage 3 LocalCoreNet (Demosaic + Denoise + Highlight Recovery).

Designed for fast local RTX 3090 training via `uv run`:

    uv run --python 3.12 --with torch --with numpy --with scipy --with pillow --with tqdm \\
        python scripts/train.py \\
        --manifest data/clean_linear/manifest.json \\
        --preset base --epochs 60 --batch-size 16 --patch-size 256 \\
        --eval-sessions sessions/
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.data import SimulatedRawDataset
from anyisp.io import CaptureSession, normalize_raw
from anyisp.losses import DualDomainRestorationLoss, compute_psnr
from anyisp.models import build_local_core
from anyisp.pipeline import build_stage3_input, run_tiled_local_core
from anyisp.simulator import SimulatorConfig


def linear_srgb_to_u8(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-8) ** (1.0 / 2.4)) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def cam_rgb_to_display_u8(cam_rgb: np.ndarray, ccm: np.ndarray, exp_scale: float) -> np.ndarray:
    lin_srgb = np.einsum("ij,...j->...i", ccm, np.maximum(cam_rgb, 0.0) * exp_scale)
    lin_srgb = np.maximum(lin_srgb, 0.0)
    lin_srgb = lin_srgb / (1.0 + 0.25 * lin_srgb) * 1.25
    return linear_srgb_to_u8(lin_srgb)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_real_sessions(
    model: torch.nn.Module,
    sessions_root: Path,
    out_dir: Path,
    epoch: int,
    device: torch.device,
) -> None:
    """Render side-by-side (raw bilinear vs Stage 3 neural) crops on real captured phone RAWs."""
    session_jsons = sorted(sessions_root.rglob("session_info.json"))
    if not session_jsons:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    target_cats = ("scene_lowlight", "scene_backlit_hdr", "scene_text_detail")

    for sj in session_jsons[:3]:
        sdir = sj.parent
        session = CaptureSession(sdir)
        prof_path = sdir / "device_profile.json"
        profile = DeviceProfile.load(prof_path) if prof_path.is_file() else calibrate_from_session(sdir)
        lsc = profile.lsc_array()
        ccm = profile.interpolate_ccm(cct_k=5000.0)

        for cat in target_cats:
            shots = session.shots_by_category(cat)
            if not shots:
                continue
            shot = shots[-1]
            norm = normalize_raw(
                shot.load_raw16(),
                cfa=profile.cfa_pattern,
                white_level=profile.white_level,
                black_level_rggb=profile.black_level_rggb,
                lsc_grid=lsc,
                hot_pixels=profile.hot_pixels_rggb,
            )

            # Take a central 1024x1024 full-res (512x512 RGGB) crop for fast epoch-level visual inspection
            hh, hw, _ = norm.rggb.shape
            ch = min(512, hh)
            cw = min(512, hw)
            y0 = (hh - ch) // 2
            x0 = (hw - cw) // 2
            rggb_crop = norm.rggb[y0 : y0 + ch, x0 : x0 + cw]
            sat_crop = norm.sat_mask[y0 : y0 + ch, x0 : x0 + cw]

            wb = shot.oem_wb_gains or profile.neutral_wb_ref or (1.5, 1.0, 1.5)
            sigma_r = profile.predict_read_noise(shot.sensitivity)
            # Heuristic shot noise prior from OEM noise_profile if present, else sensitivity-scaled
            np_prof = shot.capture_result_parsed.get("noise_profile")
            if isinstance(np_prof, list) and len(np_prof) > 0 and isinstance(np_prof[0], list):
                sigma_s = max(float(np_prof[0][0]), 1e-5)
            else:
                iso = float(shot.sensitivity or 200.0)
                sigma_s = max(1e-5 * (iso / 100.0), 1e-5)

            inp_hwc = build_stage3_input(rggb_crop, sat_crop, wb_gains=wb, sigma_s=sigma_s, sigma_r=sigma_r)
            pred_cam = run_tiled_local_core(model, inp_hwc, tile_size=256, overlap=32, device=device)

            # Simple bilinear baseline for side-by-side comparison
            g_arr = np.array([wb[0], wb[1], wb[1], wb[2]], dtype=np.float32)
            rggb_wb = rggb_crop * g_arr[None, None, :]
            base_half = np.stack([rggb_wb[..., 0], 0.5 * (rggb_wb[..., 1] + rggb_wb[..., 2]), rggb_wb[..., 3]], axis=-1)
            base_full = np.repeat(np.repeat(base_half, 2, axis=0), 2, axis=1)

            lum = 0.2126 * pred_cam[..., 0] + 0.7152 * pred_cam[..., 1] + 0.0722 * pred_cam[..., 2]
            p98 = float(np.percentile(np.maximum(lum, 0.0), 98.0))
            exp_scale = float(np.clip(0.85 / max(p98, 1e-4), 0.5, 16.0))

            left = cam_rgb_to_display_u8(base_full, ccm, exp_scale)
            right = cam_rgb_to_display_u8(pred_cam, ccm, exp_scale)
            side = np.concatenate([left, right], axis=1)
            out_png = out_dir / f"ep{epoch:03d}_{profile.device_id}_{cat}.png"
            Image.fromarray(side).save(out_png)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train AnyISP Stage 3 LocalCoreNet.")
    ap.add_argument("--manifest", type=Path, default=Path("data/clean_linear/manifest.json"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/stage3_base"))
    ap.add_argument("--preset", type=str, default="base", choices=["tiny", "small", "base", "large"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--samples-per-epoch", type=int, default=4000)
    ap.add_argument("--val-samples", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patch-size", type=int, default=256, help="Full-res RGB patch size (RGGB is half)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--w-fft", type=float, default=0.05, help="2D FFT amplitude loss weight in mu-law space")
    ap.add_argument("--hard-noise", action="store_true", help="Extend noise range for extreme night/digital-gain HALs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-ram", action="store_true", help="Cache clean linear dataset in RAM for max GPU util")
    ap.add_argument("--resume", type=Path, default=None, help="Resume full training state (model+optimizer+epoch)")
    ap.add_argument("--init-from", type=Path, default=None, help="Initialize weights from checkpoint for fine-tuning")
    ap.add_argument("--eval-sessions", type=Path, default=None, help="Optional real phone sessions dir for visual checks")
    ap.add_argument("--eval-every", type=int, default=5, help="Save real-phone comparison renders every N epochs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    if amp_enabled:
        torch.backends.cudnn.benchmark = True

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)}, amp={amp_dtype})" if amp_enabled else ""))

    sim_cfg = SimulatorConfig()
    if args.hard_noise:
        sim_cfg = SimulatorConfig(
            log_sigma_s_range=(math.log(1e-5), math.log(5.0e-2)),
            log_sigma_r_range=(math.log(3e-4), math.log(5.5e-2)),
            row_banding_prob=0.80,
            row_banding_ratio_range=(0.04, 0.55),
        )

    train_ds = SimulatedRawDataset(
        args.manifest,
        split="train",
        patch_size=args.patch_size,
        samples_per_epoch=args.samples_per_epoch,
        sim_config=sim_cfg,
        cache_in_ram=args.cache_ram,
        seed=args.seed,
    )
    val_ds = SimulatedRawDataset(
        args.manifest,
        split="val",
        patch_size=args.patch_size,
        samples_per_epoch=args.val_samples,
        sim_config=sim_cfg,
        cache_in_ram=args.cache_ram,
        seed=args.seed + 1000,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=amp_enabled,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=amp_enabled,
    )

    model = build_local_core(args.preset).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: LocalCoreNet(preset={args.preset!r}, params={n_params / 1e6:.3f}M)")

    criterion = DualDomainRestorationLoss(w_fft=args.w_fft)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    start_epoch = 1
    best_val_psnr = -1.0
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_psnr = float(ckpt.get("best_val_psnr", -1.0))
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_psnr={best_val_psnr:.2f} dB)")
    elif args.init_from is not None and args.init_from.is_file():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        state = ckpt.get("ema_model", ckpt["model"])
        model.load_state_dict(state)
        ema_model.load_state_dict(state)
        print(f"Initialized weights from {args.init_from} for fine-tuning (fresh LR schedule)")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "config.json").write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    metrics_file = args.run_dir / "metrics.jsonl"

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(500, max(10, total_steps // 20))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            lr = args.lr * float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_steps = 0

        for batch in train_loader:
            lr = set_lr(global_step)
            inp = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            sat = batch["sat_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                pred = model(inp)
                loss, _ = criterion(pred, target, sat)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            update_ema(ema_model, model, args.ema_decay)
            tr_loss += float(loss.detach().item())
            tr_steps += 1
            global_step += 1

        # Validation with EMA weights
        ema_model.eval()
        val_loss = 0.0
        val_psnr_lin = 0.0
        val_psnr_gamma = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                inp = batch["input"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                sat = batch["sat_mask"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    pred = ema_model(inp)
                    vloss, _ = criterion(pred, target, sat)
                val_loss += float(vloss.item())
                val_psnr_lin += compute_psnr(pred.float(), target.float(), max_val=1.0)
                # Perceptual sRGB-gamma PSNR
                p_g = pred.float().clamp(0.0, 1.0).pow(1.0 / 2.2)
                t_g = target.float().clamp(0.0, 1.0).pow(1.0 / 2.2)
                val_psnr_gamma += compute_psnr(p_g, t_g, max_val=1.0)
                val_batches += 1

        tr_loss /= max(tr_steps, 1)
        val_loss /= max(val_batches, 1)
        val_psnr_lin /= max(val_batches, 1)
        val_psnr_gamma /= max(val_batches, 1)
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "val_psnr_linear": val_psnr_lin,
            "val_psnr_gamma": val_psnr_gamma,
            "sec": round(dt, 1),
        }
        with metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"loss={tr_loss:.4f} val={val_loss:.4f} "
            f"psnr_lin={val_psnr_lin:.2f}dB psnr_srgb={val_psnr_gamma:.2f}dB "
            f"lr={lr:.2e} ({dt:.1f}s)",
            flush=True,
        )

        ckpt = {
            "epoch": epoch,
            "preset": args.preset,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_psnr": max(best_val_psnr, val_psnr_gamma),
        }
        torch.save(ckpt, args.run_dir / "last.pt")
        if val_psnr_gamma > best_val_psnr:
            best_val_psnr = val_psnr_gamma
            torch.save(ckpt, args.run_dir / "best.pt")

        if args.eval_sessions is not None and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs):
            evaluate_real_sessions(
                ema_model,
                args.eval_sessions,
                args.run_dir / "real_phone_samples",
                epoch=epoch,
                device=device,
            )

    print(f"Training complete. Best val sRGB PSNR: {best_val_psnr:.2f} dB -> {args.run_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
