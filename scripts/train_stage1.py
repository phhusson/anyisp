#!/usr/bin/env python3
"""Train AnyISP Stage 1 (Global AWB + Blind Noise + Exposure) & Stage 4 (Adaptive 3D LUT).

Example (`uv run` on local RTX 3090, ~5-8 minutes for 40 epochs):

    uv run --python 3.12 --with torch --with numpy --with scipy --with pillow \\
        python scripts/train_stage1.py \\
        --manifest data/clean_linear/manifest.json \\
        --run-dir runs/stage1_global \\
        --epochs 40 --samples-per-epoch 2500 --batch-size 24 --workers 8 --cache-ram \\
        --stage3-ckpt runs/stage3_base/best.pt \\
        --eval-sessions sessions/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.calibration import DeviceProfile, calibrate_from_session
from anyisp.data import GlobalContextDataset
from anyisp.io import CaptureSession
from anyisp.losses import GlobalAndRenderLoss, compute_psnr
from anyisp.models import Adaptive3DLUT, GlobalContextNet, build_local_core
from anyisp.pipeline import AnyISPPipeline
from anyisp.simulator import SimulatorConfig


@torch.no_grad()
def evaluate_full_isp_vs_oem(
    global_net: GlobalContextNet,
    lut_renderer: Adaptive3DLUT,
    stage3_ckpt: Path,
    sessions_root: Path,
    out_dir: Path,
    epoch: int,
    device: torch.device,
) -> None:
    """Run FULL zero-OEM-metadata AnyISP pipeline on real phones and compare vs Stock OEM JPEG."""
    ck3 = torch.load(stage3_ckpt, map_location=device, weights_only=False)
    local_core = build_local_core(ck3.get("preset", "base")).to(device)
    local_core.load_state_dict(ck3.get("ema_model", ck3["model"]))
    pipe = AnyISPPipeline(global_net, lut_renderer, local_core, device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    session_jsons = sorted(sessions_root.rglob("session_info.json"))
    target_cats = ("scene_indoor_warm", "scene_lowlight", "scene_backlit_hdr")

    for sj in session_jsons[:5]:
        sdir = sj.parent
        session = CaptureSession(sdir)
        prof_path = sdir / "device_profile.json"
        profile = DeviceProfile.load(prof_path) if prof_path.is_file() else calibrate_from_session(sdir)

        for cat in target_cats:
            shots = session.shots_by_category(cat)
            if not shots:
                continue
            shot = shots[-1]
            res = pipe.process_raw(
                shot.load_raw16(),
                cfa=profile.cfa_pattern,
                white_level=profile.white_level,
                profile=profile,
                gain_hint=None,  # Pure blind noise estimation!
                wb_override=None,  # Pure neural AWB!
            )

            anyisp_im = Image.fromarray(res.srgb_u8)
            if anyisp_im.width > 1024:
                anyisp_im = anyisp_im.resize(
                    (1024, max(1, int(anyisp_im.height * (1024 / anyisp_im.width)))),
                    Image.Resampling.BILINEAR,
                )

            if shot.oem_jpeg_path is not None and shot.oem_jpeg_path.is_file():
                with Image.open(shot.oem_jpeg_path) as raw_jpg:
                    oem_im = raw_jpg.convert("RGB")
                # Match orientation/dimensions with raw sensor layout for clean side-by-side
                if oem_im.size != anyisp_im.size:
                    oem_im = oem_im.resize(anyisp_im.size, Image.Resampling.BILINEAR)
                side = Image.new("RGB", (anyisp_im.width * 2, anyisp_im.height))
                side.paste(oem_im, (0, 0))
                side.paste(anyisp_im, (anyisp_im.width, 0))
                side.save(out_dir / f"ep{epoch:03d}_{profile.device_id}_{cat}_oem_vs_anyisp.png")
            else:
                anyisp_im.save(out_dir / f"ep{epoch:03d}_{profile.device_id}_{cat}_anyisp.png")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train AnyISP Stage 1 (Global) + Stage 4 (3D LUT).")
    ap.add_argument("--manifest", type=Path, default=Path("data/clean_linear/manifest.json"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/stage1_global"))
    ap.add_argument("--num-lut-bases", type=int, default=5)
    ap.add_argument("--lut-dim", type=int, default=17)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples-per-epoch", type=int, default=2500)
    ap.add_argument("--val-samples", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-ram", action="store_true")
    ap.add_argument("--hard-noise", action="store_true", help="Extend noise range for extreme night/digital-gain HALs")
    ap.add_argument("--stage3-ckpt", type=Path, default=None, help="Optional Stage 3 ckpt for real-phone full ISP checks")
    ap.add_argument("--eval-sessions", type=Path, default=None, help="Optional real phone sessions dir")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)}, amp={amp_dtype})" if amp_enabled else ""))

    sim_cfg = SimulatorConfig(optics_blur_prob=0.0, lateral_ca_prob=0.0)
    if args.hard_noise:
        sim_cfg = SimulatorConfig(
            optics_blur_prob=0.0,
            lateral_ca_prob=0.0,
            log_sigma_s_range=(math.log(1e-5), math.log(5.0e-2)),
            log_sigma_r_range=(math.log(3e-4), math.log(5.5e-2)),
            row_banding_prob=0.80,
            row_banding_ratio_range=(0.04, 0.55),
        )

    train_ds = GlobalContextDataset(
        args.manifest,
        split="train",
        samples_per_epoch=args.samples_per_epoch,
        sim_config=sim_cfg,
        cache_in_ram=args.cache_ram,
        seed=args.seed,
    )
    val_ds = GlobalContextDataset(
        args.manifest,
        split="val",
        samples_per_epoch=args.val_samples,
        sim_config=sim_cfg,
        cache_in_ram=args.cache_ram,
        seed=args.seed + 500,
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

    global_net = GlobalContextNet(num_lut_bases=args.num_lut_bases, width=args.width).to(device)
    lut_renderer = Adaptive3DLUT(num_bases=args.num_lut_bases, lut_dim=args.lut_dim).to(device)
    n_params = sum(p.numel() for p in global_net.parameters()) + sum(p.numel() for p in lut_renderer.parameters())
    print(f"Model: GlobalContextNet + Adaptive3DLUT ({n_params / 1e3:.1f}k params)")

    criterion = GlobalAndRenderLoss()
    params = list(global_net.parameters()) + list(lut_renderer.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = args.run_dir / "metrics.jsonl"

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(200, max(5, total_steps // 20))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            lr = args.lr * float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        global_net.train()
        lut_renderer.train()
        tr_tot = tr_awb = tr_noise = tr_ren = 0.0
        n_tr = 0

        for batch in train_loader:
            lr = set_lr(global_step)
            img_g = batch["img_global"].to(device, non_blocking=True)
            noise_c = batch["noise_crop"].to(device, non_blocking=True)
            hint = batch["gain_hint"].to(device, non_blocking=True)
            lin_srgb = batch["lin_srgb_in"].to(device, non_blocking=True)
            targ_srgb = batch["target_srgb"].to(device, non_blocking=True)
            awb_gt = batch["awb_log_gt"].to(device, non_blocking=True)
            noise_gt = batch["noise_log_gt"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                awb_p, noise_p, exp_p, lut_w = global_net(img_g, noise_c, hint)
                # Run 3D LUT grid_sample in float32 (contrast=0 when matching already-curved DIV2K sRGB)
                pred_srgb = lut_renderer(lin_srgb.float(), exp_p.float(), lut_w.float(), contrast=0.0)
                lut_reg = lut_renderer.regularization_loss()
                loss, parts = criterion(awb_p.float(), awb_gt, noise_p.float(), noise_gt, pred_srgb, targ_srgb, lut_reg)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            tr_tot += parts["total"]
            tr_awb += parts["awb_deg"]
            tr_noise += parts["noise_log_l1"]
            tr_ren += parts["render_l1"]
            n_tr += 1
            global_step += 1

        # Validation
        global_net.eval()
        lut_renderer.eval()
        va_tot = va_awb = va_noise = va_ren = va_psnr = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                img_g = batch["img_global"].to(device, non_blocking=True)
                noise_c = batch["noise_crop"].to(device, non_blocking=True)
                hint = batch["gain_hint"].to(device, non_blocking=True)
                lin_srgb = batch["lin_srgb_in"].to(device, non_blocking=True)
                targ_srgb = batch["target_srgb"].to(device, non_blocking=True)
                awb_gt = batch["awb_log_gt"].to(device, non_blocking=True)
                noise_gt = batch["noise_log_gt"].to(device, non_blocking=True)

                awb_p, noise_p, exp_p, lut_w = global_net(img_g, noise_c, hint)
                pred_srgb = lut_renderer(lin_srgb, exp_p, lut_w, contrast=0.0)
                lut_reg = lut_renderer.regularization_loss()
                _, parts = criterion(awb_p, awb_gt, noise_p, noise_gt, pred_srgb, targ_srgb, lut_reg)
                va_tot += parts["total"]
                va_awb += parts["awb_deg"]
                va_noise += parts["noise_log_l1"]
                va_ren += parts["render_l1"]
                va_psnr += compute_psnr(pred_srgb, targ_srgb, max_val=1.0)
                n_va += 1

        va_tot /= max(n_va, 1)
        va_awb /= max(n_va, 1)
        va_noise /= max(n_va, 1)
        va_ren /= max(n_va, 1)
        va_psnr /= max(n_va, 1)
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": tr_tot / max(n_tr, 1),
            "val_loss": va_tot,
            "val_awb_deg": va_awb,
            "val_noise_log_l1": va_noise,
            "val_render_l1": va_ren,
            "val_render_psnr": va_psnr,
            "sec": round(dt, 1),
        }
        with metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"val_loss={va_tot:.4f} awb={va_awb:.2f}deg noise_logL1={va_noise:.3f} "
            f"render_psnr={va_psnr:.2f}dB lr={lr:.2e} ({dt:.1f}s)",
            flush=True,
        )

        ckpt = {
            "epoch": epoch,
            "num_lut_bases": args.num_lut_bases,
            "lut_dim": args.lut_dim,
            "width": args.width,
            "global_net": global_net.state_dict(),
            "lut_renderer": lut_renderer.state_dict(),
            "val_loss": va_tot,
            "val_awb_deg": va_awb,
            "val_noise_log_l1": va_noise,
        }
        torch.save(ckpt, args.run_dir / "last.pt")
        if va_tot < best_val_loss:
            best_val_loss = va_tot
            torch.save(ckpt, args.run_dir / "best.pt")

        if (
            args.stage3_ckpt is not None
            and args.stage3_ckpt.is_file()
            and args.eval_sessions is not None
            and (epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs)
        ):
            evaluate_full_isp_vs_oem(
                global_net,
                lut_renderer,
                args.stage3_ckpt,
                args.eval_sessions,
                args.run_dir / "real_phone_vs_oem",
                epoch=epoch,
                device=device,
            )

    print(f"Stage 1 training complete. Best val loss: {best_val_loss:.4f} -> {args.run_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
