#!/usr/bin/env python3
"""Export AnyISP Stage 1 (`global_isp.onnx`) and Stage 3 (`local_isp.onnx`) to ONNX & verify parity.

`global_isp.onnx` outputs the combined per-image 17x17x17 3D LUT directly alongside AWB, blind noise,
and exposure so downstream mobile runtimes (Vulkan/NCNN/LiteRT/ORT) and future MSM8909 GLES 3.0
viewfinder shaders can upload the 3D LUT directly as a GL_TEXTURE_3D with zero extra math!

Example:
    uv run --python 3.12 --with torch --with onnx --with onnxruntime --with numpy \\
        python scripts/export_onnx.py \\
        --stage1-ckpt runs/stage1_global/best.pt \\
        --stage3-ckpt runs/stage3_base/best.pt \\
        --out-dir exports/onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyisp.models import Adaptive3DLUT, GlobalContextNet, build_local_core


class GlobalISPExportWrapper(nn.Module):
    """Wraps Stage 1 GlobalContextNet + Stage 4 3D LUT basis combination into one clean ONNX graph."""

    def __init__(self, global_net: GlobalContextNet, lut_renderer: Adaptive3DLUT) -> None:
        super().__init__()
        self.global_net = global_net
        self.lut_renderer = lut_renderer

    def forward(
        self,
        img_global: torch.Tensor,
        noise_crop: torch.Tensor,
        gain_hint: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        awb_log, noise_log, exp_log2, lut_w = self.global_net(img_global, noise_crop, gain_hint)
        lut_3d = self.lut_renderer.combine_lut(lut_w, lut_strength=1.0)  # [B, 3, 17, 17, 17]
        return awb_log, noise_log, exp_log2, lut_3d


def verify_onnx_parity(onnx_path: Path, torch_inputs: tuple[torch.Tensor, ...], torch_outputs: tuple[torch.Tensor, ...]) -> None:
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    feed = {name: t.detach().cpu().numpy() for name, t in zip(in_names, torch_inputs)}
    ort_outs = sess.run(None, feed)

    max_err = 0.0
    for idx, (pt_out, ort_out) in enumerate(zip(torch_outputs, ort_outs)):
        diff = float(np.max(np.abs(pt_out.detach().cpu().numpy() - ort_out)))
        max_err = max(max_err, diff)
        assert diff < 5e-4, f"{onnx_path.name} output[{idx}] parity mismatch: max_abs_err={diff}"
    print(f"  [OK] {onnx_path.name} verified with onnx.checker & onnxruntime (max_abs_err={max_err:.2e})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export AnyISP models to static-shape ONNX and verify parity.")
    ap.add_argument("--stage1-ckpt", type=Path, default=None)
    ap.add_argument("--stage3-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("exports/onnx"))
    ap.add_argument("--tile-size", type=int, default=256, help="Fixed RGGB tile height/width for local_isp.onnx")
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exported_any = False

    if args.stage1_ckpt is not None:
        ck1 = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
        gnet = GlobalContextNet(
            num_lut_bases=int(ck1.get("num_lut_bases", 5)),
            width=int(ck1.get("width", 32)),
        ).eval()
        gnet.load_state_dict(ck1["global_net"])
        lut = Adaptive3DLUT(
            num_bases=int(ck1.get("num_lut_bases", 5)),
            lut_dim=int(ck1.get("lut_dim", 17)),
        ).eval()
        lut.load_state_dict(ck1["lut_renderer"])
        wrapper = GlobalISPExportWrapper(gnet, lut).eval()

        img_g = torch.rand(1, 8, 256, 256)
        noise_c = torch.rand(1, 4, 128, 128)
        hint = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            pt_outs = wrapper(img_g, noise_c, hint)

        out_path = args.out_dir / "global_isp.onnx"
        torch.onnx.export(
            wrapper,
            (img_g, noise_c, hint),
            str(out_path),
            opset_version=args.opset,
            input_names=["img_global", "noise_crop", "gain_hint"],
            output_names=["awb_log_gains", "noise_log_params", "exposure_log2", "lut_3d"],
            do_constant_folding=True,
            external_data=False,
        )
        verify_onnx_parity(out_path, (img_g, noise_c, hint), pt_outs)
        print(f"  Size: {out_path.stat().st_size / (1024 * 1024):.2f} MB")
        exported_any = True

    if args.stage3_ckpt is not None:
        ck3 = torch.load(args.stage3_ckpt, map_location="cpu", weights_only=False)
        local_net = build_local_core(ck3.get("preset", "base")).eval()
        local_net.load_state_dict(ck3.get("ema_model", ck3["model"]))

        tile_in = torch.rand(1, 9, args.tile_size, args.tile_size)
        with torch.no_grad():
            pt_out = local_net(tile_in)

        out_path = args.out_dir / "local_isp.onnx"
        torch.onnx.export(
            local_net,
            (tile_in,),
            str(out_path),
            opset_version=args.opset,
            input_names=["rggb_noise_sat"],
            output_names=["linear_cam_rgb"],
            do_constant_folding=True,
            external_data=False,
        )
        verify_onnx_parity(out_path, (tile_in,), (pt_out,))
        print(f"  Size: {out_path.stat().st_size / (1024 * 1024):.2f} MB")
        exported_any = True

    if not exported_any:
        print("Provide --stage1-ckpt and/or --stage3-ckpt to export.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
