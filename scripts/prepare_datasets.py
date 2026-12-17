#!/usr/bin/env python3
"""Download and preprocess clean linear RGB/HDR training & validation images for AnyISP.

Sources (all public, zero login):
  1. Poly Haven CC0 2K Linear EXR HDRIs (true linear float HDR with >1.0 highlights)
  2. MIT-Adobe FiveK DSLR DNGs (real-world base-ISO RAWs, decoded via rawpy half_size=True
     for zero demosaic artifacts and 4x lower noise)
  3. Procedural linear anti-aliasing & resolution targets (Siemens stars, chirp zone plates,
     slanted edges, fine color grids -> eliminates demosaic moire & zippering)

Outputs tightly organized float16 .npy linear sRGB images + manifest.json under `data/clean_linear/`.

Example (via uv):
    uv run --python 3.12 --with numpy --with scipy --with pillow --with rawpy --with imageio --with OpenEXR --with tqdm \
        python scripts/prepare_datasets.py --polyhaven-count 120 --fivek-count 150 --synthetic-count 80
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


USER_AGENT = "AnyISP-DatasetPrep/0.1 (https://github.com/phhusson)"


def http_get_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_download_file(url: str, dest: Path, timeout: int = 90) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        print(f"  [warn] download failed {url}: {e}", file=sys.stderr)
        return False


def resize_linear_rgb(img: np.ndarray, max_long_edge: int) -> np.ndarray:
    """Area-friendly downscale of linear float32 [H, W, 3] keeping even dimensions."""
    from scipy.ndimage import zoom

    h, w, _ = img.shape
    long_edge = max(h, w)
    if long_edge <= max_long_edge:
        return img[: (h // 2) * 2, : (w // 2) * 2, :].astype(np.float32)

    scale = max_long_edge / float(long_edge)
    nh = max(64, (int(round(h * scale)) // 2) * 2)
    nw = max(64, (int(round(w * scale)) // 2) * 2)
    out = np.empty((nh, nw, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = zoom(img[..., c], (nh / h, nw / w), order=1, mode="nearest")
    return np.maximum(out, 0.0)


def read_exr_linear_rgb(path: Path) -> np.ndarray:
    """Read a linear float32 RGB OpenEXR image via OpenEXR or imageio."""
    try:
        import OpenEXR
        import Imath

        exr = OpenEXR.InputFile(str(path))
        dw = exr.header()["dataWindow"]
        w = dw.max.x - dw.min.x + 1
        h = dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        r = np.frombuffer(exr.channel("R", pt), dtype=np.float32).reshape(h, w)
        g = np.frombuffer(exr.channel("G", pt), dtype=np.float32).reshape(h, w)
        b = np.frombuffer(exr.channel("B", pt), dtype=np.float32).reshape(h, w)
        return np.stack([r, g, b], axis=-1)
    except Exception:
        import imageio.v3 as iio

        arr = np.asarray(iio.imread(path), dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        return arr[..., :3]


def prepare_polyhaven(
    out_dir: Path,
    cache_dir: Path,
    count: int,
    max_long_edge: int,
    workers: int,
    keep_raw: bool,
    seed: int,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    print(f"[PolyHaven] Fetching CC0 HDRI asset list (target={count})...")
    assets = json.loads(http_get_bytes("https://api.polyhaven.com/assets?t=hdris").decode("utf-8"))
    slugs = sorted(assets.keys())
    rng = random.Random(seed)
    rng.shuffle(slugs)
    selected = slugs[: count + 20]  # slight buffer in case any individual asset fails

    ph_out = out_dir / "polyhaven"
    ph_out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    def _process_one(slug: str) -> dict[str, Any] | None:
        npy_path = ph_out / f"ph_{slug}.npy"
        if npy_path.is_file():
            arr = np.load(npy_path, mmap_mode="r")
            return {"path": str(npy_path.relative_to(out_dir)), "source": "polyhaven", "shape": list(arr.shape)}

        exr_url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/{slug}_2k.exr"
        exr_cache = cache_dir / "polyhaven" / f"{slug}_2k.exr"
        if not exr_cache.is_file():
            if not http_download_file(exr_url, exr_cache):
                return None

        try:
            img = read_exr_linear_rgb(exr_cache)
            img = np.nan_to_num(img, nan=0.0, posinf=16.0, neginf=0.0)
            img = np.maximum(img, 0.0)
            h, w, _ = img.shape
            # Crop equatorial band (avoids polar equirectangular stretching)
            y0, y1 = int(h * 0.16), int(h * 0.84)
            img = img[y0:y1, :, :]
            # Normalize median luminance to 0.18 (middle gray) while preserving HDR highlights up to 8.0
            lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
            pos = lum[lum > 1e-5]
            med = float(np.median(pos)) if pos.size > 100 else 0.18
            scale = 0.18 / max(med, 1e-5)
            img = np.clip(img * scale, 0.0, 8.0)
            img = resize_linear_rgb(img, max_long_edge=max_long_edge)
            np.save(npy_path, img.astype(np.float16))
            return {"path": str(npy_path.relative_to(out_dir)), "source": "polyhaven", "shape": list(img.shape)}
        except Exception as e:
            print(f"  [warn] EXR decode failed for {slug}: {e}", file=sys.stderr)
            return None
        finally:
            if not keep_raw and exr_cache.exists():
                exr_cache.unlink()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, slug) for slug in selected]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            if rec is not None:
                records.append(rec)
                if len(records) % 20 == 0 or len(records) == count:
                    print(f"  [PolyHaven] {len(records)}/{count} ready")
                if len(records) >= count:
                    break

    return records[:count]


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Exact inverse sRGB EOTF (gamma decoding) mapping sRGB [0, 1] -> Linear light [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def prepare_div2k(
    out_dir: Path,
    cache_dir: Path,
    count: int,
    max_long_edge: int,
    workers: int,
    keep_raw: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Download DIV2K HR (800 ultra-sharp 2K real-world photos) and linearize via inverse sRGB EOTF."""
    if count <= 0:
        return []
    import zipfile
    from PIL import Image

    div_out = out_dir / "div2k"
    div_out.mkdir(parents=True, exist_ok=True)

    existing = sorted(div_out.glob("div2k_*.npy"))
    if len(existing) >= count:
        records = []
        for p in existing[:count]:
            arr = np.load(p, mmap_mode="r")
            records.append({"path": str(p.relative_to(out_dir)), "source": "div2k", "shape": list(arr.shape)})
        print(f"[DIV2K] Reusing {len(records)} cached preprocessed images.")
        return records

    zip_url = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
    zip_path = cache_dir / "div2k" / "DIV2K_train_HR.zip"
    if not zip_path.is_file():
        print(f"[DIV2K] Downloading {zip_url} (~3.5 GB)...")
        if not http_download_file(zip_url, zip_path, timeout=300):
            return []

    extract_dir = cache_dir / "div2k" / "extracted"
    if not extract_dir.exists() or not any(extract_dir.rglob("*.png")):
        print("[DIV2K] Extracting PNGs...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    pngs = sorted(extract_dir.rglob("*.png"))
    rng = random.Random(seed)
    rng.shuffle(pngs)
    selected = pngs[:count]
    print(f"[DIV2K] Linearizing & downscaling {len(selected)} images (max_long_edge={max_long_edge})...")

    records: list[dict[str, Any]] = []

    def _proc(png_path: Path) -> dict[str, Any] | None:
        npy_path = div_out / f"div2k_{png_path.stem}.npy"
        if npy_path.is_file():
            arr = np.load(npy_path, mmap_mode="r")
            return {"path": str(npy_path.relative_to(out_dir)), "source": "div2k", "shape": list(arr.shape)}
        try:
            with Image.open(png_path) as im:
                im = im.convert("RGB")
                w, h = im.size
                long_e = max(w, h)
                if long_e > max_long_edge:
                    scale = max_long_edge / float(long_e)
                    nw = max(64, (int(round(w * scale)) // 2) * 2)
                    nh = max(64, (int(round(h * scale)) // 2) * 2)
                    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                else:
                    im = im.crop((0, 0, (w // 2) * 2, (h // 2) * 2))
                srgb = np.asarray(im, dtype=np.float32) / 255.0
            lin = srgb_to_linear(srgb)
            np.save(npy_path, lin.astype(np.float16))
            return {"path": str(npy_path.relative_to(out_dir)), "source": "div2k", "shape": list(lin.shape)}
        except Exception as e:
            print(f"  [warn] DIV2K decode failed for {png_path.name}: {e}", file=sys.stderr)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, rec in enumerate(ex.map(_proc, selected), 1):
            if rec is not None:
                records.append(rec)
            if idx % 100 == 0 or idx == len(selected):
                print(f"  [DIV2K] {len(records)}/{len(selected)} ready")

    if not keep_raw:
        import shutil
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        if zip_path.exists():
            zip_path.unlink()

    return records


def prepare_fivek(
    out_dir: Path,
    cache_dir: Path,
    count: int,
    max_long_edge: int,
    workers: int,
    keep_raw: bool,
    seed: int,
    fivek_list: Path | None = None,
) -> list[dict[str, Any]]:
    if count <= 0 or fivek_list is None or not fivek_list.is_file():
        return []
    import rawpy

    print(f"[FiveK] Reading filename list from {fivek_list} (target={count})...")
    names = [
        line.strip()
        for line in fivek_list.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    names = sorted(set(names))
    if not names:
        print("  [warn] No FiveK filenames found; skipping FiveK.", file=sys.stderr)
        return []

    rng = random.Random(seed)
    rng.shuffle(names)
    selected = names[: count + 30]

    fk_out = out_dir / "fivek"
    fk_out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    def _process_one(stem: str) -> dict[str, Any] | None:
        clean_stem = stem.replace(".dng", "").replace(".DNG", "")
        npy_path = fk_out / f"fk_{clean_stem}.npy"
        if npy_path.is_file():
            arr = np.load(npy_path, mmap_mode="r")
            return {"path": str(npy_path.relative_to(out_dir)), "source": "fivek", "shape": list(arr.shape)}

        dng_url = f"https://data.csail.mit.edu/graphics/fivek/img/dng/{clean_stem}.dng"
        dng_cache = cache_dir / "fivek" / f"{clean_stem}.dng"
        if not dng_cache.is_file():
            if not http_download_file(dng_url, dng_cache):
                return None

        try:
            with rawpy.imread(str(dng_cache)) as raw:
                # half_size=True combines each 2x2 Bayer quad directly -> zero demosaic artifacts & 4x cleaner!
                rgb16 = raw.postprocess(
                    half_size=True,
                    use_camera_wb=True,
                    no_auto_bright=True,
                    gamma=(1, 1),
                    output_bps=16,
                    output_color=rawpy.ColorSpace.sRGB,
                    highlight_mode=rawpy.HighlightMode.Clip,
                )
            img = rgb16.astype(np.float32) / 65535.0
            # Filter out severely underexposed/corrupted frames
            p99 = float(np.percentile(img, 99.0))
            if p99 < 0.05:
                return None
            # Normalize bright percentile cleanly into ~[0, 1] linear range
            if p99 < 0.75:
                img = img * (0.85 / p99)
            img = np.clip(img, 0.0, 2.0)
            img = resize_linear_rgb(img, max_long_edge=max_long_edge)
            np.save(npy_path, img.astype(np.float16))
            return {"path": str(npy_path.relative_to(out_dir)), "source": "fivek", "shape": list(img.shape)}
        except Exception as e:
            print(f"  [warn] DNG decode failed for {clean_stem}: {e}", file=sys.stderr)
            return None
        finally:
            if not keep_raw and dng_cache.exists():
                dng_cache.unlink()

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, name) for name in selected]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            if rec is not None:
                records.append(rec)
                if len(records) % 20 == 0 or len(records) == count:
                    print(f"  [FiveK] {len(records)}/{count} ready")
                if len(records) >= count:
                    break

    return records[:count]


def prepare_synthetic_aliasing(out_dir: Path, count: int, size: int = 512, seed: int = 42) -> list[dict[str, Any]]:
    """Generate mathematically noise-free linear anti-aliasing & demosaic stress targets."""
    if count <= 0:
        return []
    print(f"[Synthetic] Generating {count} linear anti-aliasing / HDR stress targets ({size}x{size})...")
    syn_out = out_dir / "synthetic"
    syn_out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    records: list[dict[str, Any]] = []

    for i in range(count):
        npy_path = syn_out / f"syn_{i:04d}.npy"
        kind = i % 5
        if kind == 0:
            # Radial chirp zone plate (classic demosaic moire killer)
            freq = float(rng.uniform(35.0, 95.0))
            cx, cy = float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            pat = 0.5 + 0.45 * np.cos(math.pi * freq * r2)
            tint = rng.uniform(0.3, 1.0, size=3).astype(np.float32)
            bg = rng.uniform(0.02, 0.25, size=3).astype(np.float32)
            img = bg[None, None, :] + pat[..., None] * tint[None, None, :]
        elif kind == 1:
            # Siemens star (tests sharp angular frequency rolloff & zippering)
            spokes = int(rng.integers(24, 72))
            theta = np.arctan2(yy, xx)
            pat = 0.5 + 0.5 * np.tanh(4.0 * np.sin(spokes * theta))
            c1 = rng.uniform(0.02, 0.2, size=3).astype(np.float32)
            c2 = rng.uniform(0.4, 1.3, size=3).astype(np.float32)
            img = c1[None, None, :] * (1.0 - pat[..., None]) + c2[None, None, :] * pat[..., None]
        elif kind == 2:
            # Rotated fine parallel gratings & checkerboard weave
            ang = float(rng.uniform(0.0, math.pi))
            u = xx * math.cos(ang) + yy * math.sin(ang)
            v = -xx * math.sin(ang) + yy * math.cos(ang)
            fu = float(rng.uniform(25.0, 90.0))
            fv = float(rng.uniform(15.0, 70.0))
            pat = 0.5 + 0.5 * np.sin(math.pi * fu * u) * np.cos(math.pi * fv * v)
            c1 = rng.uniform(0.03, 0.3, size=3).astype(np.float32)
            c2 = rng.uniform(0.4, 1.1, size=3).astype(np.float32)
            img = c1[None, None, :] * (1.0 - pat[..., None]) + c2[None, None, :] * pat[..., None]
        elif kind == 3:
            # Crisp colored rectangles + HDR bright spots (tests sharp chroma edges + highlight recovery)
            img = np.full((size, size, 3), rng.uniform(0.03, 0.15, size=3), dtype=np.float32)
            for _ in range(int(rng.integers(12, 30))):
                x0 = int(rng.integers(0, size - 16))
                y0 = int(rng.integers(0, size - 16))
                rw = int(rng.integers(8, size // 3))
                rh = int(rng.integers(8, size // 3))
                color = rng.uniform(0.05, 1.0, size=3).astype(np.float32)
                if rng.random() < 0.25:
                    color *= float(rng.uniform(1.5, 4.0))  # HDR specular/light highlight
                img[y0 : min(size, y0 + rh), x0 : min(size, x0 + rw)] = color
        else:
            # Smooth color ramp + fine 1-2px high-contrast lines (text/wireframe analog)
            img = np.stack(
                [
                    0.05 + 0.6 * (0.5 + 0.5 * xx),
                    0.05 + 0.6 * (0.5 + 0.5 * yy),
                    0.05 + 0.5 * (0.5 - 0.5 * xx),
                ],
                axis=-1,
            ).astype(np.float32)
            for _ in range(int(rng.integers(20, 45))):
                if rng.random() < 0.5:
                    y0 = int(rng.integers(0, size - 2))
                    thick = int(rng.integers(1, 3))
                    img[y0 : y0 + thick, :] = rng.uniform(0.0, 1.6, size=3).astype(np.float32)
                else:
                    x0 = int(rng.integers(0, size - 2))
                    thick = int(rng.integers(1, 3))
                    img[:, x0 : x0 + thick] = rng.uniform(0.0, 1.6, size=3).astype(np.float32)

        img = np.clip(img, 0.0, 6.0).astype(np.float16)
        np.save(npy_path, img)
        records.append({"path": str(npy_path.relative_to(out_dir)), "source": "synthetic", "shape": list(img.shape)})

    return records


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare clean linear RGB/HDR datasets for AnyISP.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/clean_linear"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/raw_cache"))
    ap.add_argument("--polyhaven-count", type=int, default=200, help="Number of Poly Haven CC0 2K EXRs")
    ap.add_argument("--div2k-count", type=int, default=400, help="Number of DIV2K HR 2K real-world photos")
    ap.add_argument("--fivek-count", type=int, default=0, help="Number of MIT-Adobe FiveK DSLR DNGs (needs --fivek-list)")
    ap.add_argument("--fivek-list", type=Path, default=None, help="Path to local filesAdobe.txt / filesAdobeMIT.txt")
    ap.add_argument("--synthetic-count", type=int, default=100, help="Number of procedural aliasing targets")
    ap.add_argument("--max-long-edge", type=int, default=1280, help="Resize long edge to keep disk/IO fast")
    ap.add_argument("--val-fraction", type=float, default=0.10, help="Fraction held out for validation")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep-raw", action="store_true", help="Keep downloaded raw EXR/DNG archives")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []

    all_records.extend(
        prepare_polyhaven(
            args.out_dir, args.cache_dir, args.polyhaven_count, args.max_long_edge, args.workers, args.keep_raw, args.seed
        )
    )
    all_records.extend(
        prepare_div2k(
            args.out_dir, args.cache_dir, args.div2k_count, args.max_long_edge, args.workers, args.keep_raw, args.seed + 3
        )
    )
    all_records.extend(
        prepare_fivek(
            args.out_dir,
            args.cache_dir,
            args.fivek_count,
            args.max_long_edge,
            args.workers,
            args.keep_raw,
            args.seed + 1,
            fivek_list=args.fivek_list,
        )
    )
    all_records.extend(
        prepare_synthetic_aliasing(args.out_dir, args.synthetic_count, size=512, seed=args.seed + 2)
    )

    if not all_records:
        print("ERROR: No dataset items were prepared.", file=sys.stderr)
        return 1

    # Stratified train/val split per source
    rng = random.Random(args.seed)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for rec in all_records:
        by_src.setdefault(rec["source"], []).append(rec)

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    for src, items in sorted(by_src.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * args.val_fraction))) if len(items) >= 5 else 0
        val_items.extend(items[:n_val])
        train_items.extend(items[n_val:])

    manifest = {
        "schema_version": 1,
        "counts": {
            "total": len(all_records),
            "train": len(train_items),
            "val": len(val_items),
            "by_source": {k: len(v) for k, v in sorted(by_src.items())},
        },
        "train": train_items,
        "val": val_items,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"Prepared dataset manifest -> {manifest_path}")
    print(f"Counts: {manifest['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
