# AnyISP

**A public, device-agnostic, modular Neural ISP for heterogeneous mobile & embedded CMOS sensors.**

Built with TrebleDroid / custom ROMs / `libcamera` in mind—where proprietary OEM camera tuning blobs are unavailable or locked down—**AnyISP** turns single-frame 16-bit unpacked Bayer RAW (`RGGB`, `GRBG`, `GBRG`, `BGGR`) into natural, DSLR-style sRGB photos across arbitrary unseen phones using one shared neural model and an optional ~3-minute no-lab calibration.

> **License:** Apache-2.0 · **Design Spec:** [DESIGN.md](DESIGN.md) · **Capture App:** [android-capture-kit/README.md](android-capture-kit/README.md) · **GLES 3.0 Viewfinder:** [android-viewfinder/README.md](android-viewfinder/README.md)

---

## Key Features

- **Device-Agnostic by Construction:** Trained purely on clean linear RGB/HDR data (DIV2K + Poly Haven CC0 EXRs + procedural aliasing charts) passed through an on-the-fly **randomized CMOS physics simulator** (random CCMs, Planckian + off-Planckian LED illuminants, shot/heavy-tailed-read/row-banding noise, pedestal & zero-clamped HALs, highlight clipping, metadata dropout)—**zero real phone photos in training**.
- **Strict Physics vs. Semantics Split:** Deterministic sensor physics (`Stage 0` + `device_profile.json`) are decoupled from the shared neural weights:
  - **Tier 0 (Zero Calibration):** Uses only driver CFA, bit depth, and static black level.
  - **Tier 1 (~3 min, No Special Gear):** Dark-frame gain sweep (black level, hot pixels, read noise & row banding) + uniform white flat-field (4-channel LSC fixing vignetting & corner chroma shading) + gray/white reference patch.
  - **Tier 2 (Optional):** Dual-illuminant `(CCT, Duv)`-interpolated 3×3 CCM (auto-imported from valid DNG `ForwardMatrix1/2`, with automatic rejection of stubbed vendor HAL matrices!).
- **Modular 4-Stage Pipeline (ONNX-Ready & Seam-Free):**
  - **`Stage 0` (Deterministic Normalization):** CFA → `RGGB` shift, black-level subtraction, pre-WB saturation mask, hot-pixel cleanup, 4-channel `13×17` LSC gain grid.
  - **`Stage 1` (`global_isp.onnx`, 6.6 MB, ~6 ms CPU):** Dual-branch global network—full-scene `256×256` encoder predicts **Auto White Balance**, **Auto-Exposure**, and a ready-to-upload **`17×17×17` 3D LUT**; native-resolution 4-quadrant `128×128` high-pass branch predicts **blind shot & read noise** $(\sigma_s, \sigma_r)$ without trusting ISO metadata.
  - **`Stage 3` (`local_isp.onnx`, tiled with Hann overlap):** Norm-free, ONNX-safe `NAFBlockLite` U-Net taking WB-scaled `RGGB` + noise map $\sigma(y)$ + 4-channel pre-WB saturation mask → clean, demosaiced, denoised, highlight-reconstructed **Linear Camera RGB** (eliminates magenta highlight blowouts, Bayer zippering, and high-ISO chroma confetti).
  - **`Stage 4` (Modular Color & Rendering):** Illuminant-interpolated 3×3 CCM + DSLR filmic S-curve + `Adaptive3DLUT` + sRGB OETF, with runtime controls (`--denoise-strength`, `--exposure-bias`, `--contrast`, `--lut-strength`, manual WB/CCM overrides).
- **Viewfinder-Compatible Architecture:** `global_isp.onnx` outputs explicit AWB gains and a `17×17×17` `GL_TEXTURE_3D`-ready LUT so a low-end 30 fps GLES 3.0 viewfinder shader (even on `msm8909` / Adreno 304) can share the exact same look and `device_profile.json` as full Neural ISP still capture.

---

## Measured Benchmarks

### Model Quality & ONNX Runtime (Verified Parity via `onnx.checker` & `onnxruntime`)

| Variant | Validation Quality (Unseen Virtual Sensors) | ONNX File | Size (FP32) | Max Parity Err | CPU Latency (ORT) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Stage 1 Global HQ** (`width=48`, 7 LUTs) | **2.78°** AWB · **0.265** noise log-L1 · **26.65 dB** render | `global_isp.onnx` | `6.64 MB` | `4.77e-07` | `~6 ms` / image |
| **Stage 3 Local HQ** (`large`, 9.98M) | **29.75 dB** sRGB / **29.97 dB** linear (`512×512` tile-matched) | `local_isp.onnx` (HQ) | `38.62 MB` | `3.34e-06` | `408 ms` / `512²` RGB tile |
| **Stage 3 Local Mobile** (`small`, 1.69M) | **27.37 dB** sRGB | `local_isp.onnx` (Mobile) | `6.79 MB` | `2.15e-06` | `71 ms` / `512²` RGB tile |

### Zero-Shot Real-Device Evaluation Across 8 Diverse Android Phones (All 4 Bayer Patterns)

Zero real phone images were used during training. All shots evaluated with **100% blind neural AWB & blind noise estimation** (no OEM AWB/ISO metadata passed to the model):

| Device | Resolution | CFA | HAL Pedestal | Calibration Tier | LSC Uniformity (`p05/p95`) | Blind AWB vs. OEM (Calibrated) | Full-Res GPU Time (RTX 3090, HQ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **ASUS Zenfone 9** (`AI2202`) | `4096×3072` | `RGGB` | `BL=64` | Tier 1 | `0.270 → 0.880` | `2.92°` | `1.69 s` |
| **Essential PH-1** (`mata`) | `4208×3120` | `RGGB` | `BL=64` | Tier 1 | `0.278 → 0.840` | `2.27°` | `1.84 s` |
| **Google Pixel 5** (`redfin`) | `4032×3024` | `BGGR` | `BL=64` | Tier 1 | `0.372 → 0.866` | `2.57°` | `1.67 s` |
| **Motorola Razr** (`olson`) | `4656×3496` | `RGGB` | `BL=64` | Tier 1 | `0.389 → 0.896` | `5.05°` | `2.29 s` |
| **OnePlus 6** (`A6003`) | `4656×3496` | `RGGB` | `BL=64` | Tier 1 | `0.330 → 0.851` | `6.63°` | `2.30 s` |
| **Samsung Galaxy A71** (`SM-A715F`) | `4624×3468` | `GRBG` | `BL=64` | Tier 1 | `0.309 → 0.864` | `6.52°` | `2.29 s` |
| **Samsung Galaxy S22** (`SM-S901B`) | `4080×3060` | `GBRG` | `BL=0` (clamped) | Tier 2 | `0.696 → 0.910` | `4.27°` | `1.70 s` |
| **Samsung Galaxy S24** (`s5e9945`) | `4080×3060` | `GBRG` | `BL=0` (clamped) | Tier 2 | `0.622 → 0.913` | `4.12°` | `1.70 s` |
| **Overall (40 real shots)** | **12–16 MP** | **All 4** | **Both modes** | — | **~2.5× flatter** | **`4.30°`** | **`~1.9 s`** |

---

## Quickstart

### 1. Capture RAW16 + Calibration Data on an Android Phone
Build and install the bundled guided Camera2 capture app ([android-capture-kit/README.md](android-capture-kit/README.md)):
```bash
cd android-capture-kit && gradle assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```
Walk through the built-in checklist (~3 minutes: automatic dark gain sweep, white flat-field, draggable gray-area ROI, and test scenes), then pull & verify:
```bash
./scripts/pull_captures.sh ./sessions
python3 scripts/inspect_capture.py ./sessions --previews
```

### 2. Calibrate a Device Profile (`device_profile.json`)
```bash
python3 scripts/calibrate.py sessions/<device_session_dir> --render-diagnostics
```
Generates `device_profile.json` (black level, zero-clamp flag, hot pixels, `13×17` 4-channel LSC grid, neutral WB anchor, read/banding noise curve, and sanity-checked DNG CCMs).

### 3. Run Full End-to-End Inference (`RAW16 → sRGB`)
```bash
uv run --python 3.12 \
  --with torch --with numpy --with scipy --with pillow \
  python scripts/infer_full.py \
  --stage1-ckpt runs/hq_8h/stage1_global_hq/best.pt \
  --stage3-ckpt runs/hq_8h/stage3_large_512_polish/best.pt \
  --sessions sessions/ \
  --out-dir runs/full_isp_renders \
  --compare-oem
```
*(Useful flags: `--denoise-strength 1.0`, `--exposure-bias 0.0`, `--contrast 1.0`, `--lut-strength 1.0`, `--tier0`.)*

### 4. Train From Scratch (Single Local GPU, e.g. RTX 3090)
Run the full resumable 8-hour HQ + Mobile pipeline (downloads public Poly Haven CC0 EXRs + DIV2K HR, trains Stage 3 HQ, tile-matched `512×512` polish, Stage 1 HQ, Stage 3 Mobile, exports verified ONNX, and benchmarks all sessions):
```bash
./run.sh
```
Or run individual stages directly via `scripts/prepare_datasets.py`, `scripts/train.py`, `scripts/train_stage1.py`, `scripts/export_onnx.py`, and `scripts/benchmark_devices.py`.

### 5. Export to Single-File ONNX
```bash
uv run --python 3.12 \
  --with torch --with onnx --with onnxruntime --with onnxscript --with numpy \
  python scripts/export_onnx.py \
  --stage1-ckpt runs/hq_8h/stage1_global_hq/best.pt \
  --stage3-ckpt runs/hq_8h/stage3_large_512_polish/best.pt \
  --out-dir exports/onnx_hq
```

---

## Repository Layout

```text
anyisp/
├── README.md                 # Project overview, benchmarks & quickstart
├── DESIGN.md                 # Full technical architecture & color-science spec
├── LICENSE                   # Apache-2.0
├── pyproject.toml            # Python package metadata
├── run.sh                    # Resumable 8-hour RTX 3090 HQ + Mobile training pipeline
├── android-capture-kit/      # Guided Android Camera2 RAW16 + metadata capture app
├── android-viewfinder/       # Real-time GLES 3.0 RAW viewfinder (Adreno 304 / MSM8909 safe)
├── src/anyisp/
│   ├── io/                   # Stage 0 Bayer canonicalization, LSC, hot pixels, session loader
│   ├── calibration/          # DeviceProfile schema, Tier 1/2 fitting, DNG ForwardMatrix/CCM math
│   ├── simulator/            # Randomized CMOS physics forward simulator + real camera bank
│   ├── models/               # Stage 1 GlobalContextNet, Stage 3 LocalCoreNet, Stage 4 Adaptive3DLUT
│   ├── losses/               # Dual-domain (linear + mu-law + grad + FFT) & AWB/noise/render losses
│   ├── data/                 # On-the-fly PyTorch datasets for Stage 1 & Stage 3
│   └── pipeline/             # Hann-feathered tiled inference & end-to-end AnyISPPipeline
├── scripts/                  # CLI tools (prepare_datasets, calibrate, train, infer, export_onnx, benchmark)
└── tests/                    # Pytest unit test suite
```

## Running Tests

```bash
pytest -v tests
```
