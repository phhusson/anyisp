# AnyISP — Device-Agnostic Neural ISP Design Document & Scope

> **Project Name:** `anyisp`  
> **Status:** v1.0 (Scope Locked)  
> **License:** Apache-2.0  
> **Target:** Open-source, modular Neural ISP for heterogeneous mobile/embedded CMOS sensors (TrebleDroid / AOSP GSI / `libcamera` / standalone RAW processing).

---

## 1. Motivation & Goals

Proprietary camera stacks rely on sensor-specific ISP tuning blobs that are rarely available or portable across custom ROMs (TrebleDroid/GSI), mainline Linux phones (`libcamera`), or raw camera captures. Conversely, standard academic Neural ISPs are usually trained end-to-end on a single camera model and fail catastrophically (color shifts, vignetting artifacts, noise banding) when moved to an unseen sensor.

### Primary Goals
1. **Device-Agnostic by Construction:** One shared neural model that produces clean, natural, reliable sRGB photos across arbitrary unknown CMOS sensors without per-device neural retraining.
2. **Low-Friction Calibration:** Works out-of-the-box with zero calibration (Tier 0), improves substantially with a 2-minute no-equipment calibration (Tier 1: dark frame + neutral gray/white photo), and reaches accurate color/noise behavior with optional maintainer calibration (Tier 2).
3. **Modular & Controllable:** Explicit separation of deterministic sensor physics, global scene decisions (AWB, exposure/tone, noise estimate), and local pixel restoration (demosaic, denoise, highlight recovery, detail). Supports manual overrides and clean intermediate linear RGB output.
4. **Exportable & Practical:** Trained in PyTorch and cleanly exportable to **ONNX** (fixed-shape tiled inference, standard ops only, FP16/INT8-friendly) so downstream mobile/Linux runtimes (ONNX Runtime, Vulkan/NCNN, LiteRT, OpenCL) can adopt it easily.
5. **Viewfinder-Ready Architecture:** v1 targets **on-device still capture** (relaxed latency), while sharing calibration and global rendering outputs so a future real-time viewfinder—even on ultra-low-end SoCs like **MSM8909 (Adreno 304 / Cortex-A7)**—can match capture colors and exposure using a trivial GLES 3.0 shader.

### v1 Scope
- **Input:** Single-frame standard Bayer RAW (`RGGB`, `BGGR`, `GRBG`, `GBRG`), delivered as **16-bit unpacked integers** (`uint16`, carrying 10–14 bit sensor data—matching Android `ImageFormat.RAW_SENSOR` / DNG; bit-packed MIPI RAW is out of core scope) + optional untrusted metadata (e.g., driver `analog_gain`, exposure time, optional DNG / `CameraCharacteristics` tags).
- **Tasks:** Black-level & hot-pixel cleanup, optional lens shading correction (LSC), blind/hinted noise estimation, auto white balance (AWB), demosaicing, denoising, highlight recovery, CCT/chromaticity-interpolated color matrixing (CCM), natural DSLR/FiveK-style global + local tone mapping, mild sharpening/CA cleanup, sRGB encoding.
- **Output:** 8-bit/16-bit display-ready sRGB targeting a **natural photographic / DSLR (MIT-Adobe FiveK) look** by default (plus optional tap for denoised, demosaiced linear RGB / DNG).
- **Compute Budget (v1 Still Capture):** ~0.5M–2.5M parameters, tiled execution (~50–100 MB peak RAM for 12 MP), targeting <1–2s on modern mobile GPU/NPU/CPU and fast iteration on a single local **RTX 3090 (24 GB)**.

### Explicit Non-Goals (v1)
- Multi-frame burst alignment/merging (HDR+ / night mode) → deferred to v2.
- Quad-Bayer / Nona-Bayer remosaicing (v1 assumes binned standard Bayer output) → deferred to v2.
- Auto-Focus (AF) and hardware Auto-Exposure (AE) control loops (though Stage 1 exposes luminance statistics usable by an external AE loop).
- Beating a flagship OEM's hand-tuned ISP on one specific sensor.

---

## 2. Core Architectural Principle: Physics vs. Semantics

A key reason end-to-end Neural ISPs fail across devices is that the weights entangle **device-specific sensor physics** (black level, vignetting, spectral response, fixed-pattern noise) with **scene-dependent inverse problems** (demosaicing, denoising, white balance, tone mapping).

We enforce a strict split:

| Concern | Handled By | Device-Specific? |
| :--- | :--- | :--- |
| CFA phase alignment, bit depth, black level, hot pixels | Deterministic preprocessing (`Stage 0`) | Yes (tiny calibration file) |
| Lens Shading Correction (vignetting + corner tint) | Optional 2D radial/grid gain map (`Stage 0`) | Yes (optional) |
| Sensor spectral response (Camera RGB → Linear sRGB) | Explicit CCT/chromaticity-interpolated 3×3 CCM (`Stage 4`, with learned fallback + 3D LUT residual) | Yes (optional) |
| Noise-vs-gain prior & read/row noise floor | Calibration curve + blind estimator (`Stage 1`) | Partially |
| Auto White Balance, global exposure/tone, 3D LUT | Lightweight Global Context Net (`Stage 1`) | No (shared weights) |
| Demosaic, denoise, highlight recovery, local detail | Tiled Local Neural Core (`Stage 3`) | No (shared weights) |

**Why this matters:**
1. Supplying a better CCM or LSC map immediately improves color/corner accuracy with **zero retraining**.
2. Running global decisions (AWB, exposure, tone LUT) once on a downsampled full image eliminates **tile-boundary brightness/color seams** on 12 MP+ captures.
3. A low-end viewfinder (MSM8909) can skip `Stage 3` and replace it with a classic Malvar-He-Cutler / bilinear GLES shader while reusing `Stage 0`, `Stage 1`, and `Stage 4`—keeping viewfinder and still capture visually consistent.

---

## 3. Pipeline Architecture

```text
RAW Bayer (H×W, uint16 carrying 10–14 bit) + Optional Metadata (analog_gain, CFA, DNG tags) + Device Profile
 │
 ▼ [Stage 0: Deterministic Sensor Normalization — CPU / Compute Shader]
   • Load uint16 Bayer (raw binary or DNG) → float32
   • Standardize CFA to RGGB via 0–1 px crop/shift
   • Subtract per-channel Black Level & normalize to [0, 1]
   • Build Saturation / Clipping Mask (raw >= white_level - eps) BEFORE WB scaling
   • Replace known hot/dead pixels (from dark-frame mask + lightweight local outlier check)
   • Apply optional Lens Shading Correction (LSC) gain map (4-channel smooth 2D grid,
     which also corrects Gr/Gb green imbalance)
   • Pack to 4-channel RGGB tensor: X_rggb ∈ [H/2 × W/2 × 4]
 │
 ├──────────────────────────────────────────────────────────────────────────┐
 │                                                                          │
 ▼ [Stage 1: Global Context Branch — ONNX #1]                               │
   Input: X_rggb downsampled to fixed 256×256×4 (+ clip mask + gain hint)   │
   Size: ~100k–250k params (~1–5 ms even on mobile CPU)                     │
   Outputs:                                                                 │
     1. AWB gains (g_R, 1.0, g_B) + confidence (maps to 2D illuminant       │
        coordinate: CCT + Duv tint)                                         │
     2. Blind noise estimate (σ_s, σ_r) fused with gain hint & calibration  │
     3. Global tone & color rendering params (DSLR/FiveK-style exposure,    │
        filmic curve / compact 3D LUT weights to compensate non-blackbody   │
        lighting residuals & deliver pleasing global contrast)              │
     4. Global context embedding z_global (e.g., 64-d) for FiLM in Stage 3  │
 │                                                                          │
 ▼ [Stage 2: Pre-Demosaic Linear Conditioning — Deterministic]              │
   • Resolve final WB gains (Blend/override Stage 1 AWB w/ Tier 1 anchor or │
     manual WB) and scale RGGB channels (without hard-clipping >1.0)        │
   • Compute per-pixel expected noise std map:                              │
       σ(y) = sqrt(σ_s * max(y, 0) + σ_r²) * denoise_strength               │
 │                                                                          │
 ▼ [Stage 3: Local Neural Core — ONNX #2 (Tiled with Overlap)]              │
   Input per tile (e.g., 256×256 or 512×512 RGGB, 32–64 px overlap):        │
     • 4ch WB-scaled RGGB                                                   │
     • 1ch noise map σ(y)                                                   │
     • 1ch saturation/clipping mask (enables chroma-aware highlight recov.) │
     • Conditioning: z_global + user controls (denoise/sharpness) via FiLM  │
   Backbone: ONNX-clean lightweight U-Net (NAFBlock / depthwise-separable   │
     residual blocks, PixelShuffle 2× upsample at output, SiLU/ReLU).       │
   Output: Clean, demosaiced, denoised, highlight-reconstructed             │
     Linear Camera RGB at full resolution [H × W × 3]                       │
     ──► [Optional Tap: Clean Linear RGB / Linear DNG Export]               │
 │                                                                          │
 ▼ [Stage 4: Color Transform & Display Rendering — Deterministic / ONNX #3] │
   • Interpolate 3×3 CCM by predicted illuminant (CCT / Duv) from device    │
     profile (0 anchors = canonical dual-illuminant fallback; 1 = static;   │
     2+ = DNG/libcamera-style interpolation) → Linear sRGB / Rec.709        │
   • Apply Global Tone Curve + Compact 3D LUT (from Stage 1 — compensates   │
     spiky/non-blackbody indoor LEDs and renders natural DSLR/FiveK tone)   │
   • Optional tiny Local Tone / Sharpening Refinement (or bilateral grid)   │
   • Linear → sRGB OETF (gamma) → Output 8-bit / 16-bit sRGB                │
```

### Key Architecture Details

#### 3.1 Highlight Recovery without Pink Blowouts
When white balance scales R and B up (e.g., $g_R = 2.0, g_B = 1.6$), a pixel where only Green saturated (`G = 1.0`) suddenly becomes magenta/pink if naively clipped. By passing the **pre-WB saturation mask** into Stage 3 and avoiding hard-clipping after WB scaling, the network sees which channels are clipped and reconstructs neutral/smooth highlights naturally.

#### 3.2 Handling Unreliable Noise / ISO Metadata
Driver metadata is often missing, uncalibrated, or reports arbitrary `analog_gain` units instead of true ISO.
- Stage 1 includes a **blind noise estimator** trained directly on RAW patches (including a high-pass / multi-scale variance branch) so it can infer shot noise $\sigma_s$ and read noise $\sigma_r$ purely from pixels.
- When `analog_gain` or a Tier 1/2 noise calibration profile is available, it is passed as an optional input (with random dropout during training so the network stays accurate both with and without hints).
- Passing the resulting pixelwise noise map $\sigma(y)$ into Stage 3 gives us a free, continuous **`denoise_strength`** user slider (simply scaling $\sigma(y)$ before Stage 3) without retraining.

#### 3.3 Backbone Constraints (ONNX & Mobile Portability)
To ensure smooth conversion from PyTorch → ONNX → Vulkan/NCNN/LiteRT/ORT:
- **Allowed ops:** `Conv2d` (1×1, 3×3, depthwise), `PixelShuffle`, `Interpolate` (bilinear), `AdaptiveAvgPool2d` (replaced by fixed `AvgPool2d` or `Mean` for ONNX), `ReLU` / `SiLU` / `PReLU`, `Add`, `Mul`, `Concat`, `MatMul`.
- **Avoided ops in inference graph:** Multi-head self-attention / window-shifted Transformers (poor mobile support & tiling edge effects), `torch.roll`, dynamic shapes inside the graph, custom CUDA ops, `LayerNorm` on channels-first 4D tensors (prefer normalization-free residual blocks like **NAFNet-lite** or `BatchNorm` folded into conv weights at export).
- **Tiled execution:** Tiles use fixed spatial size (e.g., `512×512` RGGB = `1024×1024` RGB) with `32–64` RGGB pixels of overlap and Hann/raised-cosine feathering so seams are invisible and peak memory stays constant regardless of megapixel count (12 MP, 48 MP, etc.).

#### 3.4 Future Low-End Viewfinder Strategy (e.g., MSM8909)
MSM8909 (Adreno 304, GLES 3.0, quad Cortex-A7) cannot run a multi-million-param CNN at 30 fps. With this modular split:
- **Viewfinder path (30 fps):** Run `Stage 0` + Malvar-He-Cutler / bilinear demosaicing + `Stage 4` (CCM + 1D/3D LUT + gamma) in a **single GLES 3.0 fragment shader**. Update AWB gains and tone LUT asynchronously every ~5–10 frames (either via classical grey-world/illuminant stats or a quantized micro-`Stage 1` running on a tiny 64×64 downsample on CPU).
- **Still capture path:** Run the full `Stage 1 + Stage 3 + Stage 4` Neural ISP on the captured RAW frame.
- Both paths share the exact same `device_profile.json`, so exposure, white balance, and color match seamlessly.

---

## 4. Tiered Device Calibration Protocol

Calibration produces a small, human-readable `device_profile.json` (plus optional compact binary LUTs for LSC/hot-pixel maps) that can be shared in a community repository (similar to `libcamera` tuning files).

### Tier 0 — Zero Calibration (Out-of-the-Box Fallback)
- **Inputs required:** Bayer pattern + bit depth (and black level if reported by sensor driver).
- **Behavior:** Blind noise estimation, neural AWB, canonical average-CMOS 3×3 CCM, no LSC.
- **Target UX:** Immediately usable photos on an unknown phone with zero setup.

### Tier 1 — Quick User/Dev Calibration (~2 minutes, no special gear)
1. **Dark Frame(s):** Lens completely covered in pitch black.
   - Minimum: 1 frame at default/low gain.
   - Recommended: 2–3 frames (min gain, mid gain, max gain) to measure gain-dependent read noise & row/column banding.
   - **Extracts:** Per-channel **Black Level (BLC)**, **Hot/Dead Pixel Map**, **Read Noise $\sigma_r$**, and **Row/Column FPN offset** (if static).
2. **Gray/White Reference Photo:** Photo of a neutral white/gray surface (paper/wall in daylight); user/dev circles the neutral region.
   - **Extracts:** Sensor reference neutral point $(g_R^{ref}, 1.0, g_B^{ref})$, anchoring AWB against extreme CFA color bias.
   - **Optional Bonus (Flat-Field LSC):** If the photo is a defocused uniform white surface filling the frame (e.g., white paper against a window or blank white tablet/monitor screen), the calibration script automatically fits a low-order 2D smooth **Lens Shading Correction (LSC)** map correcting both vignetting and corner color cast.

### Tier 2 — Maintainer / Enthusiast Calibration (~5 minutes, optional)
1. **Illuminant-Aware Color Correction Matrix (`[(cct_k, duv, 3x3_ccm), ...]`)**:
   - Supports **1 anchor** (static daylight/screen CCM), **2 anchors** (standard DNG dual-illuminant: warm ~2850 K + cool ~6500 K, interpolated in inverse temperature $1/T$), or **N anchors** (including off-Planckian fluorescent/LED anchors via 2D `(CCT, Duv)` interpolation).
   - **Shortcut on Android:** Can be imported directly from a single stock-ROM DNG or `CameraCharacteristics.SENSOR_COLOR_TRANSFORM1/2`!
   - **Manual calibration:** Shoot a 24-patch ColorChecker or generated sRGB color grid displayed on an IPS/OLED screen (under daylight and/or warm light); script solves white-point-preserving 3×3 CCMs.
   - Residual non-blackbody / narrow-band LED spectral mismatch (which no 3×3 matrix can solve from a single white point alone) is handled by `Stage 1`'s scene-aware 3D LUT in `Stage 4`.
2. **Analog-Gain Noise Sweep (Mini Photon Transfer Curve):**
   - Shoot a defocused bright neutral gradient/wall at 3–4 fixed driver `analog_gain` steps.
   - Fits $\sigma_s(\text{gain})$ and $\sigma_r(\text{gain})$ directly against whatever arbitrary `analog_gain` units the kernel/HAL reports—making accurate noise conditioning independent of broken ISO reporting.

### 4.1 Standardized Android Capture & Calibration App (Multi-Device Validation Kit)
To collect clean, uniform calibration + real-world test data across ~12 diverse Android devices with minimal effort, we will ship a lightweight standalone **Android Camera2 capture app** (`android-capture-kit/`) alongside the repo:
- **Output format per device (`<manufacturer>_<model>_<cameraId>/`):**
  - `device_meta.json`: Full `CameraCharacteristics` dump (active array, CFA, black/white levels, `ColorMatrix1/2`, `CalibrationTransform1/2`, sensitivity/exposure ranges, focal length, aperture).
  - Each capture saves **16-bit unpacked `RAW_SENSOR` (`.raw16` or `.dng`)** + **`frame_meta.json`** (full `CaptureResult`: analog gain / ISO, exposure time, dynamic black level, noise profile, AWB gains, lens shading map if reported) + **stock OEM `.jpg`** (for side-by-side visual comparison).
- **Guided 4-Step Capture Procedure (~3 minutes per phone):**
  1. **Dark Sweep (automatic):** Phone placed face-down on a dark surface / lens covered. App automatically captures 4 frames across the sensor's gain range (min, ~25%, ~60%, max sensitivity) at short fixed exposure.
  2. **Flat-Field / White Reference:** Hold defocused lens against uniform white paper on a bright window or blank white screen. App auto-adjusts exposure so peak pixel stays in `40%–70%` of white level (guarantees zero clipping) and captures 1–2 frames for **LSC + neutral WB anchor**.
  3. **Optional Color Target:** Capture 1 frame of a ColorChecker or monitor-displayed sRGB 24-patch chart (optional second shot under warm indoor lamp for dual-illuminant CCM).
  4. **Real-World Test Scenes (5–8 quick shots):** Standard checklist (outdoor daylight, indoor warm lamp, indoor LED/office, backlit high-contrast, dark low-light room, fine text/grid pattern) saving paired `RAW16 + OEM JPEG`.

---

## 5. Dataset & Randomized Physics Simulator Strategy

Training solely on real paired photos from 1–2 phones causes sensor overfitting. Training solely on synthetic 3D renders causes a texture/optics domain gap (skin, foliage, real lens aberrations, real CMOS banding). We therefore use a **hybrid real + synthetic data pipeline** driven by an on-the-fly **randomized camera physics simulator**.

### 5.1 Data Sources (Budgeted for Local RTX 3090 Storage)

| Source | Role | Examples | Target Footprint (Preprocessed) |
| :--- | :--- | :--- | :--- |
| **Base-ISO Real DSLR RAWs** (Primary, ~75%) | Clean linear ground truth with real-world textures & lighting; 2×–4× downsampled to eliminate demosaic artifacts & residual noise | **RAISE** (4k–8k NEF), **MIT-Adobe FiveK** (5k RAWs + human-retouched sRGB targets for tone/color supervision) | ~20–35 GB (16-bit half-float / 16-bit PNG crops) |
| **Synthetic Linear EXR** (Supplement, ~15%) | True HDR linear ground truth (>1.0 highlights for highlight recovery) + high-frequency synthetic patterns (text, zone plates, fine grids) to kill demosaic moiré | Blender Cycles open scenes, Poly Haven HDRIs, procedural resolution/alias charts | ~5–10 GB |
| **Real Paired Mobile/Camera RAWs** (Validation & Fine-tuning, ~10%) | Ground-truth real CMOS noise (banding, hot pixels, heavy-tailed read noise) & **strict leave-one-sensor-out validation** | **SIDD** (Pixel/iPhone/Galaxy/LG/Nexus), **ELD** (low-light real sensor noise), **SID**, **Zurich RAW-to-RGB** | ~10–20 GB |

*(Total working dataset easily stays under ~50–65 GB on local SSD/NVMe; raw archives can be discarded after preprocessing.)*

### 5.2 On-the-Fly Randomized Sensor Physics Simulator
Given a clean linear ground-truth image $I_{\text{lin}}$ (with optional HDR headroom > 1.0):
1. **Random Exposure & Dynamic Range Scaling:** Simulate underexposed night shots and clipped highlights.
2. **Random Sensor CFA Spectral Response (Inverse CCM + Illuminant Drift):** Sample realistic Camera-RGB ↔ XYZ matrices by interpolating/perturbing a curated bank of real camera profiles (Sony IMX, Samsung ISOCELL, OmniVision, Canon, Nikon, Fujifilm from LibRaw/DNG specs) and injecting realistic illuminant-dependent CCM shift + slight `Gr/Gb` green imbalance so the network sees thousands of virtual sensors.
3. **Random Illuminant (Inverse WB):** Apply realistic illuminant gains (2300 K tungsten to 9500 K shade + fluorescent/LED green-magenta tint).
4. **Optional Mild Optics Perturbation:** Small spatially-varying PSF blur, subtle lateral chromatic aberration (sub-pixel R/B channel shift), and residual uncorrected vignetting (teaches robustness to Tier 0/1 imperfect LSC).
5. **Bayer Mosaic Packing:** Subsample to RGGB.
6. **Realistic CMOS Noise Injection (calibrated against SIDD/ELD):**
   - Heteroscedastic **shot noise** (Poisson / Gaussian $\sigma_s \cdot y$)
   - Heavy-tailed **read noise** (Gaussian / Tukey-Lambda $\sigma_r$)
   - **Row & Column Fixed-Pattern / Banding Noise** (essential for budget mobile sensors)
   - Random **hot/dead pixels** (at low probability, for Tier 0 resilience)
   - **Quantization** (10-, 12-, or 14-bit) & **saturation clipping** at `1.0`.
7. **Calibration/Metadata Dropout:** Randomly drop or corrupt the `analog_gain` hint and CCM flag so a single model gracefully spans Tier 0, Tier 1, and Tier 2.

---

## 6. Training Plan & Compute Allocation

### Compute Split
- **Local RTX 3090 (24 GB VRAM):** All primary training, dataset preprocessing, and full-resolution validation (fast local NVMe I/O, zero dataset re-download overhead, `bf16`/`fp16` AMP).
- **Google Colab (optional):** Small-storage (<2 GB subset) parallel experiments—e.g., rapid architecture/hyperparameter sweeps, AWB head ablations, or ONNX quantization/latency benchmarking across runtimes.

### 3-Phase Training Curriculum
1. **Phase 1 — Linear Core Pretraining (`Stage 3`)**
   - Input: Synthetic noisy WB-scaled RGGB + true/perturbed noise map + saturation mask.
   - Target: Clean Linear Camera RGB.
   - Losses: Charbonnier (L1) in **linear** and **$\mu$-law / log** domain (gives dark shadows proper gradient weight) + **FFT / Gradient loss** (sharp edges, zero moiré/zippering).
2. **Phase 2 — Global Branch & Rendering (`Stage 1` + `Stage 4`)**
   - Train AWB head with **angular color error (degrees)** against ground-truth illuminant.
   - Train blind noise head with **log-space L1 error** on $(\log \sigma_s, \log \sigma_r)$.
   - Train tone curve / 3D LUT rendering against **MIT-Adobe FiveK** expert-retouched sRGB targets (L1 + SSIM + DeltaE).
3. **Phase 3 — Joint End-to-End Fine-Tuning & Real-Sensor Adaptation**
   - Jointly fine-tune `Stage 1 + Stage 3 + Stage 4` at low learning rate.
   - Mix in real paired RAW datasets (**SIDD**, **ELD**; holding out 2+ phone models strictly for unseen-device testing).
   - Add lightweight perceptual loss (**LPIPS** / **DISTS**, low weight) so denoised images retain crisp natural micro-texture instead of looking waxy/oil-painted.

---

## 7. Evaluation & Acceptance Criteria

We will maintain an automated evaluation suite tracking **unseen-sensor generalization** (never tuning hyperparameters on held-out test phones):

1. **Quantitative Benchmarks:**
   - **Denoising / Demosaicing (Unseen Real Sensors — held-out SIDD/ELD devices):** PSNR, SSIM, LPIPS, high-ISO shadow banding check.
   - **AWB Accuracy:** Median, mean, and 95th-percentile angular error (degrees) on real RAW benchmarks (e.g., Gehler-Shi / NUS / FiveK).
   - **Color Accuracy (Tier 0 vs Tier 1 vs Tier 2):** $\Delta E_{2000}$ on ColorChecker shots from real test phones.
   - **Anti-Aliasing / Demosaic Stress Test:** PSNR & visual check on synthetic zone plates, fine text, brick/fabric patterns (moiré & zippering).
2. **Qualitative Real-Device Suite (~12 Diverse Android Phones):**
   - Real RAW16 + OEM JPEG captures collected via our **Android Capture Kit** across ~12 diverse devices (low-end to flagship, different sensor vendors: Sony/Samsung/OmniVision/Hynix) covering daylight, indoor tungsten/LED, backlit HDR, skin tones, fine text, and low-light night scenes.
   - Evaluates Tier 0 vs Tier 1 vs Tier 2 quality progression and visual parity against each phone's stock OEM JPEG.
3. **Export & Runtime Benchmarks:**
   - Bit-accuracy parity check: PyTorch vs ONNX FP32 vs ONNX FP16 (and INT8 feasibility check).
   - Latency & peak RAM at 12 MP (`4000×3000`) on desktop CPU/GPU and target mobile devices.

---

## 8. Proposed Repository Layout

```text
anyisp/
├── DESIGN.md                 # This document
├── LICENSE                   # Apache-2.0
├── pyproject.toml            # Dependencies & packaging
├── configs/                  # YAML configs for model sizes, training phases, simulator
├── data/                     # (gitignored) Datasets & preprocessed caches
├── android-capture-kit/      # Minimal Camera2 app (org.anyisp.capture) for RAW16 + calibration
├── src/
│   └── anyisp/
│       ├── io/               # uint16 RAW/DNG readers, Bayer helpers, metadata parser
│       ├── calibration/      # Tier 1 & Tier 2 calibration tools & device_profile schema
│       ├── simulator/        # Randomized sensor physics forward model
│       ├── models/           # Stage 1 (Global), Stage 3 (Local Core), Stage 4 (Render)
│       ├── losses/           # Linear/log, FFT, angular AWB, perceptual losses
│       ├── pipeline/         # Tiled inference engine & full modular ISP wrapper
│       └── export/           # ONNX export, static-shape verification, parity tests
├── scripts/
│   ├── inspect_capture.py    # Verify & preview pulled Android capture sessions
│   ├── prepare_datasets.py   # Download/preprocess RAISE, FiveK, SIDD, Blender EXR
│   ├── calibrate.py          # Interactive/CLI device calibration tool
│   ├── train.py              # Phase 1 / 2 / 3 training entry point
│   ├── evaluate.py           # Metrics + visual comparison grid generator
│   └── infer.py              # Standalone CLI RAW → sRGB runner (PyTorch & ONNX)
└── tests/                    # Unit tests (CFA shifts, tiling seam test, ONNX export)
```

---

## 9. Roadmap & Milestones

- **M0 — Design Sign-off, Repo Scaffold & Capture Kit:** Finalize `DESIGN.md` and project name, initialize Apache-2.0 Python/PyTorch repo, implement `Stage 0` `uint16`/DNG reader + unit tests, and build the minimal **`android-capture-kit`** APK + capture guide so multi-device real RAW collection can begin immediately.
- **M1 — Physics Simulator & Data Pipeline:** Build preprocessing scripts (FiveK / RAISE / Blender EXR / SIDD subset) and the randomized sensor physics simulator; visually inspect simulated RAWs vs real captures from the 12 test phones.
- **M2 — Stage 3 Baseline (Demosaic + Denoise + Highlight Recovery):** Train and validate Phase 1 linear core on RTX 3090; verify zero tile seams and strong unseen-sensor denoising on held-out SIDD/ELD + real captured RAWs.
- **M3 — Full Modular Pipeline (`Stage 1` + `Stage 4`):** Add Global AWB (CCT/Duv), blind noise estimation, illuminant-interpolated CCM injection, and DSLR/FiveK-style 3D LUT / tone rendering; run Phase 2 & Phase 3 end-to-end training.
- **M4 — Calibration Tooling & Multi-Device Benchmark:** Ship `calibrate.py` (Tier 1 dark+gray/flat-field & Tier 2 CCM/noise sweep + DNG matrix import); benchmark Tier 0 / 1 / 2 across all ~12 collected phones against stock OEM JPEGs.
- **M5 — ONNX Export & Public v0.1 Release:** Export clean tiled ONNX graphs (`global_isp.onnx`, `local_isp.onnx`), verify FP16 parity, publish pretrained weights + community device profile format + multi-device benchmark report.

---

## 10. Locked Decisions

- **Project & Package Name:** `anyisp` (Android capture app package: `org.anyisp.capture`)
- **License:** Apache-2.0
- **Input Format:** 16-bit unpacked Bayer (`uint16` carrying 10–14 bit sensor values) + DNG
- **Default Rendering Target:** Natural DSLR / MIT-Adobe FiveK photographic look
- **First Deliverable:** `android-capture-kit/` guided RAW16 + metadata capture app for multi-device data collection
