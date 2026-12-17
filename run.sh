#!/usr/bin/env bash
# AnyISP — High-Quality 8-Hour RTX 3090 Training Pipeline
#
# Schedule (~7.0–7.5 hours total on RTX 3090 24 GB):
#   Step 0 (~5 min)    : Expand clean linear dataset (500 Poly Haven EXR + 800 DIV2K + 150 Synthetic)
#   Step 1 (~3.8-4.0h) : Stage 3A HQ `large` (9.98M, ps=320, bs=24, 180 ep x 8k = 1.44M patches, FFT + hard-noise)
#   Step 2 (~1.2-1.3h) : Stage 3B Tile-Matched Polish (ps=512 = exact 256x256 RGGB tile, 45 ep x 4k, low LR)
#   Step 3 (~1.2-1.3h) : Stage 1 HQ Global Context (width=48, 7 LUT bases, 100 ep x 4k = 400k full scenes)
#   Step 4 (~30-35m)   : Stage 3 Mobile-Fast `small` (1.69M, ps=256, bs=32, 120 ep x 6k = 720k patches)
#   Step 5 (~5 min)    : Calibrate any new phones, export verified ONNX (HQ + Mobile), render full OEM comparisons
#
# Safe to re-run: completed steps are skipped automatically, and interrupted Stage 3 runs resume from last.pt.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export UV_LINK_MODE=copy
export PYTHONUNBUFFERED=1

RUN_ROOT="${RUN_ROOT:-runs/hq_8h}"
MANIFEST="data/clean_linear/manifest.json"
SESSIONS_DIR="sessions"
LOG_FILE="${RUN_ROOT}/train.log"

mkdir -p "$RUN_ROOT"
exec > >(tee -a "$LOG_FILE") 2>&1

log() {
    echo ""
    echo "========================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "========================================================================"
}

UV_TORCH=(uv run --python 3.12 --with torch --with numpy --with scipy --with pillow)
UV_DATA=(uv run --python 3.12 --with numpy --with scipy --with pillow --with imageio --with openexr)
UV_ONNX=(uv run --python 3.12 --with torch --with onnx --with onnxruntime --with onnxscript --with numpy)

log "AnyISP 8-Hour HQ Training Pipeline starting in ${ROOT_DIR}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# ----------------------------------------------------------------------------
# Step 0: Expand Clean Linear Dataset (~5 min; skips already-cached images)
# ----------------------------------------------------------------------------
if [[ ! -f "${RUN_ROOT}/.done_step0_data" ]]; then
    log "Step 0/5: Preparing expanded linear dataset (500 Poly Haven EXR + 800 DIV2K + 150 Synthetic)"
    "${UV_DATA[@]}" python scripts/prepare_datasets.py \
        --polyhaven-count 500 \
        --div2k-count 800 \
        --synthetic-count 150 \
        --max-long-edge 1280 \
        --workers 8
    touch "${RUN_ROOT}/.done_step0_data"
else
    log "Step 0/5: Dataset already prepared (skipping)"
fi

# ----------------------------------------------------------------------------
# Step 1: Stage 3A — HQ `large` Local Core (9.98M, ps=320, 1.44M patches)
# ----------------------------------------------------------------------------
STAGE3A_DIR="${RUN_ROOT}/stage3_large_320"
if [[ ! -f "${RUN_ROOT}/.done_step1_stage3a" ]]; then
    log "Step 1/5: Training Stage 3A HQ large (9.98M, ps=320, bs=24, 180 epochs x 8000 samples)"
    RESUME_ARGS=()
    if [[ -f "${STAGE3A_DIR}/last.pt" ]]; then
        echo "Resuming Stage 3A from ${STAGE3A_DIR}/last.pt"
        RESUME_ARGS=(--resume "${STAGE3A_DIR}/last.pt")
    fi
    "${UV_TORCH[@]}" python scripts/train.py \
        --manifest "$MANIFEST" \
        --run-dir "$STAGE3A_DIR" \
        --preset large \
        --epochs 180 \
        --samples-per-epoch 8000 \
        --val-samples 300 \
        --batch-size 24 \
        --patch-size 320 \
        --lr 3e-4 \
        --min-lr 1e-5 \
        --ema-decay 0.998 \
        --w-fft 0.05 \
        --hard-noise \
        --workers 8 \
        --cache-ram \
        --eval-sessions "$SESSIONS_DIR" \
        --eval-every 20 \
        "${RESUME_ARGS[@]}"
    touch "${RUN_ROOT}/.done_step1_stage3a"
else
    log "Step 1/5: Stage 3A already completed (skipping)"
fi

# ----------------------------------------------------------------------------
# Step 2: Stage 3B — High-Res Tile-Matched Fine-Tune (ps=512 = exact 256x256 RGGB tile!)
# ----------------------------------------------------------------------------
STAGE3B_DIR="${RUN_ROOT}/stage3_large_512_polish"
if [[ ! -f "${RUN_ROOT}/.done_step2_stage3b" ]]; then
    log "Step 2/5: Fine-tuning Stage 3B HQ large at ps=512 (exact 256x256 RGGB tile size, 45 epochs)"
    RESUME_ARGS=(--init-from "${STAGE3A_DIR}/best.pt")
    if [[ -f "${STAGE3B_DIR}/last.pt" ]]; then
        echo "Resuming Stage 3B from ${STAGE3B_DIR}/last.pt"
        RESUME_ARGS=(--resume "${STAGE3B_DIR}/last.pt")
    fi
    "${UV_TORCH[@]}" python scripts/train.py \
        --manifest "$MANIFEST" \
        --run-dir "$STAGE3B_DIR" \
        --preset large \
        --epochs 45 \
        --samples-per-epoch 4000 \
        --val-samples 200 \
        --batch-size 12 \
        --patch-size 512 \
        --lr 5e-5 \
        --min-lr 2e-6 \
        --ema-decay 0.997 \
        --w-fft 0.05 \
        --hard-noise \
        --workers 8 \
        --cache-ram \
        --eval-sessions "$SESSIONS_DIR" \
        --eval-every 15 \
        "${RESUME_ARGS[@]}"
    touch "${RUN_ROOT}/.done_step2_stage3b"
else
    log "Step 2/5: Stage 3B already completed (skipping)"
fi

# ----------------------------------------------------------------------------
# Step 3: Stage 1 HQ — Global Context (width=48, 7 LUT bases, 400k full scenes)
# ----------------------------------------------------------------------------
STAGE1_DIR="${RUN_ROOT}/stage1_global_hq"
if [[ ! -f "${RUN_ROOT}/.done_step3_stage1" ]]; then
    log "Step 3/5: Training Stage 1 HQ Global Context (width=48, 7 LUT bases, 100 epochs x 4000 samples)"
    "${UV_TORCH[@]}" python scripts/train_stage1.py \
        --manifest "$MANIFEST" \
        --run-dir "$STAGE1_DIR" \
        --width 48 \
        --num-lut-bases 7 \
        --lut-dim 17 \
        --epochs 100 \
        --samples-per-epoch 4000 \
        --val-samples 300 \
        --batch-size 32 \
        --lr 5e-4 \
        --min-lr 1e-5 \
        --hard-noise \
        --workers 8 \
        --cache-ram \
        --stage3-ckpt "${STAGE3B_DIR}/best.pt" \
        --eval-sessions "$SESSIONS_DIR" \
        --eval-every 25
    touch "${RUN_ROOT}/.done_step3_stage1"
else
    log "Step 3/5: Stage 1 HQ already completed (skipping)"
fi

# ----------------------------------------------------------------------------
# Step 4: Stage 3 Mobile-Fast `small` Variant (1.69M, ~6.8 MB ONNX)
# ----------------------------------------------------------------------------
STAGE3M_DIR="${RUN_ROOT}/stage3_small_mobile"
if [[ ! -f "${RUN_ROOT}/.done_step4_stage3_mobile" ]]; then
    log "Step 4/5: Training Stage 3 Mobile-Fast small (1.69M, ps=256, bs=32, 120 epochs x 6000 samples)"
    RESUME_ARGS=()
    if [[ -f "${STAGE3M_DIR}/last.pt" ]]; then
        echo "Resuming Stage 3 Mobile from ${STAGE3M_DIR}/last.pt"
        RESUME_ARGS=(--resume "${STAGE3M_DIR}/last.pt")
    fi
    "${UV_TORCH[@]}" python scripts/train.py \
        --manifest "$MANIFEST" \
        --run-dir "$STAGE3M_DIR" \
        --preset small \
        --epochs 120 \
        --samples-per-epoch 6000 \
        --val-samples 300 \
        --batch-size 32 \
        --patch-size 256 \
        --lr 4e-4 \
        --min-lr 1e-5 \
        --ema-decay 0.997 \
        --w-fft 0.05 \
        --hard-noise \
        --workers 8 \
        --cache-ram \
        "${RESUME_ARGS[@]}"
    touch "${RUN_ROOT}/.done_step4_stage3_mobile"
else
    log "Step 4/5: Stage 3 Mobile-Fast already completed (skipping)"
fi

# ----------------------------------------------------------------------------
# Step 5: Calibrate All Devices, Export Verified ONNX, & Render Full OEM Comparisons
# ----------------------------------------------------------------------------
log "Step 5/5: Calibrating sessions, exporting HQ + Mobile ONNX, and rendering real-phone comparisons"

if [[ -d "$SESSIONS_DIR" ]]; then
    while IFS= read -r -d '' sinfo; do
        sdir="$(dirname "$sinfo")"
        echo "Calibrating: $sdir"
        "${UV_TORCH[@]}" python scripts/calibrate.py "$sdir"
    done < <(find "$SESSIONS_DIR" -name session_info.json -print0 | sort -z)
fi

"${UV_ONNX[@]}" python scripts/export_onnx.py \
    --stage1-ckpt "${STAGE1_DIR}/best.pt" \
    --stage3-ckpt "${STAGE3B_DIR}/best.pt" \
    --out-dir exports/onnx_hq

"${UV_ONNX[@]}" python scripts/export_onnx.py \
    --stage1-ckpt "${STAGE1_DIR}/best.pt" \
    --stage3-ckpt "${STAGE3M_DIR}/best.pt" \
    --out-dir exports/onnx_mobile

if [[ -d "$SESSIONS_DIR" ]]; then
    "${UV_TORCH[@]}" python scripts/infer_full.py \
        --stage1-ckpt "${STAGE1_DIR}/best.pt" \
        --stage3-ckpt "${STAGE3B_DIR}/best.pt" \
        --sessions "$SESSIONS_DIR" \
        --out-dir "${RUN_ROOT}/full_isp_renders_hq" \
        --compare-oem
fi

log "ALL STEPS COMPLETE!"
echo "HQ Checkpoints     : ${STAGE1_DIR}/best.pt , ${STAGE3B_DIR}/best.pt"
echo "Mobile Checkpoints : ${STAGE1_DIR}/best.pt , ${STAGE3M_DIR}/best.pt"
echo "ONNX Exports       : exports/onnx_hq/ , exports/onnx_mobile/"
echo "Real-Phone Renders : ${RUN_ROOT}/full_isp_renders_hq/"
