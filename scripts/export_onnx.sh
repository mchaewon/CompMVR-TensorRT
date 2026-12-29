#!/usr/bin/env bash
# Step 3: export CompMVR to ONNX (4 parts) and check it with ONNX Runtime.
# Usage (from anywhere):
#   FRAMES=/CompMVR/dataset/.../frame bash scripts/export_onnx.sh
#   SIZE=256 FRAMES=... bash scripts/export_onnx.sh      # smaller export (e.g. for a Mac)
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

FRAMES=${FRAMES:-./dataset/my_frames}
SIZE=${SIZE:-512}
OUT=onnx_export/4x${SIZE}x${SIZE}

python -c "import onnx, onnxruntime" 2>/dev/null || {
  echo "[ERROR] needs onnx and onnxruntime:  pip install onnx==1.15.0 onnxruntime==1.16.3"; exit 1; }

python scripts/export_onnx.py \
  --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
  --input_dir "$FRAMES" --crop --height "$SIZE" --width "$SIZE" --out_dir "$OUT"

python scripts/verify_onnx.py --onnx_dir "$OUT" --ep cpu 2>&1 | tee "$OUT/verify_cpu.txt"
