#!/usr/bin/env bash
# Dynamic-shape ONNX export for the full-resolution evaluation, then two checks.
# Run in the CompMVR container (PyTorch):  bash scripts/export_dynamic.sh
#   -> onnx_export/4xdynamic/{cpe,encoder,unet,decoder}, reference/ (512x512), reference_alt/ (384x640)
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# any folder with >= 4 frames of one scene; only used to trace the graph and as the check input
FRAMES=${FRAMES:-dataset/testset/HEVC/QP42/Free/grass}
OUT=onnx_export/4xdynamic

python scripts/export_onnx.py \
  --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
  --input_dir "$FRAMES" --crop --height 512 --width 512 --dynamic --out_dir "$OUT"

echo; echo "=== check 1: 512x512 (the size the graph was traced at) ==="
python scripts/verify_onnx.py --onnx_dir "$OUT" --ep cpu 2>&1 | tee "$OUT/verify_512.txt"

echo; echo "=== check 2: 384x640 (a size the graph was NOT traced at) ==="
python scripts/verify_onnx.py --onnx_dir "$OUT" --ep cpu --ref reference_alt 2>&1 | tee "$OUT/verify_384x640.txt"

echo; echo "=== check 3: 384x640, cpe/encoder/decoder one view at a time (dynamic batch axis) ==="
python scripts/verify_onnx.py --onnx_dir "$OUT" --ep cpu --ref reference_alt --split_views 1 --no_chain 2>&1 \
  | tee "$OUT/verify_split_views.txt"
