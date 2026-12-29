#!/usr/bin/env bash
# Stage-wise latency / VRAM profiling of CompMVR (scripts/profile_modules.py).
# Usage (from anywhere):  bash scripts/profile.sh
set -euo pipefail

# run from the repository root, wherever this script is called from
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUT_DIR=results/profile
mkdir -p "$OUT_DIR"

BASE="--pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
  --out_csv $OUT_DIR/profile.csv"
P="python scripts/profile_modules.py"

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv

$P $BASE --height 512 --width 512 --tag baseline_fp16
$P $BASE --height 512 --width 512 --tag merge_lora --merge_and_unload_lora
$P $BASE --height 512 --width 512 --tag fp32 --mixed_precision fp32
$P $BASE --height 256 --width 256 --tag res256
$P $BASE --height 768 --width 768 --tag res768
$P $BASE --height 512 --width 512 --tag ops --torch_profile 2>&1 | tee "$OUT_DIR/ops.txt"

echo "done -> $OUT_DIR/profile.csv, $OUT_DIR/ops.txt"
