#!/usr/bin/env bash
# Step 2: inference optimizations without retraining.
#   1) does each optimization keep the output?   -> results/profile/equivalence.csv
#   2) how much faster / smaller does it get?     -> results/profile/profile_opt.csv
# Usage (from anywhere):  bash scripts/profile_opt.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

OUT_DIR=results/profile
mkdir -p "$OUT_DIR"

# real compressed frames of one scene (4+ frames) for the output check; edit this path
FRAMES=${FRAMES:-./dataset/my_frames}

MODEL="--pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r"
BASE="$MODEL --out_csv $OUT_DIR/profile_opt.csv"
P="python scripts/profile_modules.py"

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv

# ---- 1) output check: real frames, center-cropped to the 512x512 used below ----
python scripts/check_equivalence.py $MODEL --input_dir "$FRAMES" --crop --height 512 --width 512 --check_merge \
  --out_csv "$OUT_DIR/equivalence.csv"

# ---- 2) speed / memory, 512x512: one optimization at a time, then all ----
$P $BASE --height 512 --width 512 --tag baseline_fp16
$P $BASE --height 512 --width 512 --tag cudnn_bench  --cudnn_benchmark
$P $BASE --height 512 --width 512 --tag sdpa         --sdpa_view_attn
$P $BASE --height 512 --width 512 --tag cpe_fp16     --cpe_fp16
$P $BASE --height 512 --width 512 --tag merge_lora   --merge_and_unload_lora
$P $BASE --height 512 --width 512 --tag all_opt \
  --cudnn_benchmark --sdpa_view_attn --cpe_fp16 --merge_and_unload_lora

# ---- 3) resolution scaling, baseline vs all optimizations ----
for R in 256 768; do
  $P $BASE --height $R --width $R --tag baseline_fp16_r$R
  $P $BASE --height $R --width $R --tag all_opt_r$R \
    --cudnn_benchmark --sdpa_view_attn --cpe_fp16 --merge_and_unload_lora
done

echo "done -> $OUT_DIR/equivalence.csv, $OUT_DIR/profile_opt.csv"
