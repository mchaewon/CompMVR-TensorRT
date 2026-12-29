#!/usr/bin/env bash
# Repeated runs of baseline vs all optimizations, for "mean +- std over runs" numbers.
# baseline and all_opt are interleaved (A B A B A B) so slow drift of the GPU
# (temperature, clocks) affects both equally.
#
# Usage (from anywhere):
#   bash scripts/profile_repeat.sh                     # 256, 512, 768 x 3 runs (~30-40 min)
#   RES="512" REPEATS=5 bash scripts/profile_repeat.sh # only 512, 5 runs
# Then:
#   python scripts/summarize_repeats.py results/profile/profile_repeat.csv
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

RES=${RES:-"256 512 768"}
REPEATS=${REPEATS:-3}
OUT_DIR=results/profile
CSV=$OUT_DIR/profile_repeat.csv
mkdir -p "$OUT_DIR"

MODEL="--pretrained_model ./model_zoo/stable-diffusion-2-1-base \
  --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
  --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r"
P="python scripts/profile_modules.py"
ALL="--cudnn_benchmark --sdpa_view_attn --cpe_fp16 --merge_and_unload_lora"

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu --format=csv

for R in $RES; do
  for i in $(seq 1 "$REPEATS"); do
    echo "=== ${R}x${R}  run $i/$REPEATS ==="
    $P $MODEL --out_csv "$CSV" --height "$R" --width "$R" --tag "baseline_r${R}_rep$i"
    $P $MODEL --out_csv "$CSV" --height "$R" --width "$R" --tag "all_opt_r${R}_rep$i" $ALL
  done
done

python scripts/summarize_repeats.py "$CSV"
