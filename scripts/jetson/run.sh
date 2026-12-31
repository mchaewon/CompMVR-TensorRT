#!/usr/bin/env bash
# Restore the copied test frames with the Jetson engines while tegrastats records the power,
# then print speed and energy figures (power averaged over the samples where the GPU is busy).
# Run it inside tmux: the full HEVC QP42 set takes ~30 min and tegrastats is stopped with sudo.
#   bash scripts/jetson/run.sh                      # all copied frames
#   MAX_CHUNKS=20 bash scripts/jetson/run.sh        # quick run
# Output: results/eval_Free/trt_fp16_orin/<sequence>/frame_XXXX.png, timing.csv, power.log
set -euo pipefail
cd "$(dirname "$0")/../.."

ONNX_DIR=${ONNX_DIR:-onnx_export/4xdynamic_fp16}
DATA=${DATA:-"--testset_root dataset/testset --dataset Free --codecs HEVC --qps 42"}
METHOD=${METHOD:-trt_fp16_orin}
OUT=results/eval_Free/$METHOD
mkdir -p "$OUT"

sudo tegrastats --stop >/dev/null 2>&1 || true
rm -f "$OUT/power.log"
sudo tegrastats --interval 500 --logfile "$OUT/power.log" &
sleep 2
python3 scripts/trt_eval.py --engine_dir trt_engines/eval/fp16 --onnx_dir "$ONNX_DIR" --method "$METHOD" \
  $DATA ${MAX_CHUNKS:+--max_chunks $MAX_CHUNKS}
sudo tegrastats --stop
sudo chown "$(id -u):$(id -g)" "$OUT/power.log" 2>/dev/null || true

python3 scripts/jetson/summary.py --run_dir "$OUT" --engine_dir trt_engines/eval/fp16
