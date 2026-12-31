#!/usr/bin/env bash
# Build the TensorRT engines on the Jetson from the FP16 ONNX (onnx_to_fp16.py), with the
# small-memory settings that worked on Jetson Orin Nano 8 GB: VAE one view per call, 512 MB builder
# workspace, optimization level 1, and an 8 GB swap file during the build (removed when the script
# ends). Without the swap file the UNet build was killed by the OOM killer.
#   sudo -v && bash scripts/jetson/build.sh     # run it inside tmux: takes 1-2 h, and the swap file
#                                               # is removed with sudo at the end
#   SWAP_GB=0 bash scripts/jetson/build.sh      # no swap file (devices with more memory)
# Engines: trt_engines/eval/fp16/<Hp>x<Wp>/ (+ build/bench logs, timing.json)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=$PATH:/usr/src/tensorrt/bin

ONNX_DIR=${ONNX_DIR:-onnx_export/4xdynamic_fp16}
DATA=${DATA:-"--testset_root dataset/testset --dataset Free --codecs HEVC --qps 42"}
SWAP_GB=${SWAP_GB:-8}

if [ "$SWAP_GB" -gt 0 ]; then
  SWAPFILE=/swapfile_trt_build
  echo "[swap] creating ${SWAP_GB} GB $SWAPFILE (removed when the build ends)"
  sudo fallocate -l "${SWAP_GB}G" "$SWAPFILE"
  sudo chmod 600 "$SWAPFILE"
  sudo mkswap "$SWAPFILE" >/dev/null
  sudo swapon "$SWAPFILE"
  trap 'sudo swapoff '"$SWAPFILE"' && sudo rm -f '"$SWAPFILE"' && echo "[swap] removed"' EXIT
fi
free -h | head -3

python3 scripts/trt_build_eval.py --onnx_dir "$ONNX_DIR" --prec fp16 $DATA \
  --vae_batch "${VAE_BATCH:-1}" --workspace_mb "${WORKSPACE_MB:-512}" --opt_level "${OPT_LEVEL:-1}" \
  --bench_seconds "${BENCH_SECONDS:-10}"
