#!/usr/bin/env bash
# Run on the SERVER: bundle what the Jetson needs into one tar file.
#   bash scripts/jetson/pack.sh            -> jetson_bundle.tar in the CompMVR folder
# Contents: the TensorRT-only scripts (no PyTorch needed), the FP16 ONNX, the HEVC QP42 Free frames
# and their GT (trt_eval.py pairs frames with GT to list them). The Jetson only builds, restores and
# records speed/power; the PNGs go back to the server for the comparison and the quality metrics.
#   WITH_REF=1 bash scripts/jetson/pack.sh   also adds the server's TensorRT outputs, to compare on the device
set -euo pipefail
cd "$(dirname "$0")/../.."

ONNX_DIR=${ONNX_DIR:-onnx_export/4xdynamic_fp16}
CODEC=${CODEC:-HEVC}
QP=${QP:-QP42}
REF=${REF:-results/eval_Free/trt_fp16}
WITH_REF=${WITH_REF:-0}

[ -f "$ONNX_DIR/manifest.json" ] || { echo "[ERROR] $ONNX_DIR not found: run scripts/onnx_to_fp16.py first"; exit 1; }
LIST=(scripts/eval_common.py scripts/trt_build_eval.py scripts/trt_report.py scripts/trt_eval.py
      scripts/compare_outputs.py scripts/jetson "$ONNX_DIR"
      "dataset/testset/$CODEC/$QP/Free" dataset/testset/GT/Free)
if [ "$WITH_REF" = 1 ] && [ -d "$REF" ]; then
  for d in "$REF"/${CODEC}_*_${QP}; do [ -d "$d" ] && LIST+=("$d"); done
fi
tar -cf jetson_bundle.tar --exclude='__pycache__' "${LIST[@]}"
ls -lh jetson_bundle.tar
echo "copy:   scp jetson_bundle.tar <user>@<jetson-ip>:~/"
echo "unpack: mkdir -p ~/CompMVR && tar -xf ~/jetson_bundle.tar -C ~/CompMVR"
