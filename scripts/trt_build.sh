#!/usr/bin/env bash
# Step 4: TensorRT engines from the ONNX parts, then accuracy check and report.
# Run inside the TensorRT container (nvcr.io/nvidia/tensorrt:24.12-py3) with /CompMVR mounted:
#   bash scripts/trt_build.sh                       # FP16, all parts
#   PARTS="decoder" bash scripts/trt_build.sh       # one part
#   PREC=fp32 bash scripts/trt_build.sh             # FP32 engines (reference for FP16)
#   PREC=int8 bash scripts/trt_build.sh             # INT8 VAE from <onnx_dir>/int8 (quantize_int8.py);
#                                                   # cpe/unet engines are taken from the FP16 folder
#
# Per part it writes to trt_engines/<V>x<H>x<W>/<prec>/:
#   <part>.engine        the engine
#   <part>_build.log     trtexec build log (build time, activation memory)
#   <part>_layers.json   engine layers after fusion (--exportLayerInfo)
#   <part>_bench.log     timing: GPU compute time, inputs already on the GPU (--noDataTransfers),
#                        the same thing the PyTorch stage timings measure
#   <part>_profile.json  per-layer time
set -euo pipefail

cd "$(dirname "$0")/.."

ONNX_DIR=${ONNX_DIR:-onnx_export/4x512x512}
PREC=${PREC:-fp16}
if [ "${PREC:-fp16}" = int8 ]; then
  PARTS=${PARTS:-"decoder encoder"}            # only the quantized parts are built
else
  PARTS=${PARTS:-"decoder cpe encoder unet"}   # decoder first: the largest bottleneck, quick to build
fi
OUT=${OUT:-trt_engines/$(basename "$ONNX_DIR")/$PREC${INT8_SRC:+_$(basename "$INT8_SRC")}}
mkdir -p "$OUT"

SRC=$ONNX_DIR
case "$PREC" in
  fp16) FLAG="--fp16" ;;
  bf16) FLAG="--bf16" ;;
  fp32) FLAG="" ;;
  int8) FLAG="--fp16 --int8"; SRC=${INT8_SRC:-$ONNX_DIR/int8} ;;   # Q/DQ graph (int8 or int8_mixed)
  *) echo "[ERROR] PREC must be fp16, bf16, fp32 or int8"; exit 1 ;;
esac

command -v trtexec >/dev/null || export PATH=$PATH:/usr/src/tensorrt/bin
nvidia-smi --query-gpu=name,driver_version,memory.used,temperature.gpu --format=csv

for P in $PARTS; do
  if [ "$PREC" = int8 ] && [ ! -f "$SRC/$P/model.onnx" ]; then
    echo "=== [$P] no INT8 ONNX in $SRC: uses the FP16 engine ==="; rm -f "$OUT/$P".engine "$OUT/${P}"_*; continue
  fi
  echo "=== [$P] build ($PREC) ==="
  if ! trtexec --onnx="$SRC/$P/model.onnx" --saveEngine="$OUT/$P.engine" $FLAG \
        --profilingVerbosity=detailed --exportLayerInfo="$OUT/${P}_layers.json" \
        --skipInference > "$OUT/${P}_build.log" 2>&1; then
    tail -40 "$OUT/${P}_build.log"; exit 1
  fi
  grep -E "Engine built in|Total Activation Memory|Total Weights Memory" "$OUT/${P}_build.log" || true

  echo "=== [$P] benchmark ==="
  if ! trtexec --loadEngine="$OUT/$P.engine" --noDataTransfers --useSpinWait \
        --warmUp=1000 --duration=10 --separateProfileRun \
        --profilingVerbosity=detailed --exportProfile="$OUT/${P}_profile.json" \
        > "$OUT/${P}_bench.log" 2>&1; then
    tail -40 "$OUT/${P}_bench.log"; exit 1
  fi
  grep -E "GPU Compute Time" "$OUT/${P}_bench.log" | tail -1 || true
done

# INT8 run: the parts that were not quantized come from the FP16 build (engine + logs)
if [ "$PREC" = int8 ]; then
  FP16_DIR=$(dirname "$OUT")/fp16
  for P in cpe encoder unet decoder; do
    [ -f "$OUT/$P.engine" ] && continue
    [ -f "$FP16_DIR/$P.engine" ] || { echo "[WARN] no FP16 $P engine in $FP16_DIR"; continue; }
    for f in "$FP16_DIR/$P".engine "$FP16_DIR/${P}"_*; do
      [ -e "$f" ] && ln -sf "$(realpath "$f")" "$OUT/"
    done
    echo "[int8] $P: using the FP16 engine"
  done
fi

python scripts/trt_verify.py --engine_dir "$OUT" --onnx_dir "$ONNX_DIR" | tee "$OUT/verify.txt"
python scripts/trt_report.py --engine_dir "$OUT" --onnx_dir "$ONNX_DIR" | tee "$OUT/report.txt"
