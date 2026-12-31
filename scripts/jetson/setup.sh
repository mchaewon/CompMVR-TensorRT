#!/usr/bin/env bash
# Jetson Orin (JetPack 6.x): check the TensorRT stack, install the few Python packages the
# TensorRT pipeline needs (no PyTorch), and switch to the fastest power mode for measurements.
#   bash scripts/jetson/setup.sh
set -euo pipefail

echo "=== system ==="
head -1 /etc/nv_tegra_release || true
dpkg -l 2>/dev/null | awk '/nvidia-jetpack |tensorrt /{print $2, $3}' | head -3
free -h | head -2
df -h / | tail -1

echo; echo "=== python packages ==="
python3 -c "import tensorrt as trt; print('tensorrt', trt.__version__)" \
  || { echo "[ERROR] TensorRT Python bindings missing: sudo apt install nvidia-jetpack (or python3-libnvinfer)"; exit 1; }
# JetPack may come without pip; numpy < 2 because JetPack's TensorRT Python module is built on numpy 1.x
python3 -m pip --version >/dev/null 2>&1 || { sudo apt-get update && sudo apt-get install -y python3-pip; }
python3 -m pip install --user polygraphy pillow "numpy<2"
command -v trtexec >/dev/null || echo "[info] trtexec is at /usr/src/tensorrt/bin/trtexec (the scripts find it there)"

echo; echo "=== power mode: fastest (MAXN / MAXN_SUPER) ==="
MODE=$(grep -E "POWER_MODEL ID=[0-9]+ NAME=[A-Z_]*MAXN" /etc/nvpmodel.conf | tail -1 | sed -E 's/.*ID=([0-9]+).*/\1/' || true)
if [ -n "$MODE" ]; then
  echo "setting nvpmodel -m $MODE (if it asks to reboot, answer yes and run this script again)"
  sudo nvpmodel -m "$MODE"
else
  echo "[WARN] no MAXN mode found in /etc/nvpmodel.conf; current mode:"
fi
sudo nvpmodel -q
sudo jetson_clocks
echo; echo "Optional, frees ~0.7 GB during the engine build:  sudo systemctl isolate multi-user.target"
echo "(desktop back: sudo systemctl isolate graphical.target)"
