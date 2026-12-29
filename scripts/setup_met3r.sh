#!/usr/bin/env bash
# One-time setup of the MEt3R container (run INSIDE it, as root). Safe to re-run: it repairs a
# broken install (e.g. "pytorch3d/_C...so: undefined symbol: ...c10_cuda_check_implementation...").
#
#   MEt3R needs torch >= 2.1 + pytorch3d + FeatUp, so it gets its own container instead of the
#   CompMVR one (torch 2.0.1, diffusers 0.25 would break with the newer huggingface-hub).
#   Base image: pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel (devel: pytorch3d compiles CUDA code)
#
#   bash scripts/setup_met3r.sh          # 20-40 min, mostly the pytorch3d build
#
# Why the steps below: met3r's setup.py lists pytorch3d and featup as git dependencies, so a plain
# "pip install git+.../met3r" builds them again inside pip's isolated build env, against the newest
# torch from PyPI, not the torch of this container -> the compiled .so files do not match the
# installed torch (the undefined-symbol error). So: torch is pinned with a constraints file,
# pytorch3d / FeatUp are compiled with --no-build-isolation (against the installed torch), and
# met3r itself is installed with --no-deps.
set -euo pipefail

apt-get update && apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0

export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.9"       # RTX 6000 Ada; builds only this GPU's kernels (faster)
export MAX_JOBS=${MAX_JOBS:-8}

# 1) torch of the image, pinned (restored if an earlier install replaced it)
TORCH=${TORCH:-2.4.1}
TV=${TV:-0.19.1}
CU=${CU:-cu121}
cur=$(python -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || echo none)
if [ "$cur" != "$TORCH" ]; then
  echo "[torch] found $cur, reinstalling $TORCH+$CU"
  pip install "torch==$TORCH" "torchvision==$TV" --index-url "https://download.pytorch.org/whl/$CU"
fi
# CUDA-13 libraries left by a newer torch (e.g. nvidia-cudnn-cu13) install into the same
# site-packages/nvidia/<lib>/ folders as the cu12 ones and overwrite them: torch then loads a
# CUDA-13 cuDNN that this driver cannot run (CUDNN_STATUS_NOT_INITIALIZED). Remove them and
# reinstall the cu12 packages torch pins, so their files are back.
cu13=$(pip list --format=freeze 2>/dev/null | grep -i -E '^nvidia-[a-z0-9-]*-cu13==' | cut -d= -f1 || true)
if [ -n "$cu13" ]; then
  echo "[cuda] removing CUDA-13 packages: $cu13"
  pip uninstall -y $cu13
  pip install --force-reinstall --no-deps \
    $(pip list --format=freeze 2>/dev/null | grep -i -E '^nvidia-[a-z0-9-]*-cu12==')
fi
python -c "
import torch
x = torch.randn(1, 3, 64, 64, device='cuda')
torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device='cuda'))
print('[cuda] torch', torch.__version__, 'cudnn', torch.backends.cudnn.version(), 'conv OK')"
printf "torch==%s\ntorchvision==%s\n" "$TORCH" "$TV" > /tmp/met3r_constraints.txt
C="-c /tmp/met3r_constraints.txt"

# 2) the pure-Python dependencies of met3r and FeatUp (never allowed to move torch)
pip install $C iopath roma matplotlib tqdm opencv-python scipy einops numpy jaxtyping \
  pytorch-lightning torchmetrics "pyglet<2" "timm==0.4.12" "huggingface-hub[torch]>=0.22" lpips \
  kornia omegaconf scikit-learn pillow

# 3) the two CUDA extensions, compiled against the installed torch
pip install $C --no-build-isolation --no-deps --force-reinstall \
  "git+https://github.com/facebookresearch/pytorch3d.git"
pip install $C --no-build-isolation --no-deps --force-reinstall \
  "git+https://github.com/mhamilton723/FeatUp"

# 4) met3r itself (its MASt3R/DUSt3R code comes with it), no dependency resolution
pip install $C --no-deps --force-reinstall "git+https://github.com/mohammadasim98/met3r"

python - <<EOF
import torch, pytorch3d, pytorch3d._C
assert torch.__version__.startswith("$TORCH"), torch.__version__
print("torch", torch.__version__, "cuda", torch.version.cuda, "| pytorch3d", pytorch3d.__version__, "OK")
EOF

echo; echo "=== download the weights (MASt3R from Hugging Face, DINO + FeatUp through torch.hub) ==="
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
python - <<'EOF'
import torch
from met3r import MEt3R
m = MEt3R(img_size=256, backbone="mast3r").cuda().eval()
x = torch.rand(2, 2, 3, 256, 256, device="cuda") * 2 - 1
with torch.no_grad():
    s, *_ = m(images=x)
print("MEt3R OK, random-pair scores:", s.tolist(), "(expected about 0.25-0.35)")
EOF
echo "caches: ~/.cache/huggingface (MASt3R), ~/.cache/torch/hub (FeatUp, DINO)"
