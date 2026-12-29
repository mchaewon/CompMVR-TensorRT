"""
compare_precision.py

How much of the TensorRT FP16 difference is just FP16? Runs, on the same input frames and seed
as the ONNX export reference (onnx_export/<...>/reference/pipeline.npz):

    pytorch_fp32_rerun   FP32, merged LoRA: the same setting as the reference itself
                         -> run-to-run noise floor of the comparison
    pytorch_fp16_base    FP16, the original inference setting (LoRA not merged)
    pytorch_fp16_opt     FP16 + merged LoRA + SDPA view attention + CPE fp16 + cuDNN benchmark
    tensorrt_fp16        the image saved by scripts/trt_verify.py (chain_img.npy)

and compares each with two FP32 references:
    vs fp32 original     original inference path (VAE latent sampled with the seed)
    vs fp32 export graph export graph (latent mean); TensorRT runs this graph
If TensorRT FP16 is about as far from FP32 as PyTorch FP16 is, TensorRT adds no error of its own.

Run in the CompMVR container:
    PYTHONPATH=. python scripts/compare_precision.py \
        --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
        --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
        --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
        --onnx_dir onnx_export/4x512x512 --trt_img trt_engines/4x512x512/fp16/chain_img.npy
"""

import os
import os.path as op
import sys
import csv
import copy
import argparse

import numpy as np
import torch

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.CompMVR import CompMVR_test  # noqa: E402
from cpe.cpe import CPE  # noqa: E402
from opt_patches import set_sdpa_view_attention, cpe_embed  # noqa: E402
from profile_modules import add_model_args  # noqa: E402


def psnr_pm1(a, b):
    """PSNR of two [-1,1] images, measured in [0,1]."""
    mse = float(np.mean(((a.astype(np.float64) - b.astype(np.float64)) * 0.5) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def mean_levels(a, b):
    """Mean absolute difference in 8-bit gray levels."""
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64)) * 0.5 * 255.0))


def build(args, precision, merge):
    a = copy.copy(args)
    a.mixed_precision, a.merge_and_unload_lora = precision, merge
    return CompMVR_test(a).cuda().eval()


@torch.no_grad()
def run(model, comp, lq, lq01, seed, sdpa=False, cpe16=False, cudnn_bench=False):
    set_sdpa_view_attention(sdpa)
    torch.backends.cudnn.benchmark = cudnn_bench
    try:
        torch.manual_seed(seed)  # same order of random calls as export_onnx.py
        emb = cpe_embed(comp, lq01, fp16=cpe16)
        model._current_real_views = lq.shape[0]
        out = model(lq, emb).float()
        torch.cuda.synchronize()
    finally:
        set_sdpa_view_attention(False)
        torch.backends.cudnn.benchmark = False
    return out.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    p.add_argument("--onnx_dir", default="onnx_export/4x512x512")
    p.add_argument("--trt_img", default="trt_engines/4x512x512/fp16/chain_img.npy")
    p.add_argument("--out_csv", default="results/profile/precision.csv")
    args = p.parse_args()
    if not args.use_inter:
        args.num_views = 1

    ref = np.load(op.join(args.onnx_dir, "reference", "pipeline.npz"))
    lq01 = torch.from_numpy(ref["lq01"]).cuda()
    lq = torch.from_numpy(ref["lq"]).cuda()
    refs = {"fp32 original": ref["img_orig"], "fp32 export graph": ref["img"]}
    print(f"[Input] {tuple(lq.shape)} from {args.onnx_dir}/reference/pipeline.npz, seed {args.seed}")

    comp = CPE(3, 3, [64, 128, 256, 512], 4, "BR")
    comp.load_state_dict(torch.load(args.comp_path, map_location="cuda"))
    comp.cuda().eval()

    outs = {}
    m = build(args, "fp32", merge=True)
    outs["pytorch_fp32_rerun"] = run(m, comp, lq, lq01, args.seed)
    del m
    torch.cuda.empty_cache()

    m = build(args, "fp16", merge=False)
    outs["pytorch_fp16_base"] = run(m, comp, lq, lq01, args.seed)
    del m
    torch.cuda.empty_cache()

    m = build(args, "fp16", merge=True)
    run(m, comp, lq, lq01, args.seed, sdpa=True, cpe16=True, cudnn_bench=True)  # cuDNN warm-up
    outs["pytorch_fp16_opt"] = run(m, comp, lq, lq01, args.seed, sdpa=True, cpe16=True, cudnn_bench=True)
    del m
    torch.cuda.empty_cache()

    if op.exists(args.trt_img):
        outs["tensorrt_fp16"] = np.load(args.trt_img).astype(np.float32)
    else:
        print(f"[WARN] {args.trt_img} not found: run scripts/trt_verify.py first (it saves chain_img.npy)")

    rows = []
    head = f"{'output':<22}" + "".join(f"{'vs ' + k + ' (dB)':>27}" for k in refs) + f"{'mean diff vs fp32 orig':>24}"
    print("\n" + head)
    print("-" * len(head))
    for name, out in outs.items():
        ps = [psnr_pm1(out, r) for r in refs.values()]
        lv = mean_levels(out, refs["fp32 original"])
        rows.append([name] + [f"{x:.2f}" for x in ps] + [f"{lv:.3f}"])
        print(f"{name:<22}" + "".join(f"{x:>27.2f}" for x in ps) + f"{lv:>17.3f} levels")
    if "tensorrt_fp16" in outs:
        print(f"\ntensorrt_fp16 vs pytorch_fp16_opt: {psnr_pm1(outs['tensorrt_fp16'], outs['pytorch_fp16_opt']):.2f} dB")
        print(f"tensorrt_fp16 vs pytorch_fp16_base: {psnr_pm1(outs['tensorrt_fp16'], outs['pytorch_fp16_base']):.2f} dB")
    print("\nlevels = mean |difference| in 8-bit gray levels (1 level = 1/255).")

    os.makedirs(op.dirname(op.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["output"] + [f"psnr_vs_{k.replace(' ', '_')}_db" for k in refs] + ["mean_levels_vs_fp32_original"])
        wr.writerows(rows)
    print(f"[Saved] {args.out_csv}")


if __name__ == "__main__":
    main()
