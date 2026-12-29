"""
check_equivalence.py

Checks that the inference optimizations do not change CompMVR's output.
Every variant is run on the same input with the same random seed (the VAE encoder samples
from the latent distribution), and its restored images are compared with the baseline's.

Variants
    baseline (repeat)   the baseline run a second time: the noise floor of the comparison
                        (should be 0 or close to it; anything the other variants show on top of
                        this comes from the optimization)
    sdpa_view_attn      view attention via F.scaled_dot_product_attention
    cpe_fp16            stage-1 CPE under fp16 autocast
    cudnn_benchmark     cuDNN picks conv algorithms by benchmarking
    merge_lora          LoRA merged into the base weights  (--check_merge, loads a 2nd model)
    all                 every optimization above together

Metrics (outputs mapped to [0, 1])
    psnr_vs_base   PSNR of the variant's output against the baseline output (higher = closer;
                   inf = identical). This is NOT quality against GT.
    max_abs / mean_abs   largest / mean absolute pixel difference
    emb_cos        cosine similarity of the CPE embedding with the fp32 one (cpe_fp16 variants)

Use real compressed frames (--input_dir) for this check; random noise is far from the
training distribution.

    PYTHONPATH=. python scripts/check_equivalence.py \
        --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
        --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
        --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
        --input_dir ./dataset/my_frames --crop --height 512 --width 512 --check_merge
"""

import os
import os.path as op
import sys
import csv
import copy
import argparse

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.CompMVR import CompMVR_test  # noqa: E402
from cpe.cpe import CPE  # noqa: E402
from opt_patches import set_sdpa_view_attention, cpe_embed  # noqa: E402
from profile_modules import add_model_args, add_input_args, make_input, check_unet_tiling  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    add_model_args(p)
    add_input_args(p)
    p.add_argument("--check_merge", action="store_true", default=False,
                   help="also compare a model loaded with --merge_and_unload_lora "
                        "(loads a second model, about +2.5 GB)")
    p.add_argument("--out_csv", type=str, default="results/profile/equivalence.csv")
    args = p.parse_args()
    if not args.use_inter:
        args.num_views = 1
    if args.merge_and_unload_lora:
        raise SystemExit("[ERROR] the baseline must be unmerged; use --check_merge to compare merging")
    return args


@torch.no_grad()
def run(model, comp, lq, lq01, seed, sdpa=False, cpe16=False, cudnn_bench=False):
    set_sdpa_view_attention(sdpa)
    torch.backends.cudnn.benchmark = cudnn_bench
    try:
        torch.manual_seed(seed)  # same VAE latent sample for every variant
        emb = cpe_embed(comp, lq01, fp16=cpe16)
        model._current_real_views = lq.shape[0]
        out = model(lq, emb)
        torch.cuda.synchronize()
    finally:
        set_sdpa_view_attention(False)
        torch.backends.cudnn.benchmark = False
    return (out.float() * 0.5 + 0.5).clamp(0, 1), emb.float()


def compare(out, ref):
    d = (out - ref).abs()
    mse = float((d ** 2).mean())
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)
    return psnr, float(d.max()), float(d.mean())


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("[ERROR] needs a CUDA GPU")
    device = torch.device("cuda")

    lq, lq01, src = make_input(args, device)
    V, _, H, W = lq.shape
    check_unet_tiling(args, H, W)
    print(f"[Input] {V}x3x{H}x{W} ({src})")

    model = CompMVR_test(args).to(device).eval()
    comp = CPE(3, 3, [64, 128, 256, 512], 4, "BR")
    comp.load_state_dict(torch.load(args.comp_path, map_location=device))
    comp.to(device).eval()

    merged = None
    if args.check_merge:
        margs = copy.copy(args)
        margs.merge_and_unload_lora = True
        merged = CompMVR_test(margs).to(device).eval()

    # warm-up (first cuDNN / kernel selection), not compared
    run(model, comp, lq, lq01, args.seed)

    ref_out, ref_emb = run(model, comp, lq, lq01, args.seed)
    variants = [
        ("baseline (repeat)", model, dict()),
        ("sdpa_view_attn", model, dict(sdpa=True)),
        ("cpe_fp16", model, dict(cpe16=True)),
        ("cudnn_benchmark", model, dict(cudnn_bench=True)),
    ]
    if merged is not None:
        variants.append(("merge_lora", merged, dict()))
    variants.append(("all", merged if merged is not None else model,
                     dict(sdpa=True, cpe16=True, cudnn_bench=True)))

    rows = []
    print(f"\n{'variant':<20}{'psnr_vs_base dB':>17}{'max_abs':>11}{'mean_abs':>12}{'emb_cos':>10}")
    print("-" * 70)
    for name, m, kw in variants:
        out, emb = run(m, comp, lq, lq01, args.seed, **kw)
        psnr, mx, mean = compare(out, ref_out)
        emb_cos = float(F.cosine_similarity(emb.flatten(1), ref_emb.flatten(1), dim=1).mean())
        rows.append([name, psnr, mx, mean, emb_cos])
        print(f"{name:<20}{psnr:>17.2f}{mx:>11.5f}{mean:>12.6f}{emb_cos:>10.6f}")

    os.makedirs(op.dirname(op.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["variant", "psnr_vs_base_db", "max_abs", "mean_abs", "emb_cos",
                     "views", "H", "W", "input"])
        for r in rows:
            wr.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.6f}", f"{r[3]:.7f}", f"{r[4]:.6f}",
                         V, H, W, src])
    print(f"\n[Saved] {args.out_csv}")
    print("Read psnr_vs_base relative to 'baseline (repeat)': that row is the noise floor.")


if __name__ == "__main__":
    main()
