"""
torch_eval.py

PyTorch reference run for the full-resolution evaluation (CompMVR container). Restores every
frame of the selected sequences (validset_v2 or the paper testset) with CompMVR_test, following the protocol in
eval_common.py, and saves results/eval/<method>/<sequence>/frame_XXXX.png (before the color fix;
eval_metrics.py applies the same AdaIN color fix as main_test.py) plus a timing CSV.

Differences from the released inference code, all needed for this protocol:
  * CompMVR_test._gaussian_weights is patched at runtime to accept its out_ch argument
    (the released code fails in the tiled UNet path); the computation is unchanged
  * VAE tiling off (tile sizes set larger than any frame), as in the TensorRT pipeline
  * frames padded by edge repetition to eval_common.padded_size, output cropped back

    PYTHONPATH=. python scripts/torch_eval.py \
        --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
        --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
        --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
        --method pytorch_fp16                    # original setting
    ... --testset_root ./dataset/testset --dataset Free   # paper testset -> results/eval_Free/
    ... --method pytorch_fp16_opt --opt          # + merged LoRA, SDPA, CPE fp16, cuDNN benchmark
    ... --method pytorch_paper --as_paper        # exactly scripts/inference.py: no padding, the repo's
                                                 # VAE tiling sizes (1024 / 224) kept
"""

import os
import os.path as op
import sys
import csv
import time
import argparse
from math import exp, sqrt, pi

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.CompMVR import CompMVR_test  # noqa: E402
from cpe.cpe import CPE  # noqa: E402
from opt_patches import set_sdpa_view_attention, cpe_embed  # noqa: E402
from profile_modules import add_model_args  # noqa: E402
from eval_common import (add_data_args, sequences_from_args, chunks, padded_size,  # noqa: E402
                         unet_plan, load_chunk, out_path, save_png, frame_hw)


def _gaussian_weights_fixed(self, tile_width, tile_height, nbatches, out_ch=None):
    """CompMVR_test._gaussian_weights with the out_ch parameter its callers pass."""
    var = 0.01
    midpoint = (tile_width - 1) / 2
    x_probs = [exp(-(x - midpoint) ** 2 / (tile_width ** 2) / (2 * var)) / sqrt(2 * pi * var)
               for x in range(tile_width)]
    midpoint = tile_height / 2
    y_probs = [exp(-(y - midpoint) ** 2 / (tile_height ** 2) / (2 * var)) / sqrt(2 * pi * var)
               for y in range(tile_height)]
    weights = np.outer(y_probs, x_probs)
    if out_ch is None:
        out_ch = 8 if self.use_spatial_r else self.unet.config.in_channels
    return torch.tile(torch.tensor(weights, device=self.device), (nbatches, out_ch, 1, 1))


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    add_data_args(p)
    p.add_argument("--method", default="pytorch_fp16", help="output folder name")
    p.add_argument("--opt", action="store_true",
                   help="merged LoRA + SDPA view attention + CPE fp16 + cuDNN benchmark")
    p.add_argument("--as_paper", action="store_true",
                   help="like scripts/inference.py: no edge padding (the UNet sees the latent as is) "
                        "and VAE tiling at the given --vae_*_tiled_size (defaults 1024 / 224)")
    p.add_argument("--max_chunks", type=int, default=0, help="stop after this many (0: all)")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()
    if not args.use_inter:
        args.num_views = 1
    V = args.num_views
    if not args.as_paper:
        args.vae_encoder_tiled_size = args.vae_decoder_tiled_size = 1 << 16   # VAE tiling off
    if args.opt:
        args.merge_and_unload_lora = True

    CompMVR_test._gaussian_weights = _gaussian_weights_fixed
    model = CompMVR_test(args).cuda().eval()
    comp = CPE(3, 3, [64, 128, 256, 512], 4, "BR")
    comp.load_state_dict(torch.load(args.comp_path, map_location="cuda"))
    comp.cuda().eval()
    set_sdpa_view_attention(args.opt)
    torch.backends.cudnn.benchmark = args.opt
    to_pil = transforms.ToPILImage()

    seqs = sequences_from_args(args)
    if not seqs:
        raise SystemExit("[ERROR] no sequences found; check --comp_root/--gt_root/--codecs/--qps")
    n_frames = sum(len(s["frames"]) for s in seqs)
    print(f"[Eval] {args.method}: {len(seqs)} sequences, {n_frames} frames, opt={args.opt}")

    tdir = op.join(args.out_root, args.method)
    os.makedirs(tdir, exist_ok=True)
    tcsv = open(op.join(tdir, "timing.csv"), "a", newline="")
    tw = csv.writer(tcsv)
    if tcsv.tell() == 0:
        tw.writerow(["sequence", "chunk", "H", "W", "Hp", "Wp", "tiles", "real_frames", "seconds"])

    done = 0
    for s in seqs:
        for ci, (cf, real) in enumerate(chunks(s["frames"], V)):
            outs = [out_path(args.out_root, args.method, s["name"], n) for n, _, _ in cf[:real]]
            if args.skip_existing and all(op.exists(o) for o in outs):
                continue
            H0, W0 = frame_hw(cf[0][1], s["resize8"])    # header only
            Hp, Wp = (H0, W0) if args.as_paper else padded_size(H0, W0)
            _, _, grid = unet_plan(Hp, Wp)
            lq01_np, (H, W) = load_chunk(cf, Hp, Wp, s["resize8"])
            lq01 = torch.from_numpy(lq01_np).cuda()
            lq = lq01 * 2.0 - 1.0

            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                torch.manual_seed(args.seed)
                emb = cpe_embed(comp, lq01, fp16=args.opt)
                model._current_real_views = real
                out = model(lq, emb)
            torch.cuda.synchronize()
            dt = time.time() - t0

            for v in range(real):
                img = to_pil((out[v, :, :H, :W].float() * 0.5 + 0.5).cpu())   # like main_test.py
                save_png(np.asarray(img), outs[v])
            tw.writerow([s["name"], ci, H, W, Hp, Wp, len(grid) if grid else 1, real, f"{dt:.4f}"])
            tcsv.flush()
            done += 1
            print(f"  {s['name']} chunk {ci}: {W}x{H} (pad {Wp}x{Hp}, "
                  f"{len(grid) if grid else 1} UNet call(s)) {dt:.2f} s")
            if args.max_chunks and done >= args.max_chunks:
                print("[Eval] stopped at --max_chunks")
                return
    tcsv.close()
    print(f"[Done] {tdir}")


if __name__ == "__main__":
    main()
