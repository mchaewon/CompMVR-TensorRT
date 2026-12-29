"""
export_onnx.py

Exports CompMVR inference to ONNX as four parts, and saves PyTorch reference inputs/outputs
so the ONNX files can be checked with ONNX Runtime alone (scripts/verify_onnx.py), on this
server or on a Mac.

    cpe      lq01 (V,3,H,W) [0,1]   -> emb  (V, H/8*W/8, 1024)    CPE + proj
    encoder  lq   (V,3,H,W) [-1,1]  -> z (V,4,h,w), z_unet (V,8,h,w)
                                       VAE encoder (mean of the latent distribution)
                                       + artifact estimator + r_spatial_adapter
    unet     z_unet, emb            -> eps (V,4,h,w)               UNet + LoRA + view modules
    decoder  x0   (V,4,h,w)         -> img (V,3,H,W) [-1,1]        VAE decoder
  between unet and decoder (Python, 1 line): x0 = (z - sqrt(1-a_t) eps) / sqrt(a_t)

What the export graph changes compared with scripts/inference.py (all inference-only):
  * LoRA merged into the weights, everything in fp32 (precision is chosen later, in TensorRT)
  * VAE encoder/decoder called directly, not through the tiled-VAE hook (VAEHook)
  * latent_dist.mode() (the mean) instead of latent_dist.sample(): the graph is deterministic
  * attention as matmul + softmax (MatmulAttnProcessor from export_attention.py for the
    diffusers attention, the original view attention): the torch 2.0 exporter has no ONNX
    mapping for scaled_dot_product_attention, and diffusers' default processor would bake an
    attention-matrix-sized constant into the file (baddbmm input); TensorRT fuses the plain
    matmul-softmax-matmul pattern into its own attention kernels again
  * view modules attached permanently (hooks registered once, not per call)
  * the one-step DDPM update written out as the formula above (checked against
    scheduler.step); UNet tiling stays outside the graphs (shapes are fixed per export)
The script prints how far the export graph's output is from the original inference output.

    PYTHONPATH=. python scripts/export_onnx.py \
        --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
        --comp_path ./checkpoints/CPE.pth --compmvr_path ./checkpoints/CompMVR.pkl \
        --lora_rank 16 --timestep 499 --use_intra --use_inter --num_views 4 --use_spatial_r \
        --input_dir <frames> --crop --height 512 --width 512
Output: onnx_export/<V>x<H>x<W>/{cpe,encoder,unet,decoder}/model.onnx(+.data),
        reference/*.npz, manifest.json

--dynamic: image size, latent size and CPE token count become dynamic ONNX axes (the number of
views stays fixed), so one ONNX file serves every evaluation resolution. The graph is traced at
--height/--width, and a second reference is saved at --alt_height/--alt_width
(reference_alt/) to check that the dynamic graph is right at a size it was not traced at:
    python scripts/verify_onnx.py --onnx_dir <out> --ref reference_alt
Inputs must have H, W multiple of 8 and UNet inputs h, w multiple of 8 (eval_common.padded_size).
"""

import os
import os.path as op
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.CompMVR import CompMVR_test  # noqa: E402
from cpe.cpe import CPE  # noqa: E402
from opt_patches import set_sdpa_view_attention  # noqa: E402
from profile_modules import (add_model_args, add_input_args, make_input,  # noqa: E402
                             check_unet_tiling)
from onnx_utils import PART_IO, one_step_x0, export_part  # noqa: E402
from export_attention import MatmulAttnProcessor  # noqa: E402

PARTS = list(PART_IO)


# =========================
# Export-ready parts
# =========================
class CPEPart(nn.Module):
    def __init__(self, comp, proj):
        super().__init__()
        self.comp, self.proj = comp, proj

    def forward(self, lq01):
        return self.proj(self.comp.get_visual_embedding(lq01))


class EncoderPart(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vae = model.vae
        self.artifact_estimator = model.artifact_estimator
        self.r_spatial_adapter = model.r_spatial_adapter
        self.use_r = bool(model.use_intra and model.use_spatial_r
                          and model.r_spatial_adapter is not None)
        self.scaling = float(model.vae.config.scaling_factor)
        # VAE downsampling factor (8 for SD), as a Python int: the exporter needs pooling
        # kernel sizes as constants, and shape arithmetic inside forward() is traced as tensors
        self.down = 2 ** (len(model.vae.config.block_out_channels) - 1)

    def forward(self, lq):
        z = self.vae.encode(lq).latent_dist.mode() * self.scaling
        if not self.use_r:
            return z, z
        r = self.artifact_estimator(lq)  # (V,3,H,W)
        # adaptive_avg_pool2d to the latent size (H/8, W/8) == avg_pool 8x8, since H, W are
        # multiples of 8
        r_down = F.avg_pool2d(r, kernel_size=self.down, stride=self.down)
        return z, torch.cat([z, self.r_spatial_adapter(r_down)], dim=1)


class UNetPart(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.unet = model.unet
        self.register_buffer("t", model.timesteps.clone(), persistent=False)
        # The view modules run through forward hooks on the UNet, so they are not submodules of
        # the UNet. Registering them here makes their weights ONNX initializers; otherwise the
        # tracer bakes the frozen weights into the graph as Constant nodes.
        if model.use_inter:
            self.temporal_res_blocks = model.temporal_res_blocks
            self.view_attn_blocks = model.view_attn_blocks

    def forward(self, z_unet, emb):
        return self.unet(z_unet, self.t, encoder_hidden_states=emb).sample


class DecoderPart(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vae = model.vae
        self.scaling = float(model.vae.config.scaling_factor)

    def forward(self, x0):
        return self.vae.decode(x0 / self.scaling).sample.clamp(-1, 1)


def prepare_for_export(model):
    """Turn the loaded CompMVR_test into an export-ready graph (see the module docstring)."""
    for m in (model.vae.encoder, model.vae.decoder):   # undo the VAEHook wrappers
        if hasattr(m, "original_forward"):
            m.forward = m.original_forward
    for net in (model.unet, model.vae):                 # matmul + softmax attention, no baddbmm
        net.set_attn_processor(MatmulAttnProcessor())
    set_sdpa_view_attention(False)
    if model.use_inter:                                 # view modules, registered once
        model._remove_hooks()
        model._hooks_active = True
        model._register_hooks()


@torch.no_grad()
def run_parts(parts, lq, lq01, alpha):
    emb = parts["cpe"](lq01)
    z, z_unet = parts["encoder"](lq)
    eps = parts["unet"](z_unet, emb)
    x0 = one_step_x0(z, eps, alpha)
    img = parts["decoder"](x0)
    return dict(lq01=lq01, lq=lq, emb=emb, z=z, z_unet=z_unet, eps=eps, x0=x0, img=img)


def psnr01(a, b):
    """PSNR between two [-1,1] images, measured in [0,1]."""
    mse = float((((a - b) * 0.5) ** 2).mean())
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


# =========================
# Main
# =========================
def parse_args():
    p = argparse.ArgumentParser()
    add_model_args(p)
    add_input_args(p)
    p.add_argument("--parts", type=str, default=",".join(PARTS),
                   help=f"comma-separated subset of {PARTS} to export (reference data is saved for all)")
    p.add_argument("--out_dir", type=str, default=None,
                   help="default: onnx_export/<V>x<H>x<W>")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--dynamic", action="store_true", default=False,
                   help="dynamic H/W/token axes (one ONNX for all resolutions)")
    p.add_argument("--alt_height", type=int, default=384)
    p.add_argument("--alt_width", type=int, default=640)
    args = p.parse_args()
    if not args.use_inter:
        args.num_views = 1
    args.mixed_precision = "fp32"       # export in fp32; precision is a TensorRT build option
    args.merge_and_unload_lora = True   # LoRA folded into the weights
    parts = [s.strip() for s in args.parts.split(",") if s.strip()]
    bad = [s for s in parts if s not in PARTS]
    if bad:
        raise SystemExit(f"[ERROR] unknown part(s) {bad}; choose from {PARTS}")
    args.parts = parts
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("[ERROR] CompMVR_test places its modules on 'cuda'; run this on a CUDA GPU.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False

    lq, lq01, src = make_input(args, device)
    V, _, H, W = lq.shape
    t = args.latent_tiled_size
    if (H // 8) * (W // 8) > t * t:
        check_unet_tiling(args, H, W)  # stops with the explanation if tiling is still broken
        raise SystemExit(f"[ERROR] export one UNet tile at a time: use --height/--width with "
                         f"(H/8)*(W/8) <= {t * t} (e.g. --crop --height {8 * t} --width {8 * t})")
    out_dir = args.out_dir or op.join("onnx_export", f"{V}xdynamic" if args.dynamic else f"{V}x{H}x{W}")
    os.makedirs(op.join(out_dir, "reference"), exist_ok=True)
    print(f"[Input] {V}x3x{H}x{W} ({src}) -> {out_dir}")

    model = CompMVR_test(args).to(device).eval()
    comp = CPE(3, 3, [64, 128, 256, 512], 4, "BR")
    comp.load_state_dict(torch.load(args.comp_path, map_location=device))
    comp.to(device).eval()

    sched = model.noise_scheduler
    pred_type = sched.config.prediction_type
    if pred_type != "epsilon":
        raise SystemExit(f"[ERROR] scheduler prediction_type={pred_type}; one_step_x0 assumes 'epsilon'")
    t_step = int(model.timesteps.item())
    alpha = float(sched.alphas_cumprod[t_step])

    # ---- 1) original inference path (VAEHook, latent sample, SDPA attention), fp32 + merged LoRA
    with torch.no_grad():
        torch.manual_seed(args.seed)
        emb0 = comp.get_visual_embedding(lq01)
        model._current_real_views = V
        img_orig = model(lq, emb0).float()

    # ---- 2) export graph in PyTorch: the reference for the ONNX files
    prepare_for_export(model)
    parts = {"cpe": CPEPart(comp, model.proj).eval(), "encoder": EncoderPart(model).eval(),
             "unet": UNetPart(model).eval(), "decoder": DecoderPart(model).eval()}
    ref = run_parts(parts, lq, lq01, alpha)

    # checks: the formula vs scheduler.step, and the export graph vs the original path
    with torch.no_grad():
        x0_sched = sched.step(ref["eps"], model.timesteps, ref["z"], return_dict=True).prev_sample
    step_diff = float((x0_sched - ref["x0"]).abs().max())
    psnr_vs_orig = psnr01(ref["img"], img_orig)
    print(f"[Check] one_step_x0 vs scheduler.step: max |diff| = {step_diff:.2e}")
    print(f"[Check] export graph vs original inference (fp32): PSNR {psnr_vs_orig:.2f} dB "
          f"(latent mean instead of a random sample, matmul attention instead of SDPA)")

    # ---- 3) reference data for verify_onnx.py (numpy only)
    def npy(x):
        return x.detach().float().cpu().numpy()
    for name, (ins, outs) in PART_IO.items():
        np.savez(op.join(out_dir, "reference", f"{name}.npz"), **{k: npy(ref[k]) for k in ins + outs})
    np.savez(op.join(out_dir, "reference", "pipeline.npz"),
             lq01=npy(lq01), lq=npy(lq), img=npy(ref["img"]), img_orig=npy(img_orig))

    # ---- 4) ONNX export
    exported = {}
    for name in args.parts:
        ins = [ref[k] for k in PART_IO[name][0]]
        t0 = time.time()
        print(f"[Export] {name} ...", flush=True)
        path, mib = export_part(name, parts[name], ins, out_dir, opset=args.opset,
                                dynamic=args.dynamic)
        exported[name] = dict(path=op.relpath(path, out_dir), size_mib=round(mib, 1),
                              seconds=round(time.time() - t0, 1))
        print(f"[Export] {name}: {path} ({mib:.0f} MiB, {time.time() - t0:.0f} s)")

    # ---- 5) dynamic export: reference at a second size the graph was not traced at
    if args.dynamic:
        alt = argparse.Namespace(**vars(args))
        alt.height, alt.width, alt.crop = args.alt_height, args.alt_width, bool(args.input_dir)
        lq_a, lq01_a, src_a = make_input(alt, device)
        ref_a = run_parts(parts, lq_a, lq01_a, alpha)
        os.makedirs(op.join(out_dir, "reference_alt"), exist_ok=True)
        for name, (ins, outs) in PART_IO.items():
            np.savez(op.join(out_dir, "reference_alt", f"{name}.npz"),
                     **{k: npy(ref_a[k]) for k in ins + outs})
        np.savez(op.join(out_dir, "reference_alt", "pipeline.npz"),
                 lq01=npy(lq01_a), lq=npy(lq_a), img=npy(ref_a["img"]))
        print(f"[Saved] reference_alt at {tuple(lq_a.shape)} ({src_a})")

    manifest = dict(
        dynamic=args.dynamic,
        dynamic_batch_parts=(["cpe", "encoder", "decoder"] if args.dynamic else []),
        views=V, height=H, width=W, timestep=t_step, alpha_cumprod=alpha,
        scaling_factor=float(model.vae.config.scaling_factor), opset=args.opset,
        precision="fp32", merge_lora=True, latent="mode", attention="matmul+softmax",
        torch=torch.__version__, input=src,
        parts={k: dict(inputs=v[0], outputs=v[1],
                       shapes={n: list(ref[n].shape) for n in v[0] + v[1]})
               for k, v in PART_IO.items()},
        exported=exported,
        checks=dict(one_step_vs_scheduler_max_abs=step_diff,
                    export_graph_vs_original_psnr_db=psnr_vs_orig),
    )
    with open(op.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Saved] {op.join(out_dir, 'manifest.json')}")
    print(f"Next: python scripts/verify_onnx.py --onnx_dir {out_dir}")


if __name__ == "__main__":
    main()
