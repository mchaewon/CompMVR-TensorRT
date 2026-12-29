"""
profile_modules.py

Stage-wise latency / VRAM profiling of CompMVR inference (CompMVR_test + CPE).

It runs the same computation as CompMVR_test.forward() (diffusion/CompMVR.py), split into
stages, and measures each stage with CUDA events and the CUDA caching-allocator statistics:

    cpe_embed           Stage 1 CPE visual embedding  (comp.get_visual_embedding)
    artifact_estimator  CompressionArtifactEstimator   (--use_intra)
    vae_encode          VAE encoder (+ LoRA)           -> latent
    spatial_r_adapter   r_pred -> 4ch latent, concat   (--use_spatial_r)
    proj_embed          Linear 512 -> 1024 on the CPE tokens
    unet                UNet (+ LoRA, + view modules when --use_inter), one step
      inter:temporal_conv   Spatial3DResBlock calls inside the UNet  (sum, part of unet)
      inter:view_attn       ViewConsistency3DAttention calls inside the UNet (sum, part of unet)
    scheduler_step      one-step DDPM x0 estimate
    vae_decode          VAE decoder

Reference rows (not part of the sum):
    ref:unet_no_inter   the same UNet call with the view hooks removed
                        (unet - ref:unet_no_inter = cost of the multi-view modules)
    e2e                 comp.get_visual_embedding + model(lq, emb), timed as one block,
                        exactly as scripts/inference.py calls it

Run from the repository root (same as the other scripts):

    PYTHONPATH=. python scripts/profile_modules.py \
        --pretrained_model ./model_zoo/stable-diffusion-2-1-base \
        --comp_path ./checkpoints/CPE.pth \
        --compmvr_path ./checkpoints/CompMVR.pkl \
        --lora_rank 16 --timestep 499 \
        --use_intra --use_inter --num_views 4 --use_spatial_r \
        --height 512 --width 512 \
        --tag baseline_fp16 --out_csv results/profile/profile.csv

Optional:
    --input_dir DIR      use the first num_views real frames instead of random input
    --torch_profile      also run torch.profiler: op-level table + Chrome trace
    --merge_and_unload_lora / --mixed_precision fp32   compare variants (use a different --tag)

Inference optimizations (scripts/opt_patches.py, no retraining, original code untouched):
    --sdpa_view_attn     view attention via F.scaled_dot_product_attention
    --cpe_fp16           run the stage-1 CPE under fp16 autocast
    --cudnn_benchmark    let cuDNN benchmark conv algorithms for the fixed input shape
"""

import os
import os.path as op
import sys
import csv
import glob
import argparse
import datetime
import inspect
from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch
from torch.profiler import profile, record_function, ProfilerActivity

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.CompMVR import CompMVR_test  # noqa: E402
from cpe.cpe import CPE  # noqa: E402
from opt_patches import set_sdpa_view_attention, cpe_embed  # noqa: E402

MiB = 1024 ** 2


# =========================
# Args
# =========================
def add_model_args(p):
    """Model arguments: same names / defaults as scripts/inference.py."""
    p.add_argument("--pretrained_model", type=str, required=True)
    p.add_argument("--compmvr_path", type=str, required=True)
    p.add_argument("--comp_path", type=str, required=True)
    p.add_argument("--use_intra", action="store_true", default=False)
    p.add_argument("--use_inter", action="store_true", default=False)
    p.add_argument("--num_views", type=int, default=4)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--timestep", type=int, default=499)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--merge_and_unload_lora", action="store_true", default=False)
    p.add_argument("--use_r_2D", action="store_true", default=False)
    p.add_argument("--use_r_3D", action="store_true", default=False)
    p.add_argument("--use_spatial_r", action="store_true", default=False)
    p.add_argument("--use_vae_r", action="store_true", default=False)
    p.add_argument("--vae_decoder_tiled_size", type=int, default=224)
    p.add_argument("--vae_encoder_tiled_size", type=int, default=1024)
    p.add_argument("--latent_tiled_size", type=int, default=96)
    p.add_argument("--latent_tiled_overlap", type=int, default=32)
    p.add_argument("--seed", type=int, default=123)


def add_input_args(p):
    p.add_argument("--input_dir", type=str, default=None,
                   help="folder of frames; the first num_views frames are used. "
                        "If omitted, random input of --height x --width is used.")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--crop", action="store_true", default=False,
                   help="with --input_dir: center-crop the frames to --height x --width "
                        "(otherwise the frames are used at their own resolution)")


def parse_args():
    p = argparse.ArgumentParser()
    add_model_args(p)
    add_input_args(p)

    # --- inference optimizations (scripts/opt_patches.py) ---
    p.add_argument("--sdpa_view_attn", action="store_true", default=False)
    p.add_argument("--cpe_fp16", action="store_true", default=False)

    # --- profiling ---
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--tag", type=str, default="baseline")
    p.add_argument("--out_csv", type=str, default="results/profile/profile.csv")
    p.add_argument("--torch_profile", action="store_true", default=False)
    p.add_argument("--trace_dir", type=str, default="results/profile/traces")
    p.add_argument("--cudnn_benchmark", action="store_true", default=False)

    args = p.parse_args()
    if not args.use_inter:
        args.num_views = 1  # same rule as scripts/inference.py
    return args


# =========================
# Input
# =========================
def load_frame(path):
    """Same preprocessing as load_lq() in scripts/inference.py."""
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    img = np.array(Image.fromarray(img).resize((w - w % 8, h - h % 8), Image.LANCZOS))
    return torch.tensor(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def make_input(args, device):
    """Returns lq in [-1, 1] and lq01 in [0, 1], both (V, 3, H, W) float32."""
    V = args.num_views
    if args.input_dir:
        exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")
        files = sorted({f for e in exts for f in glob.glob(op.join(args.input_dir, e))})
        if not files:
            raise SystemExit(f"[ERROR] no images in {args.input_dir}")
        files = files[:V]
        while len(files) < V:          # pad like infer_multiview()
            files.append(files[-1])
        lq01 = torch.cat([load_frame(f) for f in files], dim=0)
        src = f"{len(set(files))} frame(s) from {args.input_dir}"
        if args.crop:
            full = tuple(lq01.shape[-2:])
            lq01 = center_crop(lq01, args.height, args.width)
            src += f", center crop {full[0]}x{full[1]} -> {args.height}x{args.width}"
    else:
        if args.height % 8 or args.width % 8:
            raise SystemExit("[ERROR] --height / --width must be multiples of 8")
        g = torch.Generator().manual_seed(args.seed)
        lq01 = torch.rand(V, 3, args.height, args.width, generator=g)
        src = "random input"
    lq01 = lq01.to(device)
    return lq01 * 2.0 - 1.0, lq01, src


def center_crop(x, height, width):
    """Center-crop a (N, C, H, W) tensor to height x width (multiples of 8)."""
    if height % 8 or width % 8:
        raise SystemExit("[ERROR] --height / --width must be multiples of 8")
    H, W = x.shape[-2:]
    if height > H or width > W:
        raise SystemExit(f"[ERROR] crop {height}x{width} is larger than the frames ({H}x{W})")
    top, left = (H - height) // 2, (W - width) // 2
    return x[..., top:top + height, left:left + width].contiguous()


def tiling_bug_fixed():
    """True once CompMVR_test._gaussian_weights accepts the out_ch argument it is called with."""
    return "out_ch" in inspect.signature(CompMVR_test._gaussian_weights).parameters


def check_unet_tiling(args, H, W):
    """CompMVR_test tiles the UNet when the latent is larger than latent_tiled_size^2.
    In the released code that path calls _gaussian_weights(..., out_ch=4), but
    _gaussian_weights() has no out_ch parameter, so it fails. Stop early with a clear message
    unless the function has been fixed."""
    h, w = H // 8, W // 8
    t = args.latent_tiled_size
    if h * w > t * t:
        if tiling_bug_fixed():
            print(f"[Info] latent {h}x{w} > {t}x{t}: the UNet runs tiled "
                  f"(tile {t}, overlap {args.latent_tiled_overlap})")
            return
        raise SystemExit(
            f"[ERROR] latent {h}x{w} > latent_tiled_size^2 ({t}x{t}): the UNet tiling path "
            f"(CompMVR_test._tiled_unet_forward) would run, and it currently fails because "
            f"_gaussian_weights() has no 'out_ch' parameter. Use an input with "
            f"(H/8)*(W/8) <= {t * t} (e.g. 768x768 or smaller; for real frames add --crop), "
            f"or fix _gaussian_weights first (add 'out_ch=None' to its parameters).")


# =========================
# Timers
# =========================
def _event():
    return torch.cuda.Event(enable_timing=True)


class StageTimer:
    """CUDA-event latency + peak allocated memory per stage.

    peak_alloc  : max torch.cuda.memory_allocated during the stage (weights + activations)
    extra_alloc : peak_alloc - memory allocated when the stage started
                  (activation / workspace memory this stage needs on top of what is held)
    The allocator statistics are host-side, so they need no synchronize; the event times are
    read in flush(), after the caller has synchronized.
    """

    def __init__(self, device):
        self.device = device
        self.pending = []

    @contextmanager
    def __call__(self, name):
        torch.cuda.reset_peak_memory_stats(self.device)
        before = torch.cuda.memory_allocated(self.device)
        s, e = _event(), _event()
        s.record()
        with record_function(name):
            yield
        e.record()
        peak = torch.cuda.max_memory_allocated(self.device)
        self.pending.append((name, s, e, peak, peak - before))

    def flush(self):
        out = [(n, s.elapsed_time(e), peak, extra) for n, s, e, peak, extra in self.pending]
        self.pending = []
        return out


class ModuleCallTimer:
    """Sums the GPU time of every call of the given modules (pre/post forward hooks)."""

    def __init__(self, modules):
        self.enabled = False
        self.stack, self.pairs, self.handles = [], [], []
        for m in modules:
            self.handles.append(m.register_forward_pre_hook(self._pre))
            self.handles.append(m.register_forward_hook(self._post))

    def _pre(self, module, inp):
        if self.enabled:
            e = _event()
            e.record()
            self.stack.append(e)

    def _post(self, module, inp, out):
        if self.enabled:
            e = _event()
            e.record()
            self.pairs.append((self.stack.pop(), e))

    def collect(self):
        total = sum(s.elapsed_time(e) for s, e in self.pairs)
        n = len(self.pairs)
        self.pairs, self.stack = [], []
        return total, n

    def remove(self):
        for h in self.handles:
            h.remove()


# =========================
# Staged forward (mirrors CompMVR_test.forward)
# =========================
@torch.no_grad()
def staged_forward(model, comp, lq, lq01, T, ref_no_inter=True, cpe_fp16=False):
    wd = model.weight_dtype

    with T("cpe_embed"):
        emb = cpe_embed(comp, lq01, fp16=cpe_fp16)

    with T("artifact_estimator"):
        r_pred = model.artifact_estimator(lq.to(wd)) if model.use_intra else None

    if model.use_inter:
        model._hooks_active = True
        model._register_hooks()

    with T("vae_encode"):
        lq_latent = (model.vae.encode(lq.to(wd)).latent_dist.sample()
                     * model.vae.config.scaling_factor)

    with T("spatial_r_adapter"):
        if model.use_spatial_r and r_pred is not None and model.r_spatial_adapter is not None:
            r_down = torch.nn.functional.adaptive_avg_pool2d(
                r_pred, (lq_latent.shape[2], lq_latent.shape[3]))
            r_latent = model.r_spatial_adapter(r_down.to(wd))
            lq_latent_unet = torch.cat([lq_latent, r_latent], dim=1)
        else:
            lq_latent_unet = lq_latent

    with T("proj_embed"):
        visual_embeds = model._build_visual_embeds(lq.to(wd), emb).to(model.unet.dtype)

    _, _, h, w = lq_latent.size()
    tile_size, tile_overlap = model.args.latent_tiled_size, model.args.latent_tiled_overlap

    def run_unet():
        if h * w <= tile_size * tile_size:
            return model.unet(lq_latent_unet, model.timesteps,
                              encoder_hidden_states=visual_embeds).sample
        return model._tiled_unet_forward(lq_latent_unet, visual_embeds,
                                         tile_size, tile_overlap, h, w)

    with T("unet"):
        model_pred = run_unet()

    if model.use_inter:
        model._hooks_active = False
        model._remove_hooks()
        if ref_no_inter:
            with T("ref:unet_no_inter"):
                run_unet()

    with T("scheduler_step"):
        x_denoised = model.noise_scheduler.step(
            model_pred, model.timesteps, lq_latent, return_dict=True).prev_sample

    with T("vae_decode"):
        out = model.vae.decode(
            x_denoised.to(wd) / model.vae.config.scaling_factor).sample.clamp(-1, 1)

    return out


@torch.no_grad()
def e2e_forward(model, comp, lq, lq01, cpe_fp16=False):
    """What infer_multiview() in scripts/inference.py does per chunk."""
    emb = cpe_embed(comp, lq01, fp16=cpe_fp16)
    model._current_real_views = lq.shape[0]
    return model(lq, emb)


# =========================
# Reporting
# =========================
def param_mib(module):
    if module is None:
        return 0.0
    n = sum(p.numel() * p.element_size() for p in module.parameters())
    n += sum(b.numel() * b.element_size() for b in module.buffers())
    return n / MiB


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(mean=a.mean(), median=np.median(a), p90=np.percentile(a, 90), std=a.std())


def print_table(rows, e2e, V):
    head = f"{'stage':<26}{'mean ms':>10}{'median':>10}{'p90':>10}{'std':>8}{'share':>8}" \
           f"{'peak MiB':>11}{'extra MiB':>11}"
    print("\n" + head)
    print("-" * len(head))
    staged_sum = sum(r["mean"] for r in rows if r["in_sum"])
    for r in rows:
        share = f"{100 * r['mean'] / staged_sum:6.1f}%" if r["in_sum"] or r["nested"] else "     -"
        print(f"{r['label']:<26}{r['mean']:>10.2f}{r['median']:>10.2f}{r['p90']:>10.2f}"
              f"{r['std']:>8.2f}{share:>8}{r['peak']:>11.0f}{r['extra']:>11.0f}")
    print("-" * len(head))
    print(f"{'sum of stages':<26}{staged_sum:>10.2f}")
    print(f"{'e2e (one block)':<26}{e2e['mean']:>10.2f}{e2e['median']:>10.2f}{e2e['p90']:>10.2f}"
          f"{e2e['std']:>8.2f}{'':>8}{e2e['peak']:>11.0f}")
    print(f"\nthroughput: {1000.0 * V / e2e['mean']:.2f} frames/s  "
          f"({V} views per call, {e2e['mean'] / V:.1f} ms/frame)")


# =========================
# Main
# =========================
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("[ERROR] CompMVR_test places its modules on 'cuda'; run this on a CUDA GPU.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # input first, so an unsupported size stops before the (slow) model loading
    lq, lq01, src = make_input(args, device)
    V, _, H, W = lq.shape
    check_unet_tiling(args, H, W)

    # ---------- load (same as load_models() in scripts/inference.py) ----------
    set_sdpa_view_attention(args.sdpa_view_attn)
    model = CompMVR_test(args).to(device).eval()
    comp = CPE(3, 3, [64, 128, 256, 512], 4, "BR")
    comp.load_state_dict(torch.load(args.comp_path, map_location=device))
    comp.to(device).eval()
    torch.cuda.synchronize()
    weights_alloc = torch.cuda.memory_allocated(device) / MiB

    gpu = torch.cuda.get_device_name(device)
    print(f"[Env] {gpu} | torch {torch.__version__} | CUDA {torch.version.cuda} | "
          f"cudnn.benchmark={args.cudnn_benchmark}")
    print(f"[Cfg] tag={args.tag} | {args.mixed_precision} | merge_lora={args.merge_and_unload_lora} | "
          f"intra={args.use_intra} inter={args.use_inter} spatial_r={args.use_spatial_r} | "
          f"sdpa_view_attn={args.sdpa_view_attn} cpe_fp16={args.cpe_fp16} | "
          f"input {V}x3x{H}x{W} ({src})")

    # ---------- static memory per component ----------
    inter_mods = [model.temporal_res_blocks, model.view_attn_blocks] if model.use_inter else []
    comp_mem = {
        "cpe (fp32)": param_mib(comp),
        "vae": param_mib(model.vae),
        "unet (incl. LoRA)": param_mib(model.unet),
        "inter modules": sum(param_mib(m) for m in inter_mods),
        "artifact_est + adapters + proj": param_mib(model.artifact_estimator)
        + param_mib(model.r_spatial_adapter) + param_mib(model.proj),
    }
    print("\n[Weights] parameter + buffer memory")
    for k, v in comp_mem.items():
        print(f"  {k:<32}{v:>9.1f} MiB")
    print(f"  {'allocated after loading':<32}{weights_alloc:>9.1f} MiB")

    # ---------- staged timing ----------
    T = StageTimer(device)
    temporal_t = ModuleCallTimer(list(model.temporal_res_blocks)) if model.use_inter else None
    attn_t = ModuleCallTimer(list(model.view_attn_blocks)) if model.use_inter else None

    stage_vals, inter_vals = {}, {"inter:temporal_conv": [], "inter:view_attn": []}
    inter_calls = {}
    for it in range(args.warmup + args.iters):
        for t in (temporal_t, attn_t):
            if t:
                t.enabled = True
        staged_forward(model, comp, lq, lq01, T, cpe_fp16=args.cpe_fp16)
        torch.cuda.synchronize()
        recs = T.flush()
        if temporal_t:
            (tt, nt), (ta, na) = temporal_t.collect(), attn_t.collect()
        if it < args.warmup:
            continue
        for name, ms, peak, extra in recs:
            d = stage_vals.setdefault(name, {"ms": [], "peak": 0.0, "extra": 0.0})
            d["ms"].append(ms)
            d["peak"] = max(d["peak"], peak / MiB)
            d["extra"] = max(d["extra"], extra / MiB)
        if temporal_t:
            inter_vals["inter:temporal_conv"].append(tt)
            inter_vals["inter:view_attn"].append(ta)
            inter_calls = {"inter:temporal_conv": nt, "inter:view_attn": na}
    for t in (temporal_t, attn_t):
        if t:
            t.remove()

    # ---------- e2e timing ----------
    e2e_ms, e2e_peak = [], 0.0
    for it in range(args.warmup + args.iters):
        torch.cuda.reset_peak_memory_stats(device)
        s, e = _event(), _event()
        s.record()
        e2e_forward(model, comp, lq, lq01, cpe_fp16=args.cpe_fp16)
        e.record()
        torch.cuda.synchronize()
        if it >= args.warmup:
            e2e_ms.append(s.elapsed_time(e))
            e2e_peak = max(e2e_peak, torch.cuda.max_memory_allocated(device) / MiB)
    e2e = dict(summarize(e2e_ms), peak=e2e_peak)

    # ---------- table ----------
    rows = []
    for name, d in stage_vals.items():
        is_ref = name.startswith("ref:")
        rows.append(dict(label=name, stage=name, in_sum=not is_ref, nested=False,
                         peak=d["peak"], extra=d["extra"], **summarize(d["ms"])))
        if name == "unet" and model.use_inter:
            for k, v in inter_vals.items():
                rows.append(dict(label=f"  {k} (x{inter_calls.get(k, 0)})", stage=k,
                                 in_sum=False, nested=True, peak=float("nan"),
                                 extra=float("nan"), **summarize(v)))
    print_table(rows, e2e, V)
    if model.use_inter and "ref:unet_no_inter" in stage_vals:
        d_unet = np.mean(stage_vals["unet"]["ms"]) - np.mean(stage_vals["ref:unet_no_inter"]["ms"])
        print(f"multi-view modules cost (unet - ref:unet_no_inter): {d_unet:.2f} ms")

    # ---------- CSV ----------
    os.makedirs(op.dirname(op.abspath(args.out_csv)), exist_ok=True)
    header = ["time", "tag", "gpu", "torch", "precision", "merge_lora", "intra",
              "inter", "spatial_r", "sdpa_view_attn", "cpe_fp16", "cudnn_benchmark",
              "views", "H", "W", "warmup", "iters",
              "stage", "mean_ms", "median_ms", "p90_ms", "std_ms",
              "peak_alloc_mib", "extra_alloc_mib"]
    if op.exists(args.out_csv):
        with open(args.out_csv, newline="") as f:
            old_header = next(csv.reader(f), [])
        if old_header != header:  # CSV from an older version of this script
            root, ext = op.splitext(args.out_csv)
            args.out_csv = f"{root}_v2{ext}"
            print(f"[WARN] existing CSV has different columns; writing to {args.out_csv}")
    new_file = not op.exists(args.out_csv)
    meta = [datetime.datetime.now().isoformat(timespec="seconds"), args.tag, gpu,
            torch.__version__, args.mixed_precision, int(args.merge_and_unload_lora),
            int(args.use_intra), int(args.use_inter), int(args.use_spatial_r),
            int(args.sdpa_view_attn), int(args.cpe_fp16), int(args.cudnn_benchmark), V, H, W,
            args.warmup, args.iters]

    def fmt(x, nd):  # empty cell instead of nan, so spreadsheets / JSON accept it
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"
    with open(args.out_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if new_file:
            wr.writerow(header)
        for r in rows:
            wr.writerow(meta + [r["stage"], fmt(r["mean"], 3), fmt(r["median"], 3),
                                fmt(r["p90"], 3), fmt(r["std"], 3),
                                fmt(r["peak"], 1), fmt(r["extra"], 1)])
        wr.writerow(meta + ["e2e", f"{e2e['mean']:.3f}", f"{e2e['median']:.3f}",
                            f"{e2e['p90']:.3f}", f"{e2e['std']:.3f}", f"{e2e['peak']:.1f}", ""])
        for k, v in comp_mem.items():
            wr.writerow(meta + [f"weights:{k}", "", "", "", "", f"{v:.1f}", ""])
    print(f"\n[Saved] {args.out_csv}")

    # ---------- optional: op-level torch.profiler ----------
    if args.torch_profile:
        os.makedirs(args.trace_dir, exist_ok=True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     profile_memory=True, record_shapes=True) as prof:
            for _ in range(3):
                staged_forward(model, comp, lq, lq01, T, ref_no_inter=False,
                               cpe_fp16=args.cpe_fp16)
                torch.cuda.synchronize()
                T.flush()
        print("\n[torch.profiler] top ops by total CUDA time (3 iterations)")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
        trace = op.join(args.trace_dir, f"{args.tag}_{V}x{H}x{W}.json")
        prof.export_chrome_trace(trace)
        print(f"[Saved] {trace}  (open in chrome://tracing or https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()
