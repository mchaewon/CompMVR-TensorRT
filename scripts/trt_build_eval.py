"""
trt_build_eval.py

TensorRT engines for the full-resolution evaluation (TensorRT container), built from the
dynamic-shape ONNX export (export_onnx.py --dynamic). One engine set per test resolution,
each with a fixed shape profile, for the shapes the pipeline really uses (eval_common):

    cpe / encoder   4 x 3 x Hp x Wp            padded frame
    unet            z_unet 4 x 8 x t x t       one UNet tile (or the whole latent)
                    emb    4 x N x 1024        CPE tokens of the whole frame (every tile sees them),
                                               N = cpe_tokens(Hp, Wp): CPE downsamples by 2, 4, 4
    decoder         4 x 4 x h x w              whole latent

Each engine is then timed with trtexec (GPU compute, inputs on the GPU), and the time of one
4-view call is put together as cpe + encoder + tiles x unet + decoder.

VAE batch: the VAE mid-block attention (1 head, not fused) stores a batch x N x N score
tensor; above 2^31 elements (1600x1200 with 4 views: 3.6e9) the TensorRT kernels fail with an
illegal memory access (32-bit indexing). The VAE works on each image separately, so the
encoder/decoder engines of such a resolution take fewer views per call (vae_batch, written to
<res>/plan.json for trt_eval.py) and are called 4/vae_batch times; results are identical.

    python scripts/trt_build_eval.py --onnx_dir onnx_export/4xdynamic --prec fp16
    python scripts/trt_build_eval.py --onnx_dir onnx_export/4xdynamic --prec int8   # VAE INT8
Engines: trt_engines/eval/<prec>/<Hp>x<Wp>/<part>.engine (+ _build.log, _bench.log)
"""

import os
import os.path as op
import sys
import json
import shutil
import argparse
import subprocess


sys.path.insert(0, op.abspath(op.dirname(__file__)))
from eval_common import add_data_args, sequences_from_args, padded_size, unet_plan, frame_hw  # noqa: E402
from trt_report import parse_build, parse_bench  # noqa: E402

PARTS = ["cpe", "encoder", "unet", "decoder"]
INT8_PARTS = {"encoder", "decoder"}


INT32_MAX = 2 ** 31 - 1


def vae_batch(Hp, Wp, V=4):
    """Largest views-per-call (dividing V) whose VAE attention scores stay under 2^31 elements."""
    n = (Hp // 8) * (Wp // 8)
    b = V
    while b > 1 and b * n * n > INT32_MAX:
        b //= 2
    return b


def cpe_tokens(Hp, Wp):
    """Token count of CPE.get_visual_embedding: m_down1/2/3 are stride-2/4/4 convs (kernel = stride,
    no padding), so each one floors; e.g. 960x576 -> 30x18 = 540, 512x512 -> 16x16 = 256."""
    def down(n):
        n = -(-n // 8) * 8          # the CPE pads to a multiple of 8 first
        for s in (2, 4, 4):
            n //= s
        return n
    return down(Hp) * down(Wp)


def shapes_for(Hp, Wp, V=4, vb=4):
    h, w = Hp // 8, Wp // 8
    uh, uw, grid = unet_plan(Hp, Wp)
    return {
        "cpe": f"lq01:{V}x3x{Hp}x{Wp}",
        "encoder": f"lq:{vb}x3x{Hp}x{Wp}",
        "unet": f"z_unet:{V}x8x{uh}x{uw},emb:{V}x{cpe_tokens(Hp, Wp)}x1024",
        "decoder": f"x0:{vb}x4x{h}x{w}",
    }, (len(grid) if grid else 1)


def trtexec():
    exe = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if not op.exists(exe) and not shutil.which(exe):
        raise SystemExit("[ERROR] trtexec not found (run inside the TensorRT container)")
    return exe


def run(cmd, log):
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        print(open(log).read()[-3000:])
        raise SystemExit(f"[ERROR] trtexec failed, see {log}")


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--onnx_dir", default="onnx_export/4xdynamic")
    p.add_argument("--prec", default="fp16", choices=["fp16", "int8"])
    p.add_argument("--engine_root", default="trt_engines/eval")
    p.add_argument("--bench_seconds", type=int, default=5)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--int8_name", default="int8", help="int8 or int8_mixed (int8_sensitivity.py --apply)")
    # small-memory devices (Jetson): fewer VAE views per call, smaller builder workspace, fewer tactics
    p.add_argument("--vae_batch", type=int, default=0,
                   help="VAE views per call (1, 2 or 4; 0: automatic, 4 unless the int32 limit needs fewer). "
                        "Smaller = less activation memory, same output")
    p.add_argument("--workspace_mb", type=int, default=0, help="trtexec builder workspace limit (0: default)")
    p.add_argument("--opt_level", type=int, default=-1,
                   help="trtexec --builderOptimizationLevel 0-5 (-1: default 3); lower builds faster with less memory")
    args = p.parse_args()
    if args.vae_batch not in (0, 1, 2, 4):
        raise SystemExit("[ERROR] --vae_batch must be 1, 2 or 4")
    build_extra = ([f"--memPoolSize=workspace:{args.workspace_mb}"] if args.workspace_mb else []) + \
                  ([f"--builderOptimizationLevel={args.opt_level}"] if args.opt_level >= 0 else [])

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    if not man.get("dynamic"):
        raise SystemExit(f"[ERROR] {args.onnx_dir} is not a --dynamic export")
    V = man["views"]
    exe = trtexec()

    sizes = sorted({frame_hw(s["frames"][0][1], s["resize8"]) for s in sequences_from_args(args)})
    if not sizes:
        raise SystemExit("[ERROR] no sequences found")
    print(f"[Eval] resolutions (H, W): {sizes}, precision {args.prec}")

    summary = {}
    for H, W in sizes:
        Hp, Wp = padded_size(H, W)
        vb = vae_batch(Hp, Wp, V)
        if args.vae_batch:
            vb = min(vb, args.vae_batch)
        if vb < V and "encoder" not in man.get("dynamic_batch_parts", []):
            raise SystemExit(f"[ERROR] {W}x{H} needs the VAE at {vb} views per call, but {args.onnx_dir} "
                             f"has a fixed batch: re-run scripts/export_dynamic.sh with the current scripts")
        shp, n_unet = shapes_for(Hp, Wp, V, vb)
        tag = args.prec if (args.prec != "int8" or args.int8_name == "int8") else f"int8_{args.int8_name}"
        d = op.join(args.engine_root, tag, f"{Hp}x{Wp}")
        os.makedirs(d, exist_ok=True)
        json.dump(dict(H=H, W=W, Hp=Hp, Wp=Wp, vae_batch=vb, unet_calls=n_unet),
                  open(op.join(d, "plan.json"), "w"))
        print(f"\n=== {W}x{H} (padded {Wp}x{Hp}), UNet calls per chunk: {n_unet}, "
              f"VAE views per call: {vb} -> {d}")
        res = {}
        for part in PARTS:
            eng = op.join(d, f"{part}.engine")
            int8_onnx = op.join(args.onnx_dir, args.int8_name, part, "model.onnx")
            is_int8 = args.prec == "int8" and part in INT8_PARTS and op.exists(int8_onnx)
            src_dir = op.join(args.onnx_dir, args.int8_name) if is_int8 else args.onnx_dir
            flags = ["--fp16", "--int8"] if is_int8 else ["--fp16"]
            if args.prec == "int8" and not is_int8:
                fp16_eng = op.join(args.engine_root, "fp16", f"{Hp}x{Wp}", f"{part}.engine")
                if op.exists(fp16_eng):                      # same engine as the FP16 run
                    for f in os.listdir(op.dirname(fp16_eng)):
                        if f.startswith(part + ".") or f.startswith(part + "_"):
                            dst = op.join(d, f)
                            if not op.exists(dst):
                                os.symlink(op.realpath(op.join(op.dirname(fp16_eng), f)), dst)
            stamp = op.join(d, f"{part}.shapes")   # input shapes the engine was built for
            # an engine without a stamp has unknown input shapes, so it is rebuilt
            stale = op.exists(eng) and (not op.exists(stamp) or open(stamp).read() != shp[part])
            if stale:
                print(f"  [{part}] engine was built for other shapes, rebuilding")
            if args.rebuild or stale or not op.exists(eng):
                print(f"  [{part}] build {' '.join(flags + build_extra)} {shp[part]}", flush=True)
                run([exe, f"--onnx={op.join(src_dir, part, 'model.onnx')}", f"--saveEngine={eng}", *flags,
                     f"--minShapes={shp[part]}", f"--optShapes={shp[part]}", f"--maxShapes={shp[part]}",
                     "--profilingVerbosity=detailed", "--skipInference", *build_extra],
                    op.join(d, f"{part}_build.log"))
                if op.islink(stamp):
                    os.remove(stamp)
                open(stamp, "w").write(shp[part])
            bench_log = op.join(d, f"{part}_bench.log")
            if args.rebuild or stale or not op.exists(bench_log) or "GPU Compute Time: min" not in open(bench_log).read():
                run([exe, f"--loadEngine={eng}", "--noDataTransfers", "--useSpinWait",
                     "--warmUp=500", f"--duration={args.bench_seconds}"], bench_log)
            b = parse_build(open(op.join(d, f"{part}_build.log"), errors="replace").read())
            t = parse_bench(open(bench_log, errors="replace").read())
            res[part] = dict(ms=t.get("median"), act_gib=(b["act_bytes"] / 1024 ** 3) if b["act_bytes"] else None)
            print(f"  [{part}] {res[part]['ms']} ms, activation {res[part]['act_gib']} GiB")
        if all(res[p]["ms"] for p in PARTS):
            k = V // vb    # VAE calls per 4-view chunk
            total = res["cpe"]["ms"] + k * res["encoder"]["ms"] + n_unet * res["unet"]["ms"] + k * res["decoder"]["ms"]
        else:
            total = None
        summary[f"{W}x{H}"] = dict(padded=f"{Wp}x{Hp}", unet_calls=n_unet, vae_batch=vb, parts=res,
                                   chunk_ms=total)

    out = op.join(args.engine_root, tag, "timing.json")
    old = json.load(open(out)) if op.exists(out) else {}   # keep the resolutions of earlier runs
    json.dump({**old, **summary}, open(out, "w"), indent=2)
    print(f"\n{'resolution':<12}{'cpe':>8}{'encoder x k':>13}{'unet x n':>14}{'decoder x k':>13}"
          f"{'4 views':>10}{'frames/s':>10}")
    for k, v in summary.items():
        pr = v["parts"]
        def f(x):
            return f"{x:.1f}" if x else "-"
        fps = f"{4000.0 / v['chunk_ms']:.2f}" if v["chunk_ms"] else "-"
        unet = f"{f(pr['unet']['ms'])} x{v['unet_calls']}"
        kv = 4 // v["vae_batch"]
        enc = f"{f(pr['encoder']['ms'])} x{kv}"
        dec = f"{f(pr['decoder']['ms'])} x{kv}"
        print(f"{k:<12}{f(pr['cpe']['ms']):>8}{enc:>13}{unet:>14}{dec:>13}{f(v['chunk_ms']):>10}{fps:>10}")
    print(f"(ms, GPU compute per 4-view call; {out})")


if __name__ == "__main__":
    main()
