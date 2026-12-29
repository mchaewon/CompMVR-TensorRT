"""
verify_onnx.py

Checks the ONNX files from scripts/export_onnx.py with ONNX Runtime against the PyTorch
reference data saved next to them. Needs only numpy + onnxruntime (no torch, no CompMVR code),
so the same folder can be checked on the GPU server or copied to a Mac.

  per part   feeds the saved PyTorch inputs to each ONNX model and compares the outputs:
             max_abs, mean_abs, rel_l2 = ||onnx - torch|| / ||torch||
  chain      runs the four ONNX models one after another from the input frames
             (cpe, encoder, unet, x0 = (z - sqrt(1-a) eps)/sqrt(a), decoder) and reports the
             PSNR of the final image against the PyTorch export graph's image

    pip install onnxruntime            # CPU (or onnxruntime-gpu / onnxruntime-silicon)
    python scripts/verify_onnx.py --onnx_dir onnx_export/4x512x512 [--ep cpu|cuda|coreml|auto]

Memory: the UNet is ~4 GB in fp32 and its view attention builds (4*h*w)^2 matrices on the CPU
(512x512: several GB). Export at 256x256 for a Mac with little memory.
"""

import os.path as op
import json
import time
import argparse

import numpy as np
import onnxruntime as ort

EPS = {"cpu": ["CPUExecutionProvider"],
       "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
       "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"]}


def providers_for(ep):
    avail = ort.get_available_providers()
    if ep == "auto":
        for k in ("cuda", "coreml"):
            if EPS[k][0] in avail:
                return EPS[k]
        return EPS["cpu"]
    if EPS[ep][0] not in avail:
        raise SystemExit(f"[ERROR] {EPS[ep][0]} not available in this onnxruntime ({avail})")
    return EPS[ep]


def compare(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = np.abs(a - b)
    rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))
    return float(d.max()), float(d.mean()), rel


def psnr_pm1(a, b):
    mse = float(np.mean(((a.astype(np.float64) - b.astype(np.float64)) * 0.5) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


class Part:
    def __init__(self, onnx_dir, name, info, providers):
        self.name, self.info = name, info
        t0 = time.time()
        self.sess = ort.InferenceSession(op.join(onnx_dir, name, "model.onnx"), providers=providers)
        self.load_s = time.time() - t0
        self.used = self.sess.get_providers()[0]

    def __call__(self, *arrays):
        feed = {n: np.ascontiguousarray(a, dtype=np.float32)
                for n, a in zip(self.info["inputs"], arrays)}
        return self.sess.run(self.info["outputs"], feed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx_dir", required=True)
    p.add_argument("--ep", default="auto", choices=["auto", "cpu", "cuda", "coreml"])
    p.add_argument("--parts", default=None, help="comma-separated subset; default: all exported")
    p.add_argument("--iters", type=int, default=1, help="timed runs per part (after 1 warm-up)")
    p.add_argument("--no_chain", action="store_true")
    p.add_argument("--split_views", type=int, default=0,
                   help="run cpe/encoder/decoder this many views at a time (checks the dynamic batch axis)")
    p.add_argument("--ref", default="reference",
                   help="reference folder inside onnx_dir (reference_alt: second size, --dynamic exports)")
    args = p.parse_args()

    with open(op.join(args.onnx_dir, "manifest.json")) as f:
        man = json.load(f)
    names = list(man["exported"]) if args.parts is None else args.parts.split(",")
    providers = providers_for(args.ep)
    print(f"[ORT] onnxruntime {ort.__version__}, providers {providers}")
    shape = np.load(op.join(args.onnx_dir, args.ref, "pipeline.npz"))["lq"].shape
    print(f"[Ref] {args.ref}: input {shape}; dynamic export: {man.get('dynamic', False)}")
    print(f"[Export] {man['views']}x3x{man['height']}x{man['width']}, opset {man['opset']}, "
          f"torch {man['torch']}")

    rows = []
    print(f"\n{'part':<9}{'output':<8}{'max_abs':>11}{'mean_abs':>12}{'rel_l2':>11}"
          f"{'ort ms':>10}{'  provider'}")
    print("-" * 75)
    for name in names:
        info = man["parts"][name]
        ref = np.load(op.join(args.onnx_dir, args.ref, f"{name}.npz"))
        part = Part(args.onnx_dir, name, info, providers)
        ins = [ref[k] for k in info["inputs"]]
        split = args.split_views if (args.split_views and name in man.get("dynamic_batch_parts", [])) else 0

        def call(*arrays, run=part):
            if not split:
                return run(*arrays)
            pieces = [run(*[a[i:i + split] for a in arrays]) for i in range(0, arrays[0].shape[0], split)]
            return [np.concatenate([pc[j] for pc in pieces]) for j in range(len(pieces[0]))]
        outs = call(*ins)  # warm-up
        times = []
        for _ in range(args.iters):
            t0 = time.time()
            outs = call(*ins)
            times.append(1000 * (time.time() - t0))
        for oname, o in zip(info["outputs"], outs):
            mx, mean, rel = compare(o, ref[oname])
            rows.append((name, oname, mx, mean, rel))
            label = f"{name}/{split}" if split else name   # e.g. encoder/1: one view at a time
            print(f"{label:<11}{oname:<8}{mx:>9.2e}{mean:>12.2e}{rel:>11.2e}"
                  f"{np.mean(times):>10.0f}  {part.used}")
        del part

    if not args.no_chain and all(n in man["exported"] for n in ("cpe", "encoder", "unet", "decoder")):
        ref = np.load(op.join(args.onnx_dir, args.ref, "pipeline.npz"))
        a = man["alpha_cumprod"]

        def run(name, *arrays):
            part = Part(args.onnx_dir, name, man["parts"][name], providers)
            return part(*arrays)
        (emb,) = run("cpe", ref["lq01"])
        z, z_unet = run("encoder", ref["lq"])
        (eps,) = run("unet", z_unet, emb)
        x0 = (z - np.sqrt(1.0 - a) * eps) / np.sqrt(a)
        (img,) = run("decoder", x0)
        print(f"\n[Chain] ONNX pipeline vs PyTorch export graph: PSNR {psnr_pm1(img, ref['img']):.2f} dB")
        if "img_orig" in ref.files:
            print(f"[Chain] ONNX pipeline vs original inference:   PSNR {psnr_pm1(img, ref['img_orig']):.2f} dB")

    print("\nrel_l2 around 1e-5..1e-3 is normal fp32 rounding between PyTorch and ONNX Runtime.")


if __name__ == "__main__":
    main()
