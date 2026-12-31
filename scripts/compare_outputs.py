"""
compare_outputs.py

Pixel comparison of two restoration runs (PNG folders from torch_eval.py / trt_eval.py), frame by
frame, over the frames both runs have: e.g. the server TensorRT engines vs the Jetson engines, or
engines built from the FP32 vs the FP16 ONNX. Numpy + Pillow only, so it runs anywhere.

    python scripts/compare_outputs.py --out_root results/eval_Free --methods trt_fp16,trt_fp16_orin
    python scripts/compare_outputs.py --a /path/to/run_a --b /path/to/run_b
"""

import os
import os.path as op
import argparse

import numpy as np
from PIL import Image


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", default="results/eval_Free")
    p.add_argument("--methods", default=None, help="two method folders under --out_root: reference,other")
    p.add_argument("--a", default=None)
    p.add_argument("--b", default=None)
    args = p.parse_args()
    if args.methods:
        ma, mb = args.methods.split(",")
        A, B = op.join(args.out_root, ma), op.join(args.out_root, mb)
    else:
        A, B = args.a, args.b
    if not (A and B and op.isdir(A) and op.isdir(B)):
        raise SystemExit(f"[ERROR] folders not found: {A} / {B}")

    rows = []
    for seq in sorted(os.listdir(B)):
        if not op.isdir(op.join(B, seq)) or not op.isdir(op.join(A, seq)):
            continue
        for f in sorted(os.listdir(op.join(B, seq))):
            fa, fb = op.join(A, seq, f), op.join(B, seq, f)
            if not f.endswith(".png") or not op.exists(fa):
                continue
            a = np.asarray(Image.open(fa).convert("RGB"))
            b = np.asarray(Image.open(fb).convert("RGB"))
            if a.shape != b.shape:
                print(f"  [WARN] {seq}/{f}: size {a.shape} vs {b.shape}")
                continue
            d = np.abs(a.astype(np.int16) - b.astype(np.int16))
            rows.append((seq, f, psnr(a, b), int(d.max()), float(d.mean()), float((d > 2).mean())))
    if not rows:
        raise SystemExit("[ERROR] no common frames")

    finite = [r[2] for r in rows if np.isfinite(r[2])]
    print(f"\n{A}  vs  {B}")
    print(f"frames compared        : {len(rows)} ({len(rows) - len(finite)} identical)")
    if finite:
        print(f"PSNR between the runs  : mean {np.mean(finite):.2f} dB, min {np.min(finite):.2f} dB")
    print(f"mean |difference|      : {np.mean([r[4] for r in rows]):.4f} (8-bit levels)")
    print(f"max |difference|       : {max(r[3] for r in rows)} levels")
    print(f"pixels off by > 2      : {100 * np.mean([r[5] for r in rows]):.4f} %")
    worst = sorted(rows, key=lambda r: r[2])[:3]
    print("lowest PSNR frames     : " + ", ".join(f"{r[0]}/{r[1]} {r[2]:.1f} dB" for r in worst))


if __name__ == "__main__":
    main()
