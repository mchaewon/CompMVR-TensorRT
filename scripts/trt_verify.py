"""
trt_verify.py

Checks TensorRT engines (scripts/trt_build.sh) against the PyTorch fp32 reference data saved
by scripts/export_onnx.py, the same way verify_onnx.py checks the ONNX files.

  per part   saved PyTorch inputs -> engine -> compare with the saved PyTorch outputs
             (max_abs, mean_abs, rel_l2 = ||trt - torch|| / ||torch||, NaN/Inf count)
  chain      cpe -> encoder -> unet -> x0 = (z - sqrt(1-a) eps)/sqrt(a) -> decoder, from the
             input frames; PSNR of the final image against
               - the PyTorch export graph (fp32), and
               - the original PyTorch inference (fp32)
Only parts that have an engine in --engine_dir are checked; the chain needs all four.

    python scripts/trt_verify.py --engine_dir trt_engines/4x512x512/fp16 \
                                 --onnx_dir onnx_export/4x512x512
Needs: tensorrt, polygraphy, numpy (all in the TensorRT container after `pip install polygraphy`).
"""

import os.path as op
import json
import argparse

import numpy as np
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner

PART_ORDER = ["cpe", "encoder", "unet", "decoder"]


def compare(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    bad = int((~np.isfinite(a64)).sum())
    if bad:
        return float("nan"), float("nan"), float("nan"), bad
    d = np.abs(a64 - b64)
    rel = float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))
    return float(d.max()), float(d.mean()), rel, 0


def psnr_pm1(a, b):
    """PSNR of two [-1,1] images, measured in [0,1]."""
    if not np.all(np.isfinite(a)):
        return float("nan")
    mse = float(np.mean(((a.astype(np.float64) - b.astype(np.float64)) * 0.5) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def run_engine(path, names_in, arrays):
    """Run one engine on numpy inputs; returns {output name: numpy array}."""
    feed = {n: np.ascontiguousarray(a, dtype=np.float32) for n, a in zip(names_in, arrays)}
    with TrtRunner(EngineFromBytes(BytesFromPath(path))) as runner:
        out = runner.infer(feed_dict=feed)
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine_dir", required=True)
    p.add_argument("--onnx_dir", required=True, help="folder with manifest.json and reference/")
    args = p.parse_args()

    with open(op.join(args.onnx_dir, "manifest.json")) as f:
        man = json.load(f)
    engines = {n: op.join(args.engine_dir, f"{n}.engine") for n in PART_ORDER
               if op.exists(op.join(args.engine_dir, f"{n}.engine"))}
    if not engines:
        raise SystemExit(f"[ERROR] no <part>.engine files in {args.engine_dir}")
    print(f"[TRT] engines in {args.engine_dir}: {list(engines)}")
    print(f"[Ref] PyTorch fp32 export graph, {man['views']}x3x{man['height']}x{man['width']}")

    print(f"\n{'part':<9}{'output':<8}{'max_abs':>11}{'mean_abs':>12}{'rel_l2':>11}{'nan/inf':>9}")
    print("-" * 60)
    for name, path in engines.items():
        info = man["parts"][name]
        ref = np.load(op.join(args.onnx_dir, "reference", f"{name}.npz"))
        out = run_engine(path, info["inputs"], [ref[k] for k in info["inputs"]])
        for oname in info["outputs"]:
            mx, mean, rel, bad = compare(out[oname], ref[oname])
            print(f"{name:<9}{oname:<8}{mx:>11.2e}{mean:>12.2e}{rel:>11.2e}{bad:>9d}")

    if all(n in engines for n in PART_ORDER):
        ref = np.load(op.join(args.onnx_dir, "reference", "pipeline.npz"))
        P = man["parts"]
        a = man["alpha_cumprod"]
        emb = run_engine(engines["cpe"], P["cpe"]["inputs"], [ref["lq01"]])["emb"]
        enc = run_engine(engines["encoder"], P["encoder"]["inputs"], [ref["lq"]])
        eps = run_engine(engines["unet"], P["unet"]["inputs"], [enc["z_unet"], emb])["eps"]
        x0 = (enc["z"] - np.sqrt(1.0 - a) * eps) / np.sqrt(a)
        img = run_engine(engines["decoder"], P["decoder"]["inputs"], [x0])["img"]
        print(f"\n[Chain] TensorRT pipeline vs PyTorch export graph (fp32): "
              f"PSNR {psnr_pm1(img, ref['img']):.2f} dB")
        print(f"[Chain] TensorRT pipeline vs original inference (fp32):   "
              f"PSNR {psnr_pm1(img, ref['img_orig']):.2f} dB")
        np.save(op.join(args.engine_dir, "chain_img.npy"), img)
    else:
        print("\n[Chain] skipped: needs engines for all of", PART_ORDER)

    print("\nFP16 engines: rel_l2 around 1e-3..1e-2 is the usual fp16 rounding; "
          "NaN/Inf means an fp16 overflow (try PREC=bf16 or fp32 for that part).")


if __name__ == "__main__":
    main()
