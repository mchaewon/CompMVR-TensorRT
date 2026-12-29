"""
make_calib.py

Calibration data for INT8 quantization of the VAE parts, made from TRAINING frames
(dataset/trainset_v2/comp), so nothing from the test set (validset_v2) is used.

Each calibration sample is a group of `views` consecutive compressed frames of one sequence,
cropped at one random position to the export size (the same crop for all views), exactly like
one call of the exported pipeline:
    encoder input  lq = 2 * frames - 1                        -> encoder_lq.npy  (G*V, 3, H, W)
    decoder input  x0 from the FP16 engines on those frames:
                   emb = cpe(lq01); z, z_unet = encoder(lq); eps = unet(z_unet, emb)
                   x0 = (z - sqrt(1-a) eps) / sqrt(a)          -> decoder_x0.npy  (G*V, 4, h, w)
The decoder is calibrated on what the decoder really receives in the pipeline.

Run in the TensorRT container (needs the FP16 engines from trt_build.sh):
    pip install pillow polygraphy
    python scripts/make_calib.py --frames_root dataset/trainset_v2/comp \
        --engine_dir trt_engines/4x512x512/fp16 --onnx_dir onnx_export/4x512x512 --groups 32
"""

import os
import os.path as op
import re
import glob
import json
import argparse
from contextlib import ExitStack

import numpy as np
from PIL import Image
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner


def sequences(root):
    """Folders <codec>_<scene>_QP<n>/frame with their sorted frame files."""
    out = []
    for d in sorted(glob.glob(op.join(root, "*", "frame"))):
        files = sorted(glob.glob(op.join(d, "*.png")),
                       key=lambda p: int(m.group(1)) if (m := re.search(r"frame_(\d+)", op.basename(p))) else 0)
        if files:
            out.append((d, files))
    return out


def load_group(files, H, W, rng):
    """Same crop for all views; RGB uint8 -> float32 [0,1], (V,3,H,W)."""
    imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files]
    h0, w0 = imgs[0].shape[:2]
    if any(im.shape[:2] != (h0, w0) for im in imgs) or h0 < H or w0 < W:
        return None
    top, left = int(rng.integers(0, h0 - H + 1)), int(rng.integers(0, w0 - W + 1))
    arr = np.stack([im[top:top + H, left:left + W] for im in imgs]).astype(np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2)), (top, left)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames_root", default="dataset/trainset_v2/comp")
    p.add_argument("--engine_dir", default="trt_engines/4x512x512/fp16")
    p.add_argument("--onnx_dir", default="onnx_export/4x512x512")
    p.add_argument("--out_dir", default=None, help="default: <onnx_dir>/calib")
    p.add_argument("--groups", type=int, default=32, help="calibration samples (x views frames)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    V, H, W, a = man["views"], man["height"], man["width"], man["alpha_cumprod"]
    P = man["parts"]
    out_dir = args.out_dir or op.join(args.onnx_dir, "calib")
    os.makedirs(out_dir, exist_ok=True)

    seqs = [(d, f) for d, f in sequences(args.frames_root) if len(f) >= V]
    if not seqs:
        raise SystemExit(f"[ERROR] no <seq>/frame/*.png with >= {V} frames under {args.frames_root}")
    print(f"[Calib] {len(seqs)} sequences under {args.frames_root}; {args.groups} groups of {V} views, "
          f"crop {H}x{W}")

    rng = np.random.default_rng(args.seed)
    lq_all, x0_all, used = [], [], []
    with ExitStack() as stack:
        run = {n: stack.enter_context(TrtRunner(EngineFromBytes(BytesFromPath(
            op.join(args.engine_dir, f"{n}.engine"))))) for n in ("cpe", "encoder", "unet")}
        tries = 0
        while len(lq_all) < args.groups and tries < args.groups * 20:
            tries += 1
            d, files = seqs[int(rng.integers(len(seqs)))]
            s = int(rng.integers(0, len(files) - V + 1))
            got = load_group(files[s:s + V], H, W, rng)
            if got is None:
                continue
            lq01, (top, left) = got
            lq = lq01 * 2.0 - 1.0
            # np.array(...) copies: the runners reuse their output buffers on the next call
            emb = np.array(run["cpe"].infer({P["cpe"]["inputs"][0]: lq01})[P["cpe"]["outputs"][0]])
            enc = run["encoder"].infer({P["encoder"]["inputs"][0]: lq})
            z, z_unet = (np.array(enc[k]) for k in P["encoder"]["outputs"])
            unet_in = dict(zip(P["unet"]["inputs"], (z_unet, emb)))
            eps = np.array(run["unet"].infer(unet_in)[P["unet"]["outputs"][0]])
            x0 = (z - np.sqrt(1.0 - a) * eps) / np.sqrt(a)
            if not np.all(np.isfinite(x0)):
                continue
            lq_all.append(lq.astype(np.float32))
            x0_all.append(x0.astype(np.float32))
            used.append(dict(sequence=op.relpath(op.dirname(d), args.frames_root),
                             frames=[op.basename(f) for f in files[s:s + V]], crop=[top, left]))
            print(f"  [{len(lq_all):3d}/{args.groups}] {used[-1]['sequence']} "
                  f"{used[-1]['frames'][0]}.. crop ({top},{left})")

    if len(lq_all) < args.groups:
        print(f"[WARN] only {len(lq_all)} groups found (frames smaller than {H}x{W} are skipped)")
    np.save(op.join(out_dir, "encoder_lq.npy"), np.concatenate(lq_all))
    np.save(op.join(out_dir, "decoder_x0.npy"), np.concatenate(x0_all))
    json.dump(dict(frames_root=args.frames_root, seed=args.seed, groups=used),
              open(op.join(out_dir, "calib_frames.json"), "w"), indent=1)
    print(f"[Saved] {out_dir}/encoder_lq.npy {np.concatenate(lq_all).shape}, "
          f"decoder_x0.npy {np.concatenate(x0_all).shape}, calib_frames.json")


if __name__ == "__main__":
    main()
