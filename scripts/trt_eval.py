"""
trt_eval.py

TensorRT run of the full-resolution evaluation (TensorRT container). Same protocol and output
layout as torch_eval.py (eval_common.py), with the engines from trt_build_eval.py:

    emb = cpe(lq01); z, z_unet = encoder(lq)
    eps = unet(z_unet, emb)                                    whole latent, or
    eps = sum_tiles(unet(tile of z_unet, emb) * w) / sum(w)    CompMVR's tiling and Gaussian blend
    x0  = (z - sqrt(1-a) eps) / sqrt(a);  img = decoder(x0);  crop to the frame size

Saves results/eval/<method>/<sequence>/frame_XXXX.png (before the color fix) and timing.csv.
The times include host<->device copies between engines (data goes through numpy here), so for
speed use trt_build_eval.py's GPU timings; this script is for the quality evaluation.

    python scripts/trt_eval.py --engine_dir trt_engines/eval/fp16 --method trt_fp16
    python scripts/trt_eval.py --engine_dir trt_engines/eval/int8 --method trt_int8
"""

import os
import os.path as op
import sys
import csv
import json
import time
import argparse
from contextlib import ExitStack

import numpy as np
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner

sys.path.insert(0, op.abspath(op.dirname(__file__)))
from eval_common import (add_data_args, sequences_from_args, chunks, padded_size,  # noqa: E402
                         unet_plan, gaussian_weights, load_chunk, to_uint8_like_topil, frame_hw,
                         out_path, save_png)


class Pipeline:
    def __init__(self, stack, engine_dir, man):
        self.P, self.a = man["parts"], man["alpha_cumprod"]
        plan = op.join(engine_dir, "plan.json")
        self.vb = json.load(open(plan)).get("vae_batch", man["views"]) if op.exists(plan) else man["views"]
        self.r = {n: stack.enter_context(TrtRunner(EngineFromBytes(BytesFromPath(
            op.join(engine_dir, f"{n}.engine"))))) for n in ("cpe", "encoder", "unet", "decoder")}

    def _run(self, part, *arrays):
        feed = dict(zip(self.P[part]["inputs"], (np.ascontiguousarray(x, dtype=np.float32) for x in arrays)))
        out = self.r[part].infer(feed)
        return [np.array(out[k]) for k in self.P[part]["outputs"]]   # copy: buffers are reused

    def _run_split(self, part, x):
        """Per-image parts: `vb` views per call (see trt_build_eval.vae_batch), concatenated."""
        pieces = [self._run(part, x[i:i + self.vb]) for i in range(0, x.shape[0], self.vb)]
        return [np.concatenate([pc[j] for pc in pieces]) for j in range(len(pieces[0]))]

    def __call__(self, lq01, Hp, Wp):
        (emb,) = self._run("cpe", lq01)
        z, z_unet = self._run_split("encoder", lq01 * 2.0 - 1.0)
        t, _, grid = unet_plan(Hp, Wp)
        if grid is None:
            (eps,) = self._run("unet", z_unet, emb)
        else:
            wgt = gaussian_weights(t, t)[None, None]
            acc = np.zeros(z.shape, np.float32)
            cnt = np.zeros(z.shape, np.float32)
            for oy, ox in grid:
                (e,) = self._run("unet", z_unet[:, :, oy:oy + t, ox:ox + t], emb)
                acc[:, :, oy:oy + t, ox:ox + t] += e * wgt
                cnt[:, :, oy:oy + t, ox:ox + t] += wgt
            eps = acc / cnt
        x0 = (z - np.sqrt(1.0 - self.a) * eps) / np.sqrt(self.a)
        (img,) = self._run_split("decoder", x0)
        return img, (len(grid) if grid else 1)


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--engine_dir", default="trt_engines/eval/fp16")
    p.add_argument("--onnx_dir", default="onnx_export/4xdynamic", help="for manifest.json")
    p.add_argument("--method", default="trt_fp16")
    p.add_argument("--max_chunks", type=int, default=0)
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    V = man["views"]
    seqs = sequences_from_args(args)
    if not seqs:
        raise SystemExit("[ERROR] no sequences found")

    by_res = {}
    for s in seqs:
        H0, W0 = frame_hw(s["frames"][0][1], s["resize8"])
        by_res.setdefault(padded_size(H0, W0), []).append(s)
    print(f"[Eval] {args.method}: {len(seqs)} sequences, "
          f"{sum(len(s['frames']) for s in seqs)} frames, resolutions {sorted(by_res)}")

    tdir = op.join(args.out_root, args.method)
    os.makedirs(tdir, exist_ok=True)
    tcsv = open(op.join(tdir, "timing.csv"), "a", newline="")
    tw = csv.writer(tcsv)
    if tcsv.tell() == 0:
        tw.writerow(["sequence", "chunk", "H", "W", "Hp", "Wp", "tiles", "real_frames", "seconds"])

    done = 0
    for (Hp, Wp), group in sorted(by_res.items()):
        edir = op.join(args.engine_dir, f"{Hp}x{Wp}")
        print(f"\n[Engines] {edir}")
        with ExitStack() as stack:
            pipe = Pipeline(stack, edir, man)
            for s in group:
                for ci, (cf, real) in enumerate(chunks(s["frames"], V)):
                    outs = [out_path(args.out_root, args.method, s["name"], n) for n, _, _ in cf[:real]]
                    if args.skip_existing and all(op.exists(o) for o in outs):
                        continue
                    lq01, (H, W) = load_chunk(cf, Hp, Wp, s["resize8"])
                    t0 = time.time()
                    img, tiles = pipe(lq01, Hp, Wp)
                    dt = time.time() - t0
                    if not np.all(np.isfinite(img)):
                        print(f"  [WARN] {s['name']} chunk {ci}: NaN/Inf in the output")
                    for v in range(real):
                        save_png(to_uint8_like_topil(img[v, :, :H, :W]), outs[v])
                    tw.writerow([s["name"], ci, H, W, Hp, Wp, tiles, real, f"{dt:.4f}"])
                    tcsv.flush()
                    done += 1
                    print(f"  {s['name']} chunk {ci}: {W}x{H} ({tiles} UNet call(s)) {dt:.2f} s")
                    if args.max_chunks and done >= args.max_chunks:
                        print("[Eval] stopped at --max_chunks")
                        return
    tcsv.close()
    print(f"[Done] {tdir}")


if __name__ == "__main__":
    main()
