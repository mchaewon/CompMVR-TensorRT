"""
eval_metrics.py

GT metrics for the full-resolution evaluation (CompMVR container, needs pyiqa), computed the
way scripts/main_test.py computes them:
  * restored frame -> AdaIN color fix with the compressed frame as source (--align adain)
  * pyiqa: psnr, ms_ssim, lpips-vgg, dists against the GT ([0,1] RGB); --nr adds the
    no-reference metrics (niqe, musiq, maniqa, clipiqa+)
  * a sequence's score is the mean over its frames; the overall score is the mean over
    sequences (as main_test.py's overall.csv)

Paper testset (--testset_root ... --dataset Free), as scripts/inference.py: compressed and GT frames
resized to multiples of 8 (LANCZOS), the color-fixed output resized to the GT size with bicubic
interpolation when the sizes differ, scene score = mean over frames, overall = mean over scenes
(every codec and QP); the tables are also split by codec, QP and codec x QP. --nr adds niqe, musiq,
clipiqa+ (the paper's no-reference metrics) and maniqa.

Methods are folders under results/eval or results/eval_<dataset> (torch_eval.py / trt_eval.py output). "compressed" is
the codec output itself (no restoration, no color fix), for reference.
Also reported: PSNR of each method's color-fixed output against the first restored method
(--methods order), i.e. how close TensorRT stays to PyTorch on the real test frames.

    PYTHONPATH=. python scripts/eval_metrics.py --methods compressed,pytorch_fp16,trt_fp16,trt_int8
Writes results/eval/metrics/{frames,sequences,summary,summary_qp}.csv
"""

import os
import os.path as op
import sys
import csv
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, op.abspath(op.join(op.dirname(__file__), "..")))
sys.path.insert(0, op.abspath(op.dirname(__file__)))
from diffusion.my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix  # noqa: E402
from eval_common import add_data_args, sequences_from_args, resolve_data_args, load_rgb, out_path  # noqa: E402

FR = {"psnr": "psnr", "msssim": "ms_ssim", "lpips": "lpips-vgg", "dists": "dists"}
NR = {"niqe": "niqe", "musiq": "musiq", "maniqa": "maniqa", "clipiqa": "clipiqa+"}
LOWER_BETTER = {"lpips", "dists", "niqe"}


def psnr01(a, b):
    mse = float(torch.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def main():
    import pyiqa
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--methods", default="compressed,pytorch_fp16,trt_fp16")
    p.add_argument("--align", default="adain", choices=["adain", "wavelet", "none"])
    p.add_argument("--nr", action="store_true", help="also no-reference metrics (slow)")
    p.add_argument("--metrics_dir", default=None, help="default: <out_root>/metrics")
    args = resolve_data_args(p.parse_args())

    methods = args.methods.split(",")
    restored = [m for m in methods if m != "compressed"]
    ref_method = restored[0] if restored else None
    keys = list(FR) + (list(NR) if args.nr else [])
    dev = "cuda"
    metric = {k: pyiqa.create_metric(n, device=dev) for k, n in {**FR, **(NR if args.nr else {})}.items()}
    to_t = transforms.ToTensor()
    out_dir = args.metrics_dir or op.join(args.out_root, "metrics")
    os.makedirs(out_dir, exist_ok=True)

    seqs = sequences_from_args(args)
    print(f"[Metrics] {len(seqs)} sequences, methods {methods}, align {args.align}, metrics {keys}")
    fcsv = open(op.join(out_dir, "frames.csv"), "w", newline="")
    fw = csv.writer(fcsv)
    cross = f"psnr_vs_{ref_method}" if ref_method else None
    fw.writerow(["method", "sequence", "codec", "scene", "qp", "frame"] + keys + ([cross] if cross else []))

    seq_scores = defaultdict(lambda: defaultdict(list))   # (method, seq) -> key -> values
    missing = defaultdict(int)
    for s in seqs:
        for n, comp_p, gt_p in s["frames"]:
            gt = to_t(load_rgb(gt_p, s["resize8"])).unsqueeze(0).to(dev)
            lq_np = load_rgb(comp_p, s["resize8"])
            fixed = {}
            for m in methods:
                if m == "compressed":
                    t = to_t(lq_np).unsqueeze(0).to(dev)
                else:
                    op_ = out_path(args.out_root, m, s["name"], n)
                    if not op.exists(op_):
                        missing[m] += 1
                        continue
                    img = Image.open(op_).convert("RGB")
                    if args.align == "adain":
                        img = adain_color_fix(target=img, source=lq_np)
                    elif args.align == "wavelet":
                        img = wavelet_color_fix(target=img, source=lq_np)
                    t = to_t(img).unsqueeze(0).to(dev)
                if t.shape[-2:] != gt.shape[-2:]:          # inference.py resize_pred_to_gt
                    t = F.interpolate(t, size=gt.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
                fixed[m] = t
                with torch.no_grad():
                    vals = {k: float(metric[k](t, gt)) if k in FR else float(metric[k](t)) for k in keys}
                if cross and m not in ("compressed", ref_method) and ref_method in fixed:
                    vals[cross] = psnr01(t, fixed[ref_method])
                for k, v in vals.items():
                    seq_scores[(m, s["name"])][k].append(v)
                fw.writerow([m, s["name"], s["codec"], s["scene"], s["qp"], n] + [f"{vals[k]:.5f}" for k in keys]
                            + ([f"{vals[cross]:.3f}" if cross in vals else ""] if cross else []))
        print(f"  {s['name']}: {len(s['frames'])} frames")
    fcsv.close()

    # sequence means, then means over sequences (overall) and per QP
    all_keys = keys + ([cross] if cross else [])
    qp_of = {s["name"]: s["qp"] for s in seqs}
    codec_of = {s["name"]: s["codec"] for s in seqs}
    with open(op.join(out_dir, "sequences.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sequence", "codec", "qp", "frames"] + all_keys)
        for (m, seq), d in sorted(seq_scores.items()):
            w.writerow([m, seq, codec_of[seq], qp_of[seq], len(d[keys[0]])]
                       + [f"{np.mean(d[k]):.5f}" if d.get(k) else "" for k in all_keys])

    def table(group_fn, fname, title):
        agg = defaultdict(lambda: defaultdict(list))
        for (m, seq), d in seq_scores.items():
            for k in all_keys:
                if d.get(k):
                    agg[(m, group_fn(seq))][k].append(np.mean(d[k]))
        groups = sorted({g for _, g in agg})
        with open(op.join(out_dir, fname), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "group", "sequences"] + all_keys)
            print(f"\n=== {title} (mean over sequences) ===")
            head = f"{'method':<20}{'group':>10}" + "".join(
                f"{k + ('↓' if k in LOWER_BETTER else '↑'):>{max(10, len(k) + 3)}}" for k in all_keys)
            print(head)
            for g in groups:
                for m in methods:
                    d = agg.get((m, g))
                    if not d:
                        continue
                    vals = [np.mean(d[k]) if d.get(k) else float("nan") for k in all_keys]
                    w.writerow([m, g, len(d[keys[0]])] + [f"{v:.5f}" for v in vals])
                    print(f"{m:<20}{str(g):>10}" + "".join(
                        f"{v:>{max(10, len(k) + 3)}.4f}" for k, v in zip(all_keys, vals)))
                if len(groups) > 1:
                    print()

    table(lambda seq: "all", "summary.csv", "Overall")
    table(lambda seq: qp_of[seq], "summary_qp.csv", "Per QP")
    if len(set(codec_of.values())) > 1:
        table(lambda seq: codec_of[seq], "summary_codec.csv", "Per codec")
        table(lambda seq: f"{codec_of[seq]}_QP{qp_of[seq]}", "summary_codec_qp.csv", "Per codec x QP")
    if any(missing.values()):
        print(f"[WARN] missing outputs (frames): {dict(missing)}")
    print(f"[Saved] {out_dir}/frames.csv, sequences.csv, summary*.csv")


if __name__ == "__main__":
    main()
