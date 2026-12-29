"""
met3r_eval.py

Multi-view consistency with MEt3R (Asim et al., CVPR 2025; MASt3R backbone + DINO/FeatUp features),
the consistency metric of the paper's Table 5 (lower is better). Runs in the separate MEt3R
container (torch >= 2.1, pytorch3d, FeatUp, met3r); reads the same sequences as eval_metrics.py
through eval_common.py and the outputs of torch_eval.py / trt_eval.py.

For every sequence and method:
  * frames: gt / compressed (resized to multiples of 8 on the paper testset, as inference.py), or
    the restored output after the same AdaIN color fix as eval_metrics.py (source: compressed frame)
  * pairs: (i, i + gap) over the sequence's frames (--gap, default 1 = consecutive frames)
  * each image (default, --crop none --size 512): long side resized to 512 and both sides
    center-cut to multiples of 32 (DUSt3R/MASt3R's load_images(size=512) cuts to 16; 32 because
    FeatUp's DINO PatchEmbed drops a row and a column of patches when the patch-row count is odd,
    which breaks its position encoding), aspect kept,
    MEt3R rasterizes at that size; --crop center: shorter side to --size, then a size x size center
    crop (the MEt3R README's square setting, e.g. --size 256). Downscaling uses LANCZOS like DUSt3R
  * score of a sequence = mean over its pairs; overall = mean over sequences (+ per QP / codec)
GT does not depend on the codec or QP, so it is computed once per scene and repeated in every group.

    python scripts/met3r_eval.py --testset_root dataset/testset --dataset Free \\
        --methods gt,compressed,pytorch_fp16,trt_fp16
Writes <out_root>/met3r/{pairs,sequences,summary,summary_qp,summary_codec,summary_codec_qp}.csv
"""

import os
import os.path as op
import sys
import csv
import time
import argparse
import importlib.util
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, op.abspath(op.dirname(__file__)))
from eval_common import add_data_args, sequences_from_args, resolve_data_args, load_rgb, out_path  # noqa: E402

REPO = op.abspath(op.join(op.dirname(__file__), ".."))


def load_adain():
    """adain_color_fix from the repo file itself (no diffusers import needed in this container)."""
    spec = importlib.util.spec_from_file_location(
        "wavelet_color_fix", op.join(REPO, "diffusion", "my_utils", "wavelet_color_fix.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.adain_color_fix


def _resize(im, nw, nh):
    """DUSt3R _resize_pil_image: LANCZOS when shrinking, BICUBIC when enlarging."""
    return im.resize((nw, nh), Image.LANCZOS if nw * nh < im.size[0] * im.size[1] else Image.BICUBIC)


def prep(arr, size, crop):
    """uint8 HWC -> float32 CHW in [-1, 1], MEt3R input."""
    im = Image.fromarray(arr)
    W, H = im.size
    if crop == "center":
        s = size / min(W, H)
        nw, nh = max(size, round(W * s)), max(size, round(H * s))
        im = _resize(im, nw, nh)
        l, t = (nw - size) // 2, (nh - size) // 2
        im = im.crop((l, t, l + size, t + size))
    else:
        s = size / max(W, H)
        nw, nh = round(W * s), round(H * s)
        im = _resize(im, nw, nh)
        cw, ch = nw - nw % 32, nh - nh % 32
        l, t = (nw - cw) // 2, (nh - ch) // 2
        im = im.crop((l, t, l + cw, t + ch))
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
    return x


def make_metric(args):
    from met3r import MEt3R
    return MEt3R(img_size=args.size if args.crop == "center" else None, use_norm=True,
                 backbone=args.backbone, feature_backbone="dino16",
                 feature_backbone_weights="mhamilton723/FeatUp", upsampler="featup",
                 distance="cosine", freeze=True).cuda().eval()


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--methods", default="gt,compressed,pytorch_fp16,trt_fp16")
    p.add_argument("--align", default="adain", choices=["adain", "none"],
                   help="color fix of restored outputs before scoring (as eval_metrics.py)")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--crop", default="none", choices=["none", "center"])
    p.add_argument("--gap", type=int, default=1, help="pair frame i with frame i + gap")
    p.add_argument("--max_pairs", type=int, default=0, help="per sequence, evenly spaced (0: all)")
    p.add_argument("--backbone", default="mast3r", choices=["mast3r", "dust3r"])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--met3r_dir", default=None, help="default: <out_root>/met3r")
    args = resolve_data_args(p.parse_args())
    if args.size % 32:
        raise SystemExit("[ERROR] --size must be a multiple of 32 (DINO patches of 16, even patch rows)")

    methods = args.methods.split(",")
    seqs = sequences_from_args(args)
    if not seqs:
        raise SystemExit("[ERROR] no sequences found")
    out_dir = args.met3r_dir or op.join(args.out_root, "met3r")
    os.makedirs(out_dir, exist_ok=True)
    adain = load_adain() if args.align == "adain" else None
    metric = make_metric(args)
    print(f"[MEt3R] {len(seqs)} sequences, methods {methods}, {args.size}px ({args.crop}), gap {args.gap}, "
          f"backbone {args.backbone}")

    pcsv = open(op.join(out_dir, "pairs.csv"), "w", newline="")
    pw = csv.writer(pcsv)
    pw.writerow(["method", "sequence", "codec", "scene", "qp", "frame_a", "frame_b", "met3r"])
    seq_score = {}                       # (method, seq) -> (mean, pairs)
    gt_cache = {}                        # scene -> (mean, pairs, per-pair scores)
    missing = defaultdict(int)

    for s in seqs:
        frames = s["frames"]
        pairs = [(i, i + args.gap) for i in range(len(frames) - args.gap)]
        if args.max_pairs and len(pairs) > args.max_pairs:
            idx = np.linspace(0, len(pairs) - 1, args.max_pairs).round().astype(int)
            pairs = [pairs[i] for i in sorted(set(idx))]
        if not pairs:
            continue
        used = sorted({i for pr in pairs for i in pr})
        lq = {i: load_rgb(frames[i][1], s["resize8"]) for i in used}
        t0 = time.time()
        for m in methods:
            if m == "gt" and s["scene"] in gt_cache:
                mean, n, scores = gt_cache[s["scene"]]
            else:
                imgs = {}
                for i in used:
                    n_, comp_p, gt_p = frames[i]
                    if m == "gt":
                        arr = load_rgb(gt_p, s["resize8"])
                    elif m == "compressed":
                        arr = lq[i]
                    else:
                        f = out_path(args.out_root, m, s["name"], n_)
                        if not op.exists(f):
                            break
                        img = Image.open(f).convert("RGB")
                        if adain is not None:
                            img = adain(target=img, source=Image.fromarray(lq[i]))
                        arr = np.asarray(img)
                    imgs[i] = prep(arr, args.size, args.crop)
                if len(imgs) < len(used):
                    missing[m] += 1
                    continue
                scores = []
                for b in range(0, len(pairs), args.batch):
                    batch = np.stack([np.stack([imgs[a], imgs[c]]) for a, c in pairs[b:b + args.batch]])
                    with torch.no_grad():
                        sc, *_ = metric(images=torch.from_numpy(batch).cuda())
                    scores.extend(sc.float().cpu().numpy().reshape(-1).tolist())
                mean, n = float(np.mean(scores)), len(scores)
                if m == "gt":
                    gt_cache[s["scene"]] = (mean, n, scores)
            seq_score[(m, s["name"])] = (mean, n)
            for (a, c), v in zip(pairs, scores):
                pw.writerow([m, s["name"], s["codec"], s["scene"], s["qp"], frames[a][0], frames[c][0], f"{v:.6f}"])
        pcsv.flush()
        line = "  ".join(f"{m}={seq_score[(m, s['name'])][0]:.4f}" for m in methods if (m, s["name"]) in seq_score)
        print(f"  {s['name']}: {len(pairs)} pairs, {line} ({time.time() - t0:.1f} s)")
    pcsv.close()

    info = {s["name"]: s for s in seqs}
    with open(op.join(out_dir, "sequences.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sequence", "codec", "scene", "qp", "pairs", "met3r"])
        for (m, seq), (v, n) in sorted(seq_score.items()):
            w.writerow([m, seq, info[seq]["codec"], info[seq]["scene"], info[seq]["qp"], n, f"{v:.6f}"])

    def table(group_fn, fname, title):
        agg = defaultdict(list)
        for (m, seq), (v, _) in seq_score.items():
            agg[(m, group_fn(info[seq]))].append(v)
        groups = sorted({g for _, g in agg}, key=str)
        with open(op.join(out_dir, fname), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "group", "sequences", "met3r"])
            print(f"\n=== {title}: MEt3R (lower is better), mean over sequences ===")
            print(f"{'group':<12}" + "".join(f"{m:>16}" for m in methods))
            for g in groups:
                row = f"{str(g):<12}"
                for m in methods:
                    v = agg.get((m, g))
                    if v:
                        w.writerow([m, g, len(v), f"{np.mean(v):.6f}"])
                    row += f"{np.mean(v):>16.4f}" if v else f"{'-':>16}"
                print(row)

    table(lambda s: "all", "summary.csv", "Overall")
    table(lambda s: s["qp"], "summary_qp.csv", "Per QP")
    if len({s["codec"] for s in seqs}) > 1:
        table(lambda s: s["codec"], "summary_codec.csv", "Per codec")
        table(lambda s: f"{s['codec']}_QP{s['qp']}", "summary_codec_qp.csv", "Per codec x QP")
    if missing:
        print(f"[WARN] sequences skipped for missing outputs: {dict(missing)}")
    print(f"[Saved] {out_dir}/pairs.csv, sequences.csv, summary*.csv")


if __name__ == "__main__":
    main()
