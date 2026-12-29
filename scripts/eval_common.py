"""
eval_common.py

Shared by the full-resolution evaluation scripts (torch_eval.py, trt_eval.py,
trt_build_eval.py, eval_metrics.py). numpy + PIL only, so it works in both containers.

Two data layouts:

  validset_v2 (--comp_root/--gt_root):
  * sequences: <codec>_<scene>_QP<n>/frame/*.png, default HEVC with QP 26, 38, 50
  * GT: gt/<scene>/, paired by frame number (same rule as utils_image._extract_last_int)
  * chunks of 4 consecutive frames; a short last chunk repeats its last frame
    (same as scripts/main_test.py), only the real frames are saved
  * frames are padded at the bottom/right by repeating the edge pixels (padded_size) and the
    output is cropped back, so the GT is never resized
  * VAE without tiling; the UNet keeps CompMVR's tiling (96x96 latent tiles, overlap 32,
    Gaussian blending), reproduced exactly here for TensorRT (tile_grid, gaussian_weights)

  paper testset (--testset_root dataset/testset --dataset Free), the rules of the paper's
  scripts/inference.py (collect_dataset_scenes, load_lq, load_gt, resize_pred_to_gt):
  * <testset>/<codec>/<QP>/<dataset>/<scene>/*.png, GT <testset>/GT/<dataset>/<scene>/*.JPG
    (CO3Dv2 / Re10k: images in any subfolder of the scene); every codec and QP by default
  * compressed and GT frames are paired by natural-sorted order, cut to the shorter list
  * both are resized (LANCZOS) to (W - W%8, H - H%8) before anything else (resize8); the
    restored frame is resized (bicubic) to the GT size when they differ (eval_metrics.py)
  * then the same chunks / padding / tiling as above; the sequence name is <codec>_<scene>_<QP>
"""

import os
import os.path as op
import re
import glob
from math import exp, sqrt, pi, ceil

import numpy as np
from PIL import Image

SEQ_RE = re.compile(r"^(?P<codec>AVC|HEVC|AV1|VP9)_(?P<scene>.+)_QP(?P<qp>\d+)$")
TILE, OVERLAP, VIEWS = 96, 32, 4


def frame_number(path):
    """utils_image._extract_last_int: rect_001_... -> 1, frame_0001_QP37 -> 1."""
    stem = op.splitext(op.basename(path))[0]
    m = re.match(r"rect_(\d+)", stem) or re.search(r"frame_(\d+)", stem)
    return int(m.group(1)) if m else None


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def natural_key(path):
    """scripts/inference.py natural_key: numbers compare as integers, per path component."""
    parts = op.normpath(path).replace("\\", "/").split("/")
    return [[int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", q)] for q in parts]


def images_in(folder, recursive=False):
    if not op.isdir(folder):
        return []
    if recursive:
        files = [op.join(r, f) for r, _, fs in os.walk(folder) for f in fs]
    else:
        files = [op.join(folder, f) for f in os.listdir(folder)]
    return sorted({f for f in files if f.lower().endswith(IMG_EXTS) and op.isfile(f)}, key=natural_key)


def subdirs(path):
    return sorted(d for d in os.listdir(path) if op.isdir(op.join(path, d))) if op.isdir(path) else []


def qp_number(q):
    return int(str(q).upper().replace("QP", ""))


def list_testset(testset_root, dataset="Free", codecs=None, qps=None, scenes=None):
    """Paper testset layout (see the module docstring); same dict format as list_sequences."""
    recursive = dataset != "Free"
    seqs = []
    for codec in subdirs(testset_root):
        if codec in ("GT", "youtube") or (codecs and codec not in codecs):
            continue
        for qp in subdirs(op.join(testset_root, codec)):
            if not qp.upper().startswith("QP") or (qps and qp_number(qp) not in qps):
                continue
            ds_root = op.join(testset_root, codec, qp, dataset)
            for scene in subdirs(ds_root):
                if scenes and scene not in scenes:
                    continue
                lq = images_in(op.join(ds_root, scene), recursive)
                gt = images_in(op.join(testset_root, "GT", dataset, scene), recursive)
                n = min(len(lq), len(gt))
                if n == 0:
                    continue
                seqs.append(dict(name=f"{codec}_{scene}_{qp}", codec=codec, scene=scene, qp=qp_number(qp),
                                 dataset=dataset, resize8=True,
                                 frames=[(i + 1, lq[i], gt[i]) for i in range(n)]))
    return sorted(seqs, key=lambda s: s["name"])


def list_sequences(comp_root, gt_root, codecs=("HEVC",), qps=(26, 38, 50), scenes=None):
    """[{name, codec, scene, qp, frames: [(n, comp_path, gt_path)]}] sorted by name."""
    seqs = []
    for d in sorted(glob.glob(op.join(comp_root, "*"))):
        m = SEQ_RE.match(op.basename(d))
        if not m or m["codec"] not in codecs or int(m["qp"]) not in qps:
            continue
        if scenes and m["scene"] not in scenes:
            continue
        gt = {frame_number(p): p for p in glob.glob(op.join(gt_root, m["scene"], "*.png"))}
        frames = []
        for p in glob.glob(op.join(d, "frame", "*.png")):
            n = frame_number(p)
            if n is not None and n in gt:
                frames.append((n, p, gt[n]))
        frames.sort()
        if frames:
            seqs.append(dict(name=op.basename(d), codec=m["codec"], scene=m["scene"],
                             qp=int(m["qp"]), dataset="validset_v2", resize8=False, frames=frames))
    return seqs


def chunks(frames, views=VIEWS):
    """[(frames of the chunk, padded to `views` by repeating the last one, real count)]."""
    out = []
    for i in range(0, len(frames), views):
        c = list(frames[i:i + views])
        real = len(c)
        c += [c[-1]] * (views - real)
        out.append((c, real))
    return out


def padded_size(H, W, tile=TILE):
    """Smallest padded (H, W) such that the exported graphs see valid shapes:
    H, W multiples of 8 (VAE / CPE), and every UNet input (the whole latent when
    h*w <= tile^2, otherwise min(tile, h, w)-sized tiles) has sides divisible by 8,
    the UNet's total down/upsampling factor."""
    h, w = ceil(H / 8), ceil(W / 8)
    for _ in range(4):
        if h * w <= tile * tile:                 # whole latent goes through the UNet
            nh, nw = ceil(h / 8) * 8, ceil(w / 8) * 8
        else:                                    # tiles of min(tile, h, w)
            t = min(tile, h, w)
            nh = ceil(h / 8) * 8 if (h == t and t % 8) else h
            nw = ceil(w / 8) * 8 if (w == t and t % 8) else w
        if (nh, nw) == (h, w):
            break
        h, w = nh, nw
    return h * 8, w * 8


def unet_plan(Hp, Wp, tile=TILE, overlap=OVERLAP):
    """(unet input h, w, list of (ofs_y, ofs_x) or None when the UNet runs on the whole latent)."""
    h, w = Hp // 8, Wp // 8
    if h * w <= tile * tile:
        return h, w, None
    t = min(tile, h, w)
    return t, t, tile_grid(h, w, t, overlap)


def tile_grid(h, w, t, overlap=OVERLAP):
    """CompMVR_test._tiled_unet_forward: rows run over x (width), cols over y (height);
    the last row/col is aligned to the edge. Returned in the same row-major order."""
    grid_rows, cur_x = 0, 0
    while cur_x < w:
        cur_x = max(grid_rows * t - overlap * grid_rows, 0) + t
        grid_rows += 1
    grid_cols, cur_y = 0, 0
    while cur_y < h:
        cur_y = max(grid_cols * t - overlap * grid_cols, 0) + t
        grid_cols += 1
    out = []
    for row in range(grid_rows):
        for col in range(grid_cols):
            ofs_x = max(row * t - overlap * row, 0)
            ofs_y = max(col * t - overlap * col, 0)
            if row == grid_rows - 1:
                ofs_x = w - t
            if col == grid_cols - 1:
                ofs_y = h - t
            out.append((ofs_y, ofs_x))
    return out


def gaussian_weights(tile_width, tile_height):
    """CompMVR_test._gaussian_weights (float64, shape (tile_height, tile_width)), including its
    x midpoint (w-1)/2 and y midpoint h/2."""
    var = 0.01
    midpoint = (tile_width - 1) / 2
    x_probs = [exp(-(x - midpoint) ** 2 / (tile_width ** 2) / (2 * var)) / sqrt(2 * pi * var)
               for x in range(tile_width)]
    midpoint = tile_height / 2
    y_probs = [exp(-(y - midpoint) ** 2 / (tile_height ** 2) / (2 * var)) / sqrt(2 * pi * var)
               for y in range(tile_height)]
    return np.outer(y_probs, x_probs)


def load_rgb(path, resize8=False):
    """RGB uint8 HWC; with resize8, LANCZOS-resized to (W - W%8, H - H%8) like the paper's
    load_lq / load_gt (a no-op when both sides are already multiples of 8)."""
    im = Image.open(path).convert("RGB")
    if resize8:
        W, H = im.size
        im = im.resize((W - W % 8, H - H % 8), Image.LANCZOS)
    return np.asarray(im)


def frame_hw(path, resize8=False):
    """(H, W) the pipeline works at, read from the header only."""
    W, H = Image.open(path).size
    return (H - H % 8, W - W % 8) if resize8 else (H, W)


def load_chunk(chunk_frames, Hp, Wp, resize8=False):
    """Compressed frames -> lq01 (V,3,Hp,Wp) float32 in [0,1], edge-padded; (H, W) before padding."""
    imgs = [load_rgb(p, resize8) for _, p, _ in chunk_frames]
    H, W = imgs[0].shape[:2]
    arr = np.stack([np.pad(im, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="edge") for im in imgs])
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2).astype(np.float32) / 255.0), (H, W)


def to_uint8_like_topil(img_pm1):
    """[-1,1] (3,H,W) -> uint8 HWC the way main_test.py does it:
    ToPILImage(out * 0.5 + 0.5), i.e. mul(255) then truncation to uint8."""
    x = np.clip(img_pm1.astype(np.float32) * 0.5 + 0.5, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8).transpose(1, 2, 0)


def out_path(out_root, method, seq_name, n):
    return op.join(out_root, method, seq_name, f"frame_{n:04d}.png")


def save_png(arr_hwc_u8, path):
    os.makedirs(op.dirname(path), exist_ok=True)
    Image.fromarray(arr_hwc_u8).save(path)


def add_data_args(p):
    p.add_argument("--testset_root", default=None,
                   help="paper testset root (e.g. dataset/testset); if set, --comp_root/--gt_root are ignored")
    p.add_argument("--dataset", default="Free", help="testset dataset folder: Free, CO3Dv2, Re10k")
    p.add_argument("--comp_root", default="dataset/validset_v2/comp")
    p.add_argument("--gt_root", default="dataset/validset_v2/gt")
    p.add_argument("--codecs", default=None, help="default: HEVC (validset), every codec (testset)")
    p.add_argument("--qps", default=None, help="e.g. 27,42 or QP27,QP42; default: 26,38,50 (validset), all (testset)")
    p.add_argument("--scenes", default=None, help="comma-separated subset, e.g. horns,Train")
    p.add_argument("--out_root", default=None,
                   help="default: results/eval (validset), results/eval_<dataset> (testset)")


def resolve_data_args(args):
    """Fill the layout-dependent defaults (idempotent)."""
    if args.out_root is None:
        args.out_root = f"results/eval_{args.dataset}" if args.testset_root else "results/eval"
    return args


def sequences_from_args(args):
    resolve_data_args(args)
    scenes = set(args.scenes.split(",")) if args.scenes else None
    if args.testset_root:
        return list_testset(args.testset_root, args.dataset,
                            codecs=set(args.codecs.split(",")) if args.codecs else None,
                            qps={qp_number(q) for q in args.qps.split(",")} if args.qps else None,
                            scenes=scenes)
    return list_sequences(args.comp_root, args.gt_root,
                          codecs=tuple((args.codecs or "HEVC").split(",")),
                          qps=tuple(qp_number(q) for q in (args.qps or "26,38,50").split(",")),
                          scenes=scenes)
