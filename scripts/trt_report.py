"""
trt_report.py

Summarizes the TensorRT engines built by scripts/trt_build.sh:

  1. speed   GPU compute time per part (trtexec --noDataTransfers, median) next to the PyTorch
             stage times measured earlier (results/profile/*.csv): baseline and all_opt
  2. memory  activation memory per engine and engine size
  3. attention check: if TensorRT had kept the attention as separate MatMul -> Softmax -> MatMul,
             the engine would need memory for at least the largest attention matrix. The report
             puts that size next to the engine's activation memory, and lists the layers whose
             names point to fused attention (mha / fmha / flash) or to a separate softmax.
  4. slowest layers per part (trtexec --exportProfile)

    python scripts/trt_report.py --engine_dir trt_engines/4x512x512/fp16 \
                                 --onnx_dir onnx_export/4x512x512
Standard library only.
"""

import os.path as op
import re
import csv
import json
import argparse

PARTS = ["cpe", "encoder", "unet", "decoder"]
GIB, MIB = 1024 ** 3, 1024 ** 2

# PyTorch stages (profile_modules.py) that make up each exported part
TORCH_STAGES = {
    "cpe": ["cpe_embed", "proj_embed"],
    "encoder": ["vae_encode", "artifact_estimator", "spatial_r_adapter"],
    "unet": ["unet"],
    "decoder": ["vae_decode"],
}


# ---------------- logs ----------------
def read(path):
    return open(path, errors="replace").read() if op.exists(path) else ""


def parse_build(text):
    r = {}
    m = re.search(r"Engine built in\s+([\d.]+)\s*sec", text)
    r["build_s"] = float(m.group(1)) if m else None
    m = re.search(r"Total Activation Memory:\s*([\d.]+)\s*(bytes|B|MiB|KiB|GiB)?", text)
    if m:
        unit = (m.group(2) or "bytes").lower()
        scale = {"bytes": 1, "b": 1, "kib": 1024, "mib": MIB, "gib": GIB}[unit]
        r["act_bytes"] = float(m.group(1)) * scale
    else:
        r["act_bytes"] = None
    return r


def parse_bench(text):
    r = {}
    # the per-inference line ("GPU Compute Time: min = ..."), not "Total GPU Compute Time: 10.1 s"
    m = None
    for m in re.finditer(r"(?<!Total )GPU Compute Time:\s*(min = .*)", text):
        pass
    if m:
        line = m.group(1)
        for key, pat in (("min", r"min = ([\d.]+) ms"), ("mean", r"mean = ([\d.]+) ms"),
                         ("median", r"median = ([\d.]+) ms"), ("p99", r"percentile\(99%\) = ([\d.]+) ms")):
            mm = re.search(pat, line)
            r[key] = float(mm.group(1)) if mm else None
    m = re.search(r"IExecutionContext creation: CPU \+(\d+), GPU \+(\d+)", text)
    r["ctx_gpu_mib"] = float(m.group(2)) if m else None
    return r


def load_profile(path):
    """trtexec --exportProfile: [{"count": n}, {"name", "averageMs", "percentage", ...}, ...]"""
    if not op.exists(path):
        return []
    try:
        data = json.load(open(path))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and "name" in d]


def load_layers(path):
    if not op.exists(path):
        return []
    try:
        data = json.load(open(path))
    except json.JSONDecodeError:
        return []
    layers = data.get("Layers", []) if isinstance(data, dict) else data
    return [l if isinstance(l, dict) else {"Name": str(l)} for l in layers]


# ---------------- PyTorch numbers ----------------
def torch_times(H, W):
    """{"baseline": {stage: ms}, "all_opt": {...}} from the repeat summary or profile_opt.csv."""
    out, src = {}, None
    summ = "results/profile/profile_repeat_summary.csv"
    if op.exists(summ):
        for row in csv.DictReader(open(summ)):
            if int(row["H"]) == H and int(row["W"]) == W and row["mean_ms"]:
                out.setdefault(row["config"], {})[row["stage"]] = float(row["mean_ms"])
        src = summ if out else None
    if not out:
        prof = "results/profile/profile_opt.csv"
        tags = ({"baseline": "baseline_fp16", "all_opt": "all_opt"} if H == 512 else
                {"baseline": f"baseline_fp16_r{H}", "all_opt": f"all_opt_r{H}"})
        if op.exists(prof):
            for row in csv.DictReader(open(prof)):
                for cfg, tag in tags.items():
                    if row["tag"] == tag and int(row["H"]) == H and row["mean_ms"]:
                        out.setdefault(cfg, {})[row["stage"]] = float(row["mean_ms"])
            src = prof if out else None
    return out, src


def part_ms(stages, part):
    vals = [stages.get(s) for s in TORCH_STAGES[part]]
    return sum(v for v in vals if v is not None) if any(v is not None for v in vals) else None


def fmt(x, nd=1, suffix=""):
    return "-" if x is None else f"{x:.{nd}f}{suffix}"


# ---------------- attention check ----------------
def attention_sizes(man, bytes_per):
    """Size of the largest attention-score matrix in each part, if it were materialized."""
    V, h, w = man["views"], man["height"] // 8, man["width"] // 8
    n = h * w
    return {
        # view attention: all views' tokens attend jointly, 320 ch / 64 = 5 heads, batch 1
        "unet": max(5 * (V * n) ** 2, V * 5 * n ** 2) * bytes_per,
        # VAE mid-block attention at the latent resolution, 1 head
        "decoder": V * n ** 2 * bytes_per,
        "encoder": V * n ** 2 * bytes_per,
        "cpe": None,
    }


ATTN_KEYS = ("mha", "fmha", "flash")


def attention_evidence(layers, profile):
    fused, softmax = [], []
    for l in layers:
        txt = " ".join(str(l.get(k, "")) for k in ("Name", "LayerType", "TacticName")).lower()
        if any(k in txt for k in ATTN_KEYS):
            fused.append(l.get("Name", ""))
        if "softmax" in str(l.get("LayerType", "")).lower():
            softmax.append(l.get("Name", ""))
    prof_fused = [d for d in profile if any(k in d["name"].lower() for k in ATTN_KEYS)]
    return fused, softmax, prof_fused


# ---------------- main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine_dir", required=True)
    p.add_argument("--onnx_dir", required=True)
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    H, W, V = man["height"], man["width"], man["views"]
    prec = op.basename(op.normpath(args.engine_dir))
    bytes_per = 4 if prec == "fp32" else 2
    parts = [n for n in PARTS if op.exists(op.join(args.engine_dir, f"{n}.engine"))]

    rows = {}
    for n in parts:
        b = parse_build(read(op.join(args.engine_dir, f"{n}_build.log")))
        t = parse_bench(read(op.join(args.engine_dir, f"{n}_bench.log")))
        size = op.getsize(op.join(args.engine_dir, f"{n}.engine")) / MIB
        rows[n] = dict(b, **t, size_mib=size)

    tt, src = torch_times(H, W)
    base, opt = tt.get("baseline", {}), tt.get("all_opt", {})

    print(f"=== TensorRT {prec}, {V} views x {H}x{W} ({args.engine_dir}) ===")
    print(f"PyTorch reference: {src or 'not found (results/profile/*.csv)'}")
    head = (f"{'part':<9}{'PyTorch base':>13}{'PyTorch opt':>12}{'TRT median':>11}{'TRT p99':>9}"
            f"{'vs opt':>8}{'vs base':>8}{'act mem':>10}{'engine':>10}{'build':>8}")
    print("\n" + head)
    print("-" * len(head))
    tot = {"base": 0.0, "opt": 0.0, "trt": 0.0}
    complete = True
    for n in parts:
        r = rows[n]
        pb, po, tr = part_ms(base, n), part_ms(opt, n), r.get("median")
        for k, v in (("base", pb), ("opt", po), ("trt", tr)):
            if v is None:
                complete = False
            else:
                tot[k] += v
        sp_o = f"{po / tr:.2f}x" if po and tr else "-"
        sp_b = f"{pb / tr:.2f}x" if pb and tr else "-"
        act = fmt(r["act_bytes"] / GIB, 2, "G") if r["act_bytes"] is not None else "-"
        print(f"{n:<9}{fmt(pb):>13}{fmt(po):>12}{fmt(tr, 2):>11}{fmt(r.get('p99'), 2):>9}"
              f"{sp_o:>8}{sp_b:>8}{act:>10}{fmt(r['size_mib'], 0, 'M'):>10}{fmt(r['build_s'], 0, 's'):>8}")
    if complete and len(parts) == len(PARTS):
        print("-" * len(head))
        print(f"{'sum':<9}{tot['base']:>13.1f}{tot['opt']:>12.1f}{tot['trt']:>11.2f}{'':>9}"
              f"{tot['opt'] / tot['trt']:>7.2f}x{tot['base'] / tot['trt']:>7.2f}x")
        print(f"\nthroughput: PyTorch opt {1000 * V / tot['opt']:.2f} -> TensorRT "
              f"{1000 * V / tot['trt']:.2f} frames/s  (sum of parts; one-step update not included, ~0.2 ms)")
    print("times in ms per call of 4 views; GPU compute time with inputs already on the GPU.")

    # attention check
    sizes = attention_sizes(man, bytes_per)
    print("\n=== attention: materialized or fused? ===")
    for n in parts:
        need = sizes.get(n)
        if not need:
            continue
        act = rows[n]["act_bytes"]
        layers = load_layers(op.join(args.engine_dir, f"{n}_layers.json"))
        profile = load_profile(op.join(args.engine_dir, f"{n}_profile.json"))
        fused, softmax, prof_fused = attention_evidence(layers, profile)
        if act is None:
            verdict = "activation memory not found in the build log"
        elif act < need:
            verdict = ("activation memory is smaller than one attention matrix "
                       "-> the scores are not stored whole (fused attention)")
        elif need < 0.25 * act:
            verdict = ("inconclusive: the attention matrix is small next to the conv activations "
                       "-> go by the layer names below")
        else:
            verdict = "activation memory could hold the attention matrix -> check the layers below"
        print(f"{n}: largest attention matrix {need / GIB:.2f} GiB, activation memory "
              f"{fmt(act / GIB if act is not None else None, 2)} GiB -> {verdict}")
        print(f"    layers named like fused attention (mha/fmha/flash): {len(fused)} in layer info, "
              f"{len(prof_fused)} in profile ({sum(d.get('averageMs', 0) for d in prof_fused):.2f} ms)")
        print(f"    separate Softmax layers: {len(softmax)}")
        for name in (fused or [d["name"] for d in prof_fused])[:3]:
            print(f"      e.g. {name[:110]}")

    # slowest layers
    print(f"\n=== slowest {args.top} layers per part ===")
    for n in parts:
        prof = sorted(load_profile(op.join(args.engine_dir, f"{n}_profile.json")),
                      key=lambda d: -d.get("averageMs", 0))
        if not prof:
            continue
        print(f"{n}:")
        for d in prof[:args.top]:
            print(f"    {d.get('averageMs', 0):8.3f} ms {d.get('percentage', 0):5.1f}%  {d['name'][:100]}")


if __name__ == "__main__":
    main()
