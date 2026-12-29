"""Full-resolution speed: PyTorch FP16 (torch_eval.py timing.csv) vs TensorRT (trt_build_eval.py timing.json).

    python scripts/speed_table.py                       # pytorch_fp16 vs trt_engines/eval/fp16
    python scripts/speed_table.py --torch_methods pytorch_fp16,pytorch_opt --trt fp16,int8

PyTorch: wall time of one 4-view call with the inputs already on the GPU (cuda synchronize before and
after; PNG loading/saving not included), median over the chunks of each resolution; the first chunk of
each resolution is dropped (cuDNN autotuning / allocator warm-up).
TensorRT: GPU compute time summed over the engines (trtexec median), so it has no launch overhead and
reads a little faster than a wall-clock measurement would. Plain Python, no torch needed.
"""
import argparse
import csv
import json
import os.path as op
import statistics as st
from collections import defaultdict


def torch_times(path):
    by_res = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by_res[(int(r["W"]), int(r["H"]))].append(float(r["seconds"]) * 1000)
    out = {}
    for k, v in by_res.items():
        v = v[1:] if len(v) > 1 else v
        out[k] = (st.median(v), len(v))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_root", default="results/eval")
    p.add_argument("--torch_methods", default="pytorch_fp16")
    p.add_argument("--engine_root", default="trt_engines/eval")
    p.add_argument("--trt", default="fp16", help="comma-separated engine sets under --engine_root")
    p.add_argument("--out", default=None, help="default: <eval_root>/speed.csv")
    p.add_argument("--all", action="store_true",
                   help="also list TensorRT resolutions with no PyTorch timing (e.g. other datasets)")
    args = p.parse_args()
    args.out = args.out or op.join(args.eval_root, "speed.csv")

    cols, data = [], {}
    for m in args.torch_methods.split(","):
        f = op.join(args.eval_root, m, "timing.csv")
        if not op.exists(f):
            print(f"[skip] {f} not found")
            continue
        cols.append(m)
        for res, (ms, n) in torch_times(f).items():
            data.setdefault(res, {})[m] = ms
    for t in args.trt.split(","):
        f = op.join(args.engine_root, t, "timing.json")
        if not op.exists(f):
            print(f"[skip] {f} not found")
            continue
        name = f"trt_{t}"
        cols.append(name)
        for k, v in json.load(open(f)).items():
            W, H = map(int, k.split("x"))
            if v.get("chunk_ms"):
                data.setdefault((W, H), {})[name] = v["chunk_ms"]
    if not cols:
        raise SystemExit("[ERROR] no timing found")

    base = cols[0]
    head = f"{'resolution':<12}" + "".join(f"{c:>15}" for c in cols) + "".join(
        f"{'speedup ' + c:>24}" if c != base else "" for c in cols)
    print(f"\nms per 4-view call (frames/s = 4000 / ms), speedup vs {base}\n" + head + "\n" + "-" * len(head))
    rows = []
    torch_cols = [c for c in cols if not c.startswith("trt_")]
    for res in sorted(data, key=lambda r: r[0] * r[1]):
        d = data[res]
        if torch_cols and not args.all and not any(c in d for c in torch_cols):
            continue
        line = f"{res[0]}x{res[1]:<7}" + "".join(f"{d[c]:>15.1f}" if c in d else f"{'-':>15}" for c in cols)
        for c in cols:
            if c != base:
                line += f"{d[base] / d[c]:>23.2f}x" if (c in d and base in d) else f"{'-':>24}"
        print(line)
        rows.append([f"{res[0]}x{res[1]}"] + [f"{d[c]:.1f}" if c in d else "" for c in cols])
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["resolution"] + [f"{c}_ms" for c in cols])
        w.writerows(rows)
    print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
