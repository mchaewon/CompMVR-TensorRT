"""Speed and energy of a Jetson run: trt_eval.py timing.csv + tegrastats power.log + the engine
GPU timings of trt_build_eval.py (timing.json).

    python3 scripts/jetson/summary.py --run_dir results/eval_Free/trt_fp16_orin --engine_dir trt_engines/eval/fp16
"""
import re
import csv
import json
import os.path as op
import argparse
import statistics as st


def rails(path, min_gpu=50):
    """mean power (W) of each VDD_* rail in a tegrastats log ('VDD_IN 5123mW/5001mW ...'), over the
    samples where the GPU is busy (GR3D_FREQ >= min_gpu %), so engine loading and any idle time
    before 'tegrastats --stop' (e.g. waiting for a sudo password) do not dilute the average."""
    vals, n_all = {}, 0
    for line in open(path, errors="replace"):
        g = re.search(r"GR3D_FREQ (\d+)%", line)
        n_all += 1
        if g and int(g.group(1)) < min_gpu:
            continue
        for name, cur in re.findall(r"(VDD_[A-Z0-9_]+) (\d+)mW", line):
            vals.setdefault(name, []).append(int(cur) / 1000)
    return {k: st.mean(v) for k, v in vals.items() if v}, len(next(iter(vals.values()), [])), n_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--engine_dir", default="trt_engines/eval/fp16")
    args = p.parse_args()

    rows = list(csv.DictReader(open(op.join(args.run_dir, "timing.csv"))))
    secs = [float(r["seconds"]) for r in rows]
    frames = sum(int(r["real_frames"]) for r in rows)
    steady = secs[1:] if len(secs) > 1 else secs           # the first call includes warm-up
    chunk_s = st.median(steady)
    print(f"\nchunks {len(rows)}, frames {frames}")
    print(f"end-to-end (pipeline, incl. CPU work): {chunk_s * 1000:.0f} ms per 4 views (median) "
          f"-> {4 / chunk_s:.2f} frames/s")

    gpu = json.load(open(op.join(args.engine_dir, "timing.json"))) if op.exists(op.join(args.engine_dir, "timing.json")) else {}
    for k, v in gpu.items():
        if v.get("chunk_ms"):
            print(f"engine GPU time {k}: {v['chunk_ms']:.0f} ms per 4 views -> {4000 / v['chunk_ms']:.2f} frames/s "
                  f"(VAE {4 // v.get('vae_batch', 4)} call(s) per chunk)")

    log = op.join(args.run_dir, "power.log")
    if op.exists(log):
        mean_w, n, n_all = rails(log)
        if mean_w:
            print(f"power while the GPU is busy ({n} of {n_all} samples, 0.5 s each): "
                  + ", ".join(f"{k} {v:.1f} W" for k, v in sorted(mean_w.items())))
            total = mean_w.get("VDD_IN")
            if total:
                print(f"energy efficiency (VDD_IN, whole module): {4 / chunk_s / total:.3f} frames/s per W, "
                      f"{total * chunk_s / 4:.2f} J per frame")


if __name__ == "__main__":
    main()
