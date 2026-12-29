"""
summarize_repeats.py

Summarizes repeated profiling runs (scripts/profile_repeat.sh) as mean +- std over runs.

Each run of profile_modules.py already averages its iterations; this script takes the
per-run mean of every stage (tags "<config>_rep<N>") and reports, per config and resolution:
    mean over runs  +-  sample std over runs   (n = number of runs)
plus the change of all_opt against baseline.

    python scripts/summarize_repeats.py results/profile/profile_repeat.csv
Writes <csv>_summary.csv next to the input.
Only the Python standard library is used, so it also runs outside the container.
"""

import csv
import re
import sys
import os.path as op
from collections import defaultdict
from statistics import mean, stdev

MAIN_STAGES = ["cpe_embed", "artifact_estimator", "vae_encode", "unet",
               "inter:view_attn", "inter:temporal_conv", "vae_decode", "e2e"]
REP = re.compile(r"^(?P<cfg>.+?)(?:_r\d+)?_rep(?P<rep>\d+)$")


def fnum(s):
    return float(s) if s not in ("", None) else None


def load(path):
    """-> data[(cfg, H, W)][stage] = {"ms": [per run], "peak": [per run]}"""
    data = defaultdict(lambda: defaultdict(lambda: {"ms": [], "peak": []}))
    views = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m = REP.match(row["tag"])
            if not m or row["stage"].startswith("weights:"):
                continue
            key = (m.group("cfg"), int(row["H"]), int(row["W"]))
            d = data[key][row["stage"]]
            ms, peak = fnum(row["mean_ms"]), fnum(row["peak_alloc_mib"])
            if ms is not None:
                d["ms"].append(ms)
            if peak is not None:
                d["peak"].append(peak)
            views[key] = int(row["views"])
    return data, views


def ms_str(vals, nd=1):
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{mean(vals):.{nd}f} ± {stdev(vals):.{nd}f}"


def pct(new, old):
    return f"{100.0 * (mean(new) - mean(old)) / mean(old):+.1f}%" if new and old else "-"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/summarize_repeats.py <profile_repeat.csv>")
    path = sys.argv[1]
    data, views = load(path)
    if not data:
        raise SystemExit(f"[ERROR] no '<config>_rep<N>' tags in {path}")

    out_rows = []
    for H, W in sorted({(h, w) for _, h, w in data}):
        cfgs = sorted({c for c, h, w in data if (h, w) == (H, W)},
                      key=lambda c: (c != "baseline", c))  # baseline first
        base = data.get(("baseline", H, W))
        print(f"\n=== {H}x{W}, {views.get((cfgs[0], H, W), '?')} views per call ===")
        head = f"{'stage':<22}" + "".join(f"{c + ' (ms)':>24}" for c in cfgs)
        if base and "all_opt" in cfgs:
            head += f"{'all_opt vs base':>17}"
        print(head)
        print("-" * len(head))
        for st in MAIN_STAGES:
            line = f"{st:<22}"
            for c in cfgs:
                line += f"{ms_str(data[(c, H, W)][st]['ms']):>24}"
            if base and "all_opt" in cfgs:
                line += f"{pct(data[('all_opt', H, W)][st]['ms'], base[st]['ms']):>17}"
            print(line)
        # e2e peak memory and throughput
        line_p = f"{'peak VRAM (GiB)':<22}"
        line_t = f"{'throughput (frames/s)':<22}"
        for c in cfgs:
            e = data[(c, H, W)]["e2e"]
            line_p += f"{ms_str([p / 1024 for p in e['peak']], 2):>24}"
            fps = [views[(c, H, W)] * 1000.0 / x for x in e["ms"]]
            line_t += f"{ms_str(fps, 2):>24}"
        if base and "all_opt" in cfgs:
            line_p += f"{pct(data[('all_opt', H, W)]['e2e']['peak'], base['e2e']['peak']):>17}"
        print(line_p)
        print(line_t)
        n_runs = {c: len(data[(c, H, W)]["e2e"]["ms"]) for c in cfgs}
        print(f"runs per config: {n_runs}   (mean ± sample std over runs)")

        for c in cfgs:
            for st, d in data[(c, H, W)].items():
                ms = d["ms"]
                out_rows.append([c, H, W, st, len(ms),
                                 f"{mean(ms):.3f}" if ms else "",
                                 f"{stdev(ms):.3f}" if len(ms) > 1 else "",
                                 f"{mean(d['peak']):.1f}" if d["peak"] else "",
                                 f"{stdev(d['peak']):.1f}" if len(d["peak"]) > 1 else ""])

    root, _ = op.splitext(path)
    out = f"{root}_summary.csv"
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["config", "H", "W", "stage", "runs", "mean_ms", "std_ms",
                     "mean_peak_mib", "std_peak_mib"])
        wr.writerows(out_rows)
    print(f"\n[Saved] {out}")


if __name__ == "__main__":
    main()
