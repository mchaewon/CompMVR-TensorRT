"""
int8_sensitivity.py

Mixed INT8/FP16 for the VAE: find which blocks can run in INT8 without hurting the output.

Full INT8 (quantize_int8.py) made the VAE 1.5-1.9x faster but moved the 4-view output to
27 dB from FP32. This script keeps the calibration from that run and, block by block, decides
which convs stay INT8:

  1. "only <block>": one block (down_blocks.i / mid_block / up_blocks.i / ...) in INT8,
     everything else FP16 -> how much each block alone costs in PSNR and saves in time
  2. greedy: add blocks from least to most harmful, keep a block only if the chain PSNR stays
     >= --min_psnr (FP32 reference, the other parts FP16)
  3. the encoder and decoder choices together -> final chain PSNR and time

A conv is put back to FP16 by wiring its inputs past their QuantizeLinear -> DequantizeLinear
pair (ModelOpt quantizes both the activation and the weight input this way), so no
recalibration is needed. Each configuration is built with trtexec and measured on the saved
reference input (onnx_export/4x512x512/reference).

    python scripts/int8_sensitivity.py --onnx_dir onnx_export/4x512x512 \
        --fp16_engines trt_engines/4x512x512/fp16 --min_psnr 50
Output: <work_dir>/sensitivity.json, <onnx_dir>/int8_mixed/<part>/model.onnx, then
    INT8_SRC=onnx_export/4x512x512/int8_mixed PREC=int8 bash scripts/trt_build.sh
Apply the same choice to another export (e.g. the dynamic one):
    python scripts/int8_sensitivity.py --apply results/int8_sensitivity/sensitivity.json \
        --onnx_dir onnx_export/4xdynamic          # needs <onnx_dir>/int8 from quantize_int8.py
"""

import os
import os.path as op
import re
import sys
import json
import shutil
import argparse
import subprocess

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, op.abspath(op.dirname(__file__)))
from trt_report import parse_bench  # noqa: E402

PARTS = ["encoder", "decoder"]


# ---------------- graph edits ----------------
def producers(g):
    return {o: n for n in g.node for o in n.output}


def block_of(name):
    m = re.search(r"(down_blocks|up_blocks)\.(\d+)", name)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    if "mid_block" in name:
        return "mid_block"
    for key in ("artifact_estimator", "r_spatial_adapter"):
        if key in name:
            return key
    return "other"


def quantized_convs(model):
    prod = producers(model.graph)
    return [n for n in model.graph.node if n.op_type == "Conv" and any(
        t in prod and prod[t].op_type == "DequantizeLinear" for t in n.input[:2])]


def unquantize_except(model, keep_convs):
    """Full precision everywhere except the inputs of the Conv nodes in keep_convs.

    Every edge DequantizeLinear -> consumer is rewired past its QuantizeLinear -> DequantizeLinear
    pair, unless the consumer is a kept Conv. This also covers Q/DQ pairs that ModelOpt shares
    between a conv and a residual Add (inserted for Conv+Add INT8 fusion), which would otherwise
    keep the residual path quantized.
    """
    g = model.graph
    prod = producers(g)
    inits = {t.name: t for t in g.initializer}
    consts = {n.output[0]: n.attribute[0].t for n in g.node if n.op_type == "Constant" and n.attribute}
    fp32 = {}

    def arr(name):
        return numpy_helper.to_array(inits[name] if name in inits else consts[name])

    def source(dq):
        src = dq.input[0]
        q = prod.get(src)
        if q is not None and q.op_type == "QuantizeLinear":
            return q.input[0]
        if src in inits or src in consts:                  # int8 weights stored directly
            if src not in fp32:
                w = arr(src).astype(np.float32)
                scale = arr(dq.input[1]).astype(np.float32)
                zp = arr(dq.input[2]).astype(np.float32) if len(dq.input) > 2 and dq.input[2] else 0.0
                axis = next((a.i for a in dq.attribute if a.name == "axis"), 1)
                if np.ndim(scale) == 1:
                    shape = [1] * w.ndim
                    shape[axis] = -1
                    scale = scale.reshape(shape)
                    zp = np.reshape(zp, shape) if np.ndim(zp) == 1 else zp
                t = numpy_helper.from_array(((w - zp) * scale).astype(np.float32), name=src + "_fp32")
                g.initializer.append(t)
                fp32[src] = t.name
            return fp32[src]
        return None

    for n in g.node:
        if n.op_type == "Conv" and n.name in keep_convs:
            continue
        for i, t in enumerate(n.input):
            dq = prod.get(t)
            if dq is not None and dq.op_type == "DequantizeLinear":
                src = source(dq)
                if src is not None:
                    n.input[i] = src
    prune(model)


def count_qdq(model):
    return sum(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in model.graph.node)


def trt_flags(model):
    """--int8 only when the graph has Q/DQ nodes. With --int8 and no Q/DQ (and no calibrator),
    trtexec fills in placeholder INT8 ranges for speed testing, and the output is garbage."""
    return ["--fp16", "--int8"] if count_qdq(model) else ["--fp16"]


def write_mixed(int8_model, chosen_blocks, path):
    """Mixed ONNX for one part, or no file at all when no block stays INT8 (the part then uses
    its FP16 engine: trt_build.sh / trt_build_eval.py fall back to it)."""
    d = op.dirname(path)
    shutil.rmtree(d, ignore_errors=True)
    if not chosen_blocks:
        return False
    save(variant(int8_model, set(chosen_blocks)), path)
    return True


def prune(model):
    g = model.graph
    keep_out = {o.name for o in g.output}
    while True:
        used = {t for n in g.node for t in n.input} | keep_out
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {t for n in g.node for t in n.input}
    for t in [t for t in g.initializer if t.name not in used]:
        g.initializer.remove(t)


def variant(int8_model, keep_blocks):
    """Copy of the INT8 model where only convs in keep_blocks stay quantized."""
    m = onnx.ModelProto()
    m.CopyFrom(int8_model)
    keep = {n.name for n in quantized_convs(m) if block_of(n.name) in keep_blocks}
    unquantize_except(m, keep)
    return m


def save(model, path):
    os.makedirs(op.dirname(path), exist_ok=True)
    big = model.ByteSize() > 1.8e9
    onnx.save_model(model, path, save_as_external_data=big, all_tensors_to_one_file=True,
                    location="model.onnx.data" if big else None)


# ---------------- TensorRT ----------------
def trtexec():
    return shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"


def build_and_time(onnx_path, flags, seconds=3):
    d = op.dirname(onnx_path)
    eng = op.join(d, "model.engine")
    for cmd, log in (([trtexec(), f"--onnx={onnx_path}", f"--saveEngine={eng}", *flags, "--skipInference"],
                      op.join(d, "build.log")),
                     ([trtexec(), f"--loadEngine={eng}", "--noDataTransfers", "--useSpinWait",
                       "--warmUp=500", f"--duration={seconds}"], op.join(d, "bench.log"))):
        with open(log, "w") as f:
            if subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode:
                print(open(log).read()[-2000:])
                raise SystemExit(f"[ERROR] trtexec failed: {log}")
    return eng, parse_bench(open(op.join(d, "bench.log")).read()).get("median")


class Runner:
    """Runs a TensorRT engine on numpy inputs (polygraphy), loaded once."""

    def __init__(self, path, names_in):
        from polygraphy.backend.common import BytesFromPath
        from polygraphy.backend.trt import EngineFromBytes, TrtRunner
        self.names = names_in
        self.r = TrtRunner(EngineFromBytes(BytesFromPath(path)))
        self.r.activate()

    def __call__(self, *arrays):
        out = self.r.infer({n: np.ascontiguousarray(a, dtype=np.float32) for n, a in zip(self.names, arrays)})
        return {k: np.array(v) for k, v in out.items()}

    def close(self):
        self.r.deactivate()


def psnr_pm1(a, b):
    mse = float(np.mean(((a.astype(np.float64) - b.astype(np.float64)) * 0.5) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def rel_l2(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


# ---------------- search ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx_dir", default="onnx_export/4x512x512")
    p.add_argument("--int8_name", default="int8", help="quantized ONNX folder inside onnx_dir")
    p.add_argument("--fp16_engines", default="trt_engines/4x512x512/fp16")
    p.add_argument("--work_dir", default="results/int8_sensitivity")
    p.add_argument("--parts", default="encoder,decoder")
    p.add_argument("--min_psnr", type=float, default=50.0,
                   help="keep a block in INT8 only while the chain PSNR vs FP32 stays at or above this")
    p.add_argument("--apply", default=None, help="sensitivity.json: write int8_mixed for --onnx_dir and stop")
    args = p.parse_args()

    int8_dir = op.join(args.onnx_dir, args.int8_name)
    out_dir = op.join(args.onnx_dir, "int8_mixed")
    parts = [s for s in args.parts.split(",") if s]

    if args.apply:
        chosen = json.load(open(args.apply))["chosen"]
        for part in parts:
            m8 = onnx.load(op.join(int8_dir, part, "model.onnx"))
            if write_mixed(m8, chosen[part], op.join(out_dir, part, "model.onnx")):
                print(f"[Apply] {part}: INT8 blocks {chosen[part]} -> {out_dir}/{part}/model.onnx")
            else:
                print(f"[Apply] {part}: no INT8 block chosen -> stays FP16 (no file in {out_dir})")
        return

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    P, a = man["parts"], man["alpha_cumprod"]
    ref = np.load(op.join(args.onnx_dir, "reference", "pipeline.npz"))
    fp16 = {n: op.join(args.fp16_engines, f"{n}.engine") for n in ("cpe", "encoder", "unet", "decoder")}

    # FP16 pipeline pieces, computed once
    cpe = Runner(fp16["cpe"], P["cpe"]["inputs"])
    emb = cpe(ref["lq01"])["emb"]
    cpe.close()
    enc16 = Runner(fp16["encoder"], P["encoder"]["inputs"])
    e16 = enc16(ref["lq"])
    enc16.close()
    unet16 = Runner(fp16["unet"], P["unet"]["inputs"])
    dec16 = Runner(fp16["decoder"], P["decoder"]["inputs"])

    def chain(enc_out=None, dec_runner=None):
        e = enc_out or e16
        eps = unet16(e["z_unet"], emb)["eps"]
        x0 = (e["z"] - np.sqrt(1.0 - a) * eps) / np.sqrt(a)
        return (dec_runner or dec16)(x0)["img"]

    base_img = chain()
    base_psnr = psnr_pm1(base_img, ref["img"])
    fp16_ms = {n: parse_bench(open(op.join(args.fp16_engines, f"{n}_bench.log")).read()).get("median")
               for n in PARTS}
    print(f"[Base] all FP16: chain PSNR {base_psnr:.2f} dB vs FP32; "
          f"encoder {fp16_ms['encoder']} ms, decoder {fp16_ms['decoder']} ms")

    def evaluate(part, keep, tag):
        m = variant(int8_model[part], set(keep))
        path = op.join(args.work_dir, part, tag, "model.onnx")
        save(m, path)
        eng, ms = build_and_time(path, trt_flags(m))
        r = Runner(eng, P[part]["inputs"])
        if part == "encoder":
            out = r(ref["lq"])
            part_err = rel_l2(out["z"], np.load(op.join(args.onnx_dir, "reference", "encoder.npz"))["z"])
            img = chain(enc_out=out)
        else:
            img = chain(dec_runner=r)
            dref = np.load(op.join(args.onnx_dir, "reference", "decoder.npz"))
            part_err = rel_l2(r(dref["x0"])["img"], dref["img"])
        r.close()
        res = dict(tag=tag, int8_blocks=sorted(keep), qdq_nodes=count_qdq(m), ms=ms,
                   saved_ms=(fp16_ms[part] - ms) if (ms and fp16_ms[part]) else None,
                   part_rel_l2=part_err, chain_psnr=psnr_pm1(img, ref["img"]))
        print(f"  [{part}] {tag:<28} {fmt(ms)} ms (saves {fmt(res['saved_ms'])}), "
              f"part rel_l2 {part_err:.2e}, chain {res['chain_psnr']:.2f} dB, Q/DQ nodes {res['qdq_nodes']}",
              flush=True)
        return res

    def fmt(x):
        return "-" if x is None else f"{x:.1f}"

    int8_model, results, chosen = {}, {}, {}
    for part in parts:
        int8_model[part] = onnx.load(op.join(int8_dir, part, "model.onnx"))
        blocks = sorted({block_of(n.name) for n in quantized_convs(int8_model[part])})
        counts = {b: sum(block_of(n.name) == b for n in quantized_convs(int8_model[part])) for b in blocks}
        print(f"\n=== {part}: quantized convs per block {counts}")
        res = {"all": evaluate(part, blocks, "all")}
        for b in blocks:
            res[f"only:{b}"] = evaluate(part, [b], f"only_{b}")
        order = sorted(blocks, key=lambda b: -res[f"only:{b}"]["chain_psnr"])
        keep = []
        for b in order:
            r = evaluate(part, keep + [b], "greedy_" + "+".join(keep + [b]).replace(".", ""))
            if r["chain_psnr"] >= args.min_psnr:
                keep.append(b)
                res["greedy"] = r
        chosen[part] = keep
        results[part] = res
        print(f"[{part}] INT8 blocks kept (chain >= {args.min_psnr} dB): {keep or 'none'}")

    # both choices together
    final = {}
    for part in parts:
        if not write_mixed(int8_model[part], chosen[part], op.join(out_dir, part, "model.onnx")):
            print(f"[{part}] no INT8 block chosen -> stays FP16")
    if set(parts) == set(PARTS):
        engs = {}
        for part in PARTS:
            path = op.join(args.work_dir, part, "final", "model.onnx")
            mf = variant(int8_model[part], set(chosen[part]))
            save(mf, path)
            engs[part], final[f"{part}_ms"] = build_and_time(path, trt_flags(mf))
        er = Runner(engs["encoder"], P["encoder"]["inputs"])
        dr = Runner(engs["decoder"], P["decoder"]["inputs"])
        final["chain_psnr"] = psnr_pm1(chain(enc_out=er(ref["lq"]), dec_runner=dr), ref["img"])
        er.close()
        dr.close()
        print(f"\n[Final] encoder {chosen['encoder']} + decoder {chosen['decoder']} in INT8: "
              f"encoder {fmt(final['encoder_ms'])} ms, decoder {fmt(final['decoder_ms'])} ms, "
              f"chain {final['chain_psnr']:.2f} dB (all FP16: {base_psnr:.2f} dB)")
    unet16.close()
    dec16.close()

    os.makedirs(args.work_dir, exist_ok=True)
    json.dump(dict(min_psnr=args.min_psnr, base=dict(chain_psnr=base_psnr, **{f"{k}_ms": v for k, v in fp16_ms.items()}),
                   results=results, chosen=chosen, final=final),
              open(op.join(args.work_dir, "sensitivity.json"), "w"), indent=2)
    print(f"[Saved] {args.work_dir}/sensitivity.json, mixed ONNX in {out_dir}")


if __name__ == "__main__":
    main()
