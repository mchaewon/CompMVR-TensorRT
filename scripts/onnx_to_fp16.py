"""
onnx_to_fp16.py

FP16 copy of the dynamic ONNX export, for small-memory devices (Jetson): weights and math in FP16,
inputs and outputs kept FP32 (a Cast at each), so trt_build_eval.py / trt_eval.py work unchanged.
The UNet goes from ~4 GB to ~2 GB, which halves the file to copy and the memory TensorRT needs
to parse the model when it builds the engine. The TensorRT FP16 engine computes in FP16 anyway,
so the outputs should stay the same; check them with compare_outputs.py (see below).

Run where onnx is installed (e.g. the TensorRT container):
    pip install onnx onnxconverter-common
    python scripts/onnx_to_fp16.py --src onnx_export/4xdynamic --dst onnx_export/4xdynamic_fp16

Check on the server before copying to the device (same engines, built from the FP16 ONNX):
    python scripts/trt_build_eval.py --onnx_dir onnx_export/4xdynamic_fp16 --engine_root trt_engines/eval_w16 \\
        --testset_root dataset/testset --dataset Free --codecs HEVC --qps 42
    python scripts/trt_eval.py --engine_dir trt_engines/eval_w16/fp16 --onnx_dir onnx_export/4xdynamic_fp16 \\
        --method trt_fp16_w16 --testset_root dataset/testset --dataset Free --codecs HEVC --qps 42 --max_chunks 20
    python scripts/compare_outputs.py --out_root results/eval_Free --methods trt_fp16,trt_fp16_w16
"""

import os
import os.path as op
import json
import shutil
import argparse
import tempfile

import onnx
import onnx.numpy_helper
from onnx.external_data_helper import load_external_data_for_model
from onnxconverter_common import float16

PARTS = ("cpe", "encoder", "unet", "decoder")


def fp16_compute_casts(model):
    """Ops that create float tensors from non-float data stay FP32 after the conversion (a Cast
    from a shape value to float, e.g. the attention scale sqrt(C); ConstantOfShape with a float
    fill value), which would meet FP16 tensors at the next Mul/Div; make them produce FP16."""
    F16, F32 = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    # consumers that must keep FP32: ops the converter leaves in FP32, and Resize's roi/scales
    keep32 = set()
    for n in model.graph.node:
        if n.op_type in float16.DEFAULT_OP_BLOCK_LIST:
            keep32.update(n.input)
        elif n.op_type == "Resize":
            keep32.update(n.input[1:3])
    n_cast = n_const = 0
    for n in model.graph.node:
        if n.op_type == "Cast" and n.output[0] not in keep32:
            for a in n.attribute:
                if a.name == "to" and a.i == F32:
                    a.i = F16
                    n_cast += 1
        elif n.op_type == "ConstantOfShape":
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == F32:
                    v = onnx.numpy_helper.to_array(a.t).astype("float16")
                    a.t.CopyFrom(onnx.numpy_helper.from_array(v, a.t.name))
                    n_const += 1
    if n_cast or n_const:
        print(f"  float Casts -> fp16: {n_cast}, ConstantOfShape -> fp16: {n_const}")


def fp32_io(model):
    """FP32 graph inputs/outputs around the FP16 graph, with a Cast at each boundary.

    (onnxconverter-common's keep_io_types rewires a graph output that is also used inside the
    graph, e.g. the encoder's z feeding z_unet, to its FP32 copy, which leaves FP32 and FP16
    inputs on the same Concat; so the graph is converted whole and the Casts are added here.)"""
    g = model.graph
    F16, F32 = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT

    def rename_uses(old, new, include_producer=False):
        for n in g.node:
            for i, x in enumerate(n.input):
                if x == old:
                    n.input[i] = new
            if include_producer:
                for i, x in enumerate(n.output):
                    if x == old:
                        n.output[i] = new
        for vi in g.value_info:
            if vi.name == old:
                vi.name = new

    casts_in, casts_out = [], []
    for x in g.input:
        if x.type.tensor_type.elem_type == F16:
            rename_uses(x.name, x.name + "_fp16")
            casts_in.append(onnx.helper.make_node("Cast", [x.name], [x.name + "_fp16"], to=F16,
                                                  name=f"{x.name}_to_fp16"))
            x.type.tensor_type.elem_type = F32
    for y in g.output:
        if y.type.tensor_type.elem_type == F16:
            rename_uses(y.name, y.name + "_fp16", include_producer=True)
            casts_out.append(onnx.helper.make_node("Cast", [y.name + "_fp16"], [y.name], to=F32,
                                                   name=f"{y.name}_to_fp32"))
            y.type.tensor_type.elem_type = F32
    nodes = casts_in + list(g.node) + casts_out
    del g.node[:]
    g.node.extend(nodes)


def size_mb(d):
    return sum(op.getsize(op.join(d, f)) for f in os.listdir(d)) / 2 ** 20


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="onnx_export/4xdynamic")
    p.add_argument("--dst", default="onnx_export/4xdynamic_fp16")
    p.add_argument("--parts", default=",".join(PARTS))
    args = p.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    man = json.load(open(op.join(args.src, "manifest.json")))
    man["weights_dtype"] = "float16"
    man["fp16_from"] = args.src
    json.dump(man, open(op.join(args.dst, "manifest.json"), "w"), indent=2)

    for part in args.parts.split(","):
        src = op.join(args.src, part, "model.onnx")
        out_dir = op.join(args.dst, part)
        print(f"[{part}] loading {src}", flush=True)
        # Types of every intermediate tensor are needed to place the Cast nodes correctly. Shape
        # inference cannot run on the full UNet (over the 2 GB protobuf limit), so it runs on the
        # graph without the weight data (the initializers keep their dims), then the data is attached.
        m = onnx.load(src, load_external_data=False)
        m = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
        load_external_data_for_model(m, op.dirname(src))
        m16 = float16.convert_float_to_float16(m, keep_io_types=False, disable_shape_infer=True)
        fp16_compute_casts(m16)
        fp32_io(m16)
        # the inferred types were only needed for the conversion; some are stale now (e.g. a Cast
        # whose target became float16), and TensorRT / ONNX Runtime infer them again anyway
        del m16.graph.value_info[:]
        del m
        tmp = tempfile.mkdtemp(dir=args.dst)
        onnx.save_model(m16, op.join(tmp, "model.onnx"), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="model.onnx.data",
                        size_threshold=1024, convert_attribute=True)
        del m16
        # path form works above 2 GB; full_check also runs type inference, so a float/float16
        # mismatch left anywhere in the graph is caught here, not later in TensorRT
        onnx.checker.check_model(op.join(tmp, "model.onnx"), full_check=True)
        if op.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.replace(tmp, out_dir)
        print(f"[{part}] {size_mb(op.join(args.src, part)):.0f} MB -> {size_mb(out_dir):.0f} MB", flush=True)
    print(f"[Done] {args.dst}")


if __name__ == "__main__":
    main()
