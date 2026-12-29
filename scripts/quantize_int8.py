"""
quantize_int8.py

INT8 post-training quantization of the VAE parts with NVIDIA ModelOpt (explicit quantization:
Q/DQ nodes are inserted into the ONNX graph, TensorRT then runs those layers in INT8).

Choices, all conservative for image quality:
  * only Conv layers are quantized (the VAE is conv-heavy; its one attention stays FP16)
  * the first and last conv of each network (conv_in / conv_out) stay FP16 by default:
    they touch the pixels / latents directly
  * calibration on training frames (make_calib.py), entropy calibration by default
  * the graph stays FP32 outside the Q/DQ pairs (high_precision_dtype=fp32), so the inputs and
    outputs keep their FP32 types; the TensorRT build adds --fp16 for the rest

Output: <onnx_dir>/int8/<part>/model.onnx, then
    PREC=int8 bash scripts/trt_build.sh

Run in the TensorRT container:
    pip install "nvidia-modelopt[onnx]"
    python scripts/quantize_int8.py --onnx_dir onnx_export/4x512x512 --parts encoder,decoder
"""

import os
import os.path as op
import json
import inspect
import argparse

import numpy as np
import onnx

CALIB_FILE = {"encoder": "encoder_lq.npy", "decoder": "decoder_x0.npy"}
DEFAULT_EXCLUDE = [r".*conv_in.*", r".*conv_out.*"]


def pick_eps(choice):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    if choice == "cpu":
        return ["cpu"]
    if choice == "cuda" or (choice == "auto" and "CUDAExecutionProvider" in avail):
        return ["cuda:0", "cpu"]
    return ["cpu"]


def qdq_report(path):
    m = onnx.load(path, load_external_data=False)
    ops = [n.op_type for n in m.graph.node]
    q, dq = ops.count("QuantizeLinear"), ops.count("DequantizeLinear")
    conv = ops.count("Conv")
    # a conv is quantized when its weight input comes from a DequantizeLinear
    producers = {o: n for n in m.graph.node for o in n.output}
    qconv = sum(1 for n in m.graph.node if n.op_type == "Conv" and len(n.input) > 1
                and producers.get(n.input[1]) is not None
                and producers[n.input[1]].op_type == "DequantizeLinear")
    return q, dq, conv, qconv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx_dir", default="onnx_export/4x512x512")
    p.add_argument("--calib_dir", default=None, help="default: <onnx_dir>/calib")
    p.add_argument("--parts", default="encoder,decoder")
    p.add_argument("--method", default="entropy", choices=["entropy", "max"])
    p.add_argument("--calib_ep", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--quantize_all_convs", action="store_true",
                   help="also quantize conv_in / conv_out")
    p.add_argument("--per_node", action="store_true",
                   help="calibrate node by node (less host memory, slower)")
    args = p.parse_args()

    from modelopt.onnx.quantization import quantize  # imported late: slow import

    man = json.load(open(op.join(args.onnx_dir, "manifest.json")))
    calib_dir = args.calib_dir or op.join(args.onnx_dir, "calib")
    eps = pick_eps(args.calib_ep)
    exclude = [] if args.quantize_all_convs else DEFAULT_EXCLUDE
    params = inspect.signature(quantize).parameters

    for part in [s.strip() for s in args.parts.split(",") if s.strip()]:
        if part not in CALIB_FILE:
            raise SystemExit(f"[ERROR] no calibration data defined for '{part}' (VAE parts only)")
        data = np.load(op.join(calib_dir, CALIB_FILE[part]))
        in_name = man["parts"][part]["inputs"][0]
        src = op.join(args.onnx_dir, part, "model.onnx")
        out = op.join(args.onnx_dir, "int8", part, "model.onnx")
        os.makedirs(op.dirname(out), exist_ok=True)
        print(f"[Quant] {part}: {src} -> {out}\n        calibration {data.shape} "
              f"({data.shape[0] // man['views']} samples), method {args.method}, EPs {eps}, "
              f"exclude {exclude or 'none'}")

        kw = dict(onnx_path=src, quantize_mode="int8", calibration_data={in_name: data},
                  calibration_method=args.method, calibration_eps=eps,
                  op_types_to_quantize=["Conv"], nodes_to_exclude=exclude or None,
                  high_precision_dtype="fp32", use_external_data_format=False,
                  calibrate_per_node=args.per_node, output_path=out, log_level="INFO")
        quantize(**{k: v for k, v in kw.items() if k in params})

        onnx.checker.check_model(out)
        q, dq, conv, qconv = qdq_report(out)
        print(f"[Quant] {part}: {qconv}/{conv} Conv layers quantized "
              f"({q} QuantizeLinear, {dq} DequantizeLinear)")

    print("\nNext: PREC=int8 bash scripts/trt_build.sh")


if __name__ == "__main__":
    main()
