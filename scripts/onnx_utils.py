"""
onnx_utils.py

Model-independent helpers for exporting CompMVR parts to ONNX (no diffusers import here).

PART_IO        input / output names of the four exported parts
one_step_x0    the one-step DDPM update used by CompMVR (epsilon prediction):
                   x0 = (z - sqrt(1 - a_t) * eps) / sqrt(a_t),  a_t = alphas_cumprod[t]
               works on torch tensors and numpy arrays
export_part    torch.onnx.export -> one model.onnx + one model.onnx.data per part, checked
DYNAMIC_AXES   image size (H, W), latent size (h, w) and CPE token count (N) as dynamic axes;
               the batch (views) axis is dynamic only for the per-image parts (cpe, encoder,
               decoder), so they can run on fewer views at a time; the UNet keeps 4 (its view
               modules reshape by it)
"""

import os
import os.path as op
import shutil
import inspect

import torch

# part -> (input names, output names); the order is the forward() argument / return order
PART_IO = {
    "cpe":     (["lq01"], ["emb"]),
    "encoder": (["lq"], ["z", "z_unet"]),
    "unet":    (["z_unet", "emb"], ["eps"]),
    "decoder": (["x0"], ["img"]),
}


DYNAMIC_AXES = {
    "lq01": {2: "H", 3: "W"}, "lq": {2: "H", 3: "W"}, "img": {2: "H", 3: "W"},
    "emb": {1: "N"},
    "z": {2: "h", 3: "w"}, "z_unet": {2: "h", 3: "w"}, "eps": {2: "h", 3: "w"}, "x0": {2: "h", 3: "w"},
}


PER_IMAGE_PARTS = ("cpe", "encoder", "decoder")


def dynamic_axes_for(name):
    in_names, out_names = PART_IO[name]
    axes = {k: dict(DYNAMIC_AXES[k]) for k in in_names + out_names}
    if name in PER_IMAGE_PARTS:
        for a in axes.values():
            a[0] = "B"
    return axes


def one_step_x0(z, eps, alpha):
    """x0 from the noisy latent z and the predicted noise eps (alpha = alphas_cumprod[t])."""
    return (z - (1.0 - alpha) ** 0.5 * eps) / alpha ** 0.5


def _export_kwargs():
    """torch >= 2.9 defaults to the dynamo exporter; ask for the TorchScript exporter,
    which is the one torch 2.0.x uses, so every version produces the same kind of graph."""
    kw = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    return kw


def export_part(name, module, inputs, out_dir, opset=17, dynamic=False):
    """Export `module(*inputs)` to <out_dir>/<name>/model.onnx (+ model.onnx.data).

    torch.onnx.export writes one external file per weight when the model is over 2 GB
    (the UNet is ~4 GB in fp32), so the export goes to a temporary folder first and is then
    re-saved with all weights in a single model.onnx.data file.
    Returns (path, total size in MiB).
    """
    import onnx  # imported here so the rest of this module works without onnx installed

    in_names, out_names = PART_IO[name]
    final_dir = op.join(out_dir, name)
    tmp_dir = op.join(out_dir, f"_tmp_{name}")
    for d in (final_dir, tmp_dir):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    tmp_path = op.join(tmp_dir, "model.onnx")
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module, tuple(inputs), tmp_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=(dynamic_axes_for(name) if dynamic else None),
            opset_version=opset, do_constant_folding=True,
            **_export_kwargs())

    model = onnx.load(tmp_path)  # also loads the external weight files, if any
    report = tensor_report(model)
    print_tensor_report(name, report)
    path = op.join(final_dir, "model.onnx")
    # convert_attribute=True: tensors held by Constant nodes go to the data file as well,
    # otherwise they stay inside model.onnx, which protobuf limits to 2 GB
    onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="model.onnx.data", size_threshold=1024, convert_attribute=True)
    del model
    shutil.rmtree(tmp_dir)
    onnx.checker.check_model(path)  # path form: works for models over 2 GB

    size = sum(op.getsize(op.join(final_dir, f)) for f in os.listdir(final_dir))
    return path, size / 1024 ** 2


def _tensor_bytes(t):
    import onnx
    n = 1
    for d in t.dims:
        n *= d
    return n * onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize


def tensor_report(model):
    """[(kind, name, shape, bytes)] for every initializer and every Constant-node tensor."""
    rows = [("initializer", t.name, list(t.dims), _tensor_bytes(t)) for t in model.graph.initializer]
    for node in model.graph.node:
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value" and a.HasField("t"):
                    rows.append(("constant", node.output[0], list(a.t.dims), _tensor_bytes(a.t)))
    return rows


def print_tensor_report(name, rows, top=8):
    gib = 1024 ** 3
    for kind in ("initializer", "constant"):
        sel = [r for r in rows if r[0] == kind]
        print(f"[Tensors] {name}: {len(sel)} {kind}s, {sum(r[3] for r in sel) / gib:.2f} GiB")
    print(f"[Tensors] {name}: largest {top}")
    for kind, tname, shape, nbytes in sorted(rows, key=lambda r: -r[3])[:top]:
        print(f"    {nbytes / 1024 ** 2:9.1f} MiB  {kind:<11} {str(shape):<24} {tname[:60]}")
