#!/usr/bin/env python3
"""Dump HeOCR flatten-uvdoc (UVDoc) ONNX intermediates as a crispembed-diff archive.

The captures come from running the published ONNX graph through ONNX Runtime
with the selected intermediate tensors promoted to graph outputs; nothing is
reimplemented in NumPy.  The input canvas mirrors upstream
``heocr.ocr.flatsheet.Flattener.grid`` (Pillow RGB bilinear resize to 488 x 712,
pixels / 255, channel-first float32).

Stages (numpy order [C,H,W], ggml ne=[W,H,C]):
  input_image, head.0, head.1,
  layer{1,2,3}.{b}.conv1, .conv2, .out, layer{2,3}.downsample,
  bridge.{k}.{j}, bridge_concat, out.0, out.0.prelu, grid.
``uvdoc`` metadata stores the 45 x 31 grid in pixel coordinates and the bend
angle so the diff harness can check the flattening post-processing too.

Usage:
  python3 tools/dump_uvdoc_reference.py \
      --onnx heocr-flatten-uvdoc-v1.0.onnx --image page.png \
      --output uvdoc-ref.gguf --source HeOCR/heocr-flatten-uvdoc
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

ROOT = Path(__file__).resolve().parents[1]


def conv_semantic_name(name):
    m = re.match(r"^/net/resnet_head/resnet_head\.(\d+)/Conv$", name)
    if m:
        return "head.1" if m.group(1) == "3" else "head.0"
    m = re.match(r"^/net/resnet_down/layer(\d+)/layer\d+\.(\d+)/(conv1|conv2)(?:/\w[\w.]*)?/Conv$", name)
    if m:
        return f"layer{m.group(1)}.{m.group(2)}.{m.group(3)}"
    m = re.match(r"^/net/resnet_down/layer(\d+)/layer\d+\.(\d+)/downsample/.*/Conv$", name)
    if m:
        return f"layer{m.group(1)}.downsample"
    m = re.match(r"^/net/bridge_(\d+)/bridge_\d+\.(\d+)/bridge_\d+\.\d+\.0/Conv$", name)
    if m:
        return f"bridge.{m.group(1)}.{m.group(2)}"
    if name == "/net/bridge_concat/bridge_concat.0/Conv":
        return "bridge_concat"
    m = re.match(r"^/net/out_point_positions2D/out_point_positions2D\.(\d+)/Conv$", name)
    if m:
        return f"out.{m.group(1)}"
    raise ValueError(name)


def build_stages(model):
    """Return ordered dict stage key -> ONNX tensor name."""
    nodes = list(model.graph.node)
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    def consumer(tensor, op):
        for n in consumers.get(tensor, []):
            if n.op_type == op:
                return n
        return None

    convs = []
    for n in nodes:
        if n.op_type == "Conv":
            convs.append((conv_semantic_name(n.name), n))
    stages = {}

    def add_block_out(sem, conv2_out):
        add = consumer(conv2_out, "Add")
        if add is None:
            stages[sem + ".out"] = conv2_out
            return
        relu = consumer(add.output[0], "Relu")
        stages[sem + ".out"] = relu.output[0] if relu is not None else add.output[0]

    by_sem = dict(convs)
    stages["head.0"] = consumer(by_sem["head.0"].output[0], "Relu").output[0]
    stages["head.1"] = consumer(by_sem["head.1"].output[0], "Relu").output[0]
    for layer in (1, 2, 3):
        if layer > 1:
            stages[f"layer{layer}.downsample"] = by_sem[f"layer{layer}.downsample"].output[0]
        nb = {1: 3, 2: 4, 3: 6}[layer]
        for b in range(nb):
            sem = f"layer{layer}.{b}"
            c1 = by_sem[sem + ".conv1"].output[0]
            r1 = consumer(c1, "Relu")
            stages[sem + ".conv1"] = r1.output[0] if r1 is not None else c1
            stages[sem + ".conv2"] = by_sem[sem + ".conv2"].output[0]
            add_block_out(sem, by_sem[sem + ".conv2"].output[0])
    for k in range(1, 7):
        j = 0
        while f"bridge.{k}.{j}" in by_sem:
            c = by_sem[f"bridge.{k}.{j}"].output[0]
            r = consumer(c, "Relu")
            stages[f"bridge.{k}.{j}"] = r.output[0] if r is not None else c
            j += 1
    c = by_sem["bridge_concat"].output[0]
    r = consumer(c, "Relu")
    stages["bridge_concat"] = r.output[0] if r is not None else c
    stages["out.0"] = by_sem["out.0"].output[0]
    prelu = consumer(by_sem["out.0"].output[0], "PRelu")
    if prelu is None:
        raise ValueError("no PRelu after out.0")
    stages["out.0.prelu"] = prelu.output[0]
    stages["grid"] = by_sem["out.3"].output[0]
    return stages


def flattener_bend(grid):
    """Upstream heocr.ocr.flatsheet.bend on the pixel grid (rows, cols, 2)."""
    step = np.diff(grid, axis=1)
    angle = np.degrees(np.arctan2(step[..., 1], step[..., 0]))
    angle = angle[:, :angle.shape[1] // 3 * 3].reshape(len(angle), -1, 3).mean(2)
    low, high = np.percentile(angle, (3, 97))
    return float(high - low)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--source", default="HeOCR/heocr-flatten-uvdoc")
    ap.add_argument("--meta-json")
    args = ap.parse_args()

    from PIL import Image

    model = onnx.load(args.onnx, load_external_data=False)
    stages = build_stages(model)
    known = {out for n in model.graph.node for out in n.output} | {i.name for i in model.graph.initializer}
    missing = {k: v for k, v in stages.items() if v not in known}
    if missing:
        raise SystemExit(f"stage tensors not in graph: {missing}")

    inferred = shape_inference.infer_shapes(model)
    value_info = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    graph = model.graph
    existing = {o.name for o in graph.output}
    for name in stages.values():
        if name in existing:
            continue
        if name not in value_info:
            raise SystemExit(f"shape inference has no type for {name}")
        graph.output.append(onnx.helper.make_value_info(name, value_info[name].type))

    img = Image.open(args.image).convert("RGB")
    small = img.resize((488, 712), Image.Resampling.BILINEAR)
    pixels = (np.asarray(small, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # Disable graph optimizations so DequantizeLinear+Conv is not rewritten to a
    # quantized kernel: the reference is the exact float dequantized-weight graph.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])
    out_names = list(stages.values())
    results = sess.run(out_names, {"image": np.ascontiguousarray(pixels)})
    by_name = dict(zip(out_names, results))

    raw = Path(args.onnx).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    grid_nchw = np.asarray(by_name[stages["grid"]], dtype=np.float32)  # [1,2,45,31]
    grid_hwc = grid_nchw[0].transpose(1, 2, 0)  # rows, cols, (x,y) in [-1,1]
    grid_pixel = ((grid_hwc + 1.0) / 2.0) * np.array([img.width - 1, img.height - 1], dtype=np.float64)
    bend = flattener_bend(grid_pixel.astype(np.float64))

    import gguf

    writer = gguf.GGUFWriter(args.output, arch="uvdoc-reference")
    writer.add_string("general.source", args.source)
    writer.add_string("general.license", "MIT")
    writer.add_string("uvdoc.reference", "onnx-float")
    writer.add_string("uvdoc.model_onnx_sha256", sha)
    writer.add_uint32("uvdoc.input_width", 488)
    writer.add_uint32("uvdoc.input_height", 712)
    writer.add_uint32("uvdoc.grid_rows", 45)
    writer.add_uint32("uvdoc.grid_cols", 31)
    writer.add_float32("uvdoc.bend_deg", bend)
    writer.add_uint32("uvdoc.image_width", img.width)
    writer.add_uint32("uvdoc.image_height", img.height)
    # crispembed_diff::Ref keeps string metadata: mirror the numbers as strings.
    writer.add_string("uvdoc.bend_deg", repr(float(bend)))
    writer.add_string("uvdoc.image_width", str(int(img.width)))
    writer.add_string("uvdoc.image_height", str(int(img.height)))
    writer.add_tensor("input_image", np.ascontiguousarray(pixels[0], dtype=np.float32),
                      raw_dtype=gguf.GGMLQuantizationType.F32)
    for key, name in stages.items():
        arr = np.asarray(by_name[name], dtype=np.float32)[0]
        writer.add_tensor(key, np.ascontiguousarray(arr), raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.add_tensor("grid_pixels", np.ascontiguousarray(grid_pixel.transpose(2, 0, 1), dtype=np.float32),
                      raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    summary = {
        "output": args.output, "onnx": args.onnx, "image": args.image, "reference": "onnx-float",
        "grid_rows": 45, "grid_cols": 31, "bend_deg": bend, "image_size": [img.width, img.height],
        "stages": len(stages) + 2, "bytes": Path(args.output).stat().st_size,
    }
    print(json.dumps(summary))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
