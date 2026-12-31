#!/usr/bin/env python3
"""Dump Waraqa v1 ONNX intermediates as a crispembed-diff reference archive.

The captures come from running the original ``models/v1.onnx`` graph through
ONNX Runtime with the intermediate tensors promoted to graph outputs; nothing
is reimplemented in NumPy.  The prepared line canvas (OpenCV resize to height
64, ``1 - gray/255``, 16 blank pad columns, width rounded up to a multiple of
4) is identical to ``models/convert-waraqa-to-gguf.py --parity-image``.

Usage:
  python tools/dump_waraqa_reference.py --onnx v1.onnx --image line.png \
      --output waraqa-v1-ref.gguf
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import importlib.util

_spec = importlib.util.spec_from_file_location("convert_waraqa", ROOT / "models/convert-waraqa-to-gguf.py")
_cw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cw)

PAD_RIGHT = 16

# Fixed stem/projection/positional stages of the graph, by ONNX tensor name.
STEM_TENSORS = {
    "stem0": "gelu",
    "stem1": "gelu_1",
    "stem2": "gelu_2",
    "stem3": "gelu_4",
    "stem4": "gelu_5",
    "stem5": "gelu_7",
    "proj": "linear",
    "pos_add": "add_2",
}


def find_stage_tensors(model):
    """Locate per-layer and final stage tensors by the weights that feed them."""
    nodes = list(model.graph.node)
    by_input = {}
    for idx, node in enumerate(nodes):
        for name in node.input:
            by_input.setdefault(name, []).append(idx)
    out = {}

    def first_node_with_input(name, op_types):
        for idx in by_input.get(name, []):
            if nodes[idx].op_type in op_types:
                return idx
        raise ValueError(f"no {op_types} node consumes {name}")

    layers = 0
    while True:
        prefix = f"enc.layers.{layers}."
        if not any(prefix + "norm1.weight" in node.input for node in nodes):
            break
        layers += 1
    if layers == 0:
        raise ValueError("no encoder layers found")

    for i in range(layers):
        p = f"enc.layers.{i}."
        norm1_idx = first_node_with_input(p + "norm1.weight", ("LayerNormalization",))
        norm2_idx = first_node_with_input(p + "norm2.weight", ("LayerNormalization",))
        qkv_idx = first_node_with_input(p + "self_attn.in_proj_bias", ("Add", "Gemm", "MatMul"))
        out_proj_idx = first_node_with_input(p + "self_attn.out_proj.weight", ("Gemm", "MatMul"))
        linear1_idx = first_node_with_input(p + "linear1.bias", ("Add", "Gemm", "MatMul"))
        linear2_idx = first_node_with_input(p + "linear2.bias", ("Add", "Gemm", "MatMul"))
        # The attention residual Add is the first Add after out_proj; the FFN
        # residual Add is the first Add after linear2.
        attn_resid_idx = next(
            j for j in range(out_proj_idx + 1, len(nodes)) if nodes[j].op_type == "Add"
        )
        out_idx = next(j for j in range(linear2_idx + 1, len(nodes)) if nodes[j].op_type == "Add")
        # The FFN GELU is the Mul that consumes linear1's Add output.
        linear1_out = nodes[linear1_idx].output[0]
        gelu_idx = None
        for j, node in enumerate(nodes):
            if node.op_type == "Mul" and linear1_out in node.input:
                gelu_idx = j
                break
        if gelu_idx is None:
            raise ValueError(f"no FFN GELU Mul after {linear1_out}")
        out.update({
            f"l{i}_norm1": nodes[norm1_idx].output[0],
            f"l{i}_qkv": nodes[qkv_idx].output[0],
            f"l{i}_attn_resid": nodes[attn_resid_idx].output[0],
            f"l{i}_norm2": nodes[norm2_idx].output[0],
            f"l{i}_ffn_gelu": nodes[gelu_idx].output[0],
            f"l{i}_ffn_linear": nodes[linear2_idx].output[0],
            f"l{i}_out": nodes[out_idx].output[0],
        })

    final_norm_idx = first_node_with_input("norm.weight", ("LayerNormalization",))
    out["final_norm"] = nodes[final_norm_idx].output[0]
    logsoftmax = next(node for node in nodes if node.op_type == "LogSoftmax")
    out["logits"] = logsoftmax.input[0]
    return layers, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    model = onnx.load(args.onnx)
    meta = {p.key: p.value for p in model.metadata_props}
    alphabet = json.loads(meta["alphabet"])
    line_h = int(meta.get("line_height", 64))
    max_w = int(meta.get("max_width", 2048))

    layers, layer_tensors = find_stage_tensors(model)
    stages = dict(STEM_TENSORS)
    stages.update(layer_tensors)
    known_tensors = set()
    for node in model.graph.node:
        known_tensors.update(node.output)
    known_tensors.update(o.name for o in model.graph.output)
    missing = {k: v for k, v in stages.items() if v not in known_tensors}
    if missing:
        raise SystemExit(f"stage tensors not in graph: {missing}")

    inferred = shape_inference.infer_shapes(model)
    value_info = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}

    graph = model.graph
    existing_outputs = {o.name for o in graph.output}
    dump_names = set(stages.values())
    for name in stages.values():
        if name in existing_outputs:
            continue
        if name not in value_info:
            raise SystemExit(f"shape inference has no type for {name}")
        vi = value_info[name]
        graph.output.append(onnx.helper.make_tensor_value_info(
            name, vi.type.tensor_type.elem_type,
            [d.dim_value if d.HasField("dim_value") else d.dim_param
             for d in vi.type.tensor_type.shape.dim]))

    import onnxruntime as ort
    gray = _cw._to_gray(args.image)
    scaled = _cw._scale_to_height(gray, line_h, max_w)
    h, w = scaled.shape
    width = ((w + PAD_RIGHT + 3) // 4) * 4
    x = np.zeros((1, 1, h, width), np.float32)
    x[0, 0, :, :w] = scaled
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    # "input_image" is the prepared canvas, not an ONNX graph tensor.
    sess_outputs = list(stages.values()) + ["logprobs", "lengths"]
    results = sess.run(sess_outputs, {"image": x, "widths": np.array([w], np.int64)})
    by_name = dict(zip(sess_outputs, results))
    logprobs = by_name["logprobs"]
    lengths = by_name["lengths"]
    steps = int(lengths[0])
    lp = logprobs[0, :steps]
    best = lp.argmax(-1)
    probs = np.exp(lp.max(-1))
    chars, conf = [], []
    prev = 0
    for k, p in zip(best, probs):
        if k != 0 and k != prev:
            chars.append(alphabet[k - 1])
            conf.append(float(p))
        elif k != 0:
            conf[-1] = max(conf[-1], float(p))
        prev = k
    visual = "".join(chars).strip()
    logical = _cw.logical_from_visual(visual).strip()
    confidence = float(np.mean(conf)) if conf else 0.0

    import gguf
    writer = gguf.GGUFWriter(args.output, arch="waraqa-reference")
    writer.add_string("general.source", "ieasybooks-org/waraqa")
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("waraqa.decoded", logical)
    writer.add_string("waraqa.visual", visual)
    writer.add_float32("waraqa.confidence", confidence)
    writer.add_uint32("waraqa.steps", steps)
    writer.add_uint32("waraqa.input_width", width)
    writer.add_uint32("waraqa.num_layers", layers)
    captures = {"input_image": x}
    for name in stages:
        captures[name] = np.asarray(by_name[stages[name]], dtype=np.float32)
    for name, value in captures.items():
        writer.add_tensor(name, value, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}; decoded={logical!r}; visual={visual!r}; "
          f"confidence={confidence:.7f}; stages={len(captures)}; layers={layers}")


if __name__ == "__main__":
    main()
