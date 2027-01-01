#!/usr/bin/env python3
"""Dump HeOCR handwriting reader ONNX intermediates as a crispembed-diff archive.

Works for both HTR-VT siblings: ``heocr-reader-handwriting`` v1.4 (8 layers,
hidden 512, dynamic int8 MatMuls) and ``heocr-reader-handwriting-mobile`` v1.0
(4 layers, hidden 256, per-channel int8 DequantizeLinear conv weights/biases
and QDQ activation rounding).  The captures come from running the original ONNX
graph through ONNX Runtime with the intermediate tensors promoted to graph
outputs; nothing is reimplemented in NumPy.  The input canvas is the upstream
scale-1.0 canvas (Pillow bilinear resize to ``line_width`` x 64, ``1 -
gray/255``) from ``heocr.ocr.handwriting_reader.line_pixels``.  The
``heocr.decoded`` metadata is the full upstream reader text (three width scales,
CTC prefix beam search with the character six-gram LM and word prior, bidi
logical order), produced with the upstream Python decoder modules.

``--float-matmul`` rewrites the graph mechanically for the port-correctness
gate: activation QDQ rounding is bypassed and every DynamicQuantizeLinear +
MatMulInteger block becomes a float MatMul on the exactly dequantized weight.
Without it the unmodified published graph (dynamic int8 / QDQ) is the
reference, used to measure deployment parity.

Usage:
  python tools/dump_heocr_reference.py \
      --onnx heocr-reader-handwriting-v1.4.onnx \
      --alphabet heocr_lines_handwriting.alphabet.json \
      --priors heocr_lines_handwriting.priors.json.gz \
      --heocr-src /path/to/heocr/ocr \
      --image line.png --output heocr-v14-ref.gguf [--label "ground truth"]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
_spec = importlib.util.spec_from_file_location("convert_heocr", ROOT / "models/convert-heocr-to-gguf.py")
_ch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ch)


def find_stage_tensors(model):
    """Map stage keys to ONNX tensor names by node names and weight tracking."""
    nodes = list(model.graph.node)
    producers = {}
    for node in nodes:
        for output in node.output:
            producers[output] = node

    def by_name(name):
        for node in nodes:
            if node.name == name:
                return node
        raise ValueError(f"node not found: {name}")

    stages = {"stem": by_name("/cnn/stem/stem.2/Relu").output[0]}
    for b in range(5):
        pre = f"/cnn/blocks/blocks.{b}/"
        stages[f"b{b}_conv1"] = by_name(pre + "Relu").output[0]
        stages[f"b{b}_conv2"] = by_name(pre + "conv2/Conv").output[0]
        stages[f"b{b}_add"] = by_name(pre + "Add").output[0]
        stages[f"b{b}_out"] = by_name(pre + "Relu_1").output[0]
        if b < 4:
            stages[f"b{b}_pool"] = by_name(pre + "pool/MaxPool").output[0]
    stages["proj"] = by_name("/proj/Add").output[0]
    stages["pos_add"] = by_name("/pos/Add").output[0]

    def node_consuming_weight(weight, op_types):
        for node in nodes:
            if node.op_type in op_types and weight in node.input:
                return node
        raise ValueError(f"no {op_types} node consumes {weight}")

    def matmul_weight_node(bias_name):
        for node in nodes:
            if node.op_type == "Add" and bias_name in node.input:
                tensor = next(n for n in node.input if n != bias_name)
                while producers[tensor].op_type != "MatMulInteger":
                    tensor = producers[tensor].input[0]
                return producers[tensor]
        raise ValueError(f"no MatMulInteger feeds {bias_name}")

    layers = 0
    while f"model.encoder.layers.{layers}.norm1.weight" in {n for node in nodes for n in node.input}:
        layers += 1
    for i in range(layers):
        p = f"model.encoder.layers.{i}."
        prefix = f"l{i}_"
        stages[prefix + "norm1"] = node_consuming_weight(p + "norm1.weight", ("LayerNormalization",)).output[0]
        qkv_add = next(n for n in nodes if n.op_type == "Add" and p + "self_attn.in_proj_bias" in n.input)
        stages[prefix + "qkv"] = qkv_add.output[0]
        out_add = next(n for n in nodes if n.op_type == "Add" and p + "self_attn.out_proj.bias" in n.input)
        attn_resid = next(n for n in nodes if n.op_type == "Add" and out_add.output[0] in n.input)
        stages[prefix + "attn_resid"] = attn_resid.output[0]
        stages[prefix + "norm2"] = node_consuming_weight(p + "norm2.weight", ("LayerNormalization",)).output[0]
        linear1_add = next(n for n in nodes if n.op_type == "Add" and p + "linear1.bias" in n.input)
        linear2_mm = matmul_weight_node(p + "linear2.bias")
        gelu_name = linear2_mm.input[0]
        while producers[gelu_name].op_type != "DynamicQuantizeLinear":
            gelu_name = producers[gelu_name].input[0]
        stages[prefix + "ffn_gelu"] = producers[gelu_name].input[0]
        linear2_add = next(n for n in nodes if n.op_type == "Add" and p + "linear2.bias" in n.input)
        stages[prefix + "ffn_linear"] = linear2_add.output[0]
        out_add2 = next(n for n in nodes if n.op_type == "Add" and
                       attn_resid.output[0] in n.input and linear2_add.output[0] in n.input)
        stages[prefix + "out"] = out_add2.output[0]
    stages["final_norm"] = node_consuming_weight("model.norm.weight", ("LayerNormalization",)).output[0]
    logsoftmax = next(node for node in nodes if node.op_type == "LogSoftmax")
    stages["logits"] = logsoftmax.input[0]
    return layers, stages


def _dequant_weight(wp, wname):
    """Exactly dequantize a MatMulInteger weight (per-tensor or per-column)."""
    base = wname[: -len("_quantized")] if wname.endswith("_quantized") else wname
    q = wp[wname]
    scale = np.asarray(wp[base + "_scale"], dtype=np.float32)
    zp = np.asarray(wp[base + "_zero_point"])
    if scale.ndim == 0 or scale.size == 1:
        return ((q.astype(np.float32) - float(zp.reshape(-1)[0])) * float(scale.reshape(-1)[0])).astype(np.float32)
    if scale.ndim != 1 or scale.shape[0] != q.shape[1]:
        raise ValueError(f"unsupported MatMul weight scale {scale.shape} for {q.shape}")
    return ((q.astype(np.float32) - zp.astype(np.float32).reshape(1, -1)) *
            scale.reshape(1, -1)).astype(np.float32)


def float_matmul_model(model):
    """Same graph with the quantized activation rounding removed.

    Two mechanical ONNX rewrites, run through ONNX Runtime:

    * every ``QuantizeLinear`` -> ``DequantizeLinear`` pair on an activation
      (the mobile v1.0 graph's calibrated uint8 QDQ convolutions and input) is
      replaced by the unquantized float activation;
    * every ``DynamicQuantizeLinear`` + ``MatMulInteger`` block (v1.4 dynamic
      int8 and mobile per-column weights) is replaced by a float ``MatMul`` on
      the exactly dequantized int8 weight.

    The result is the float model with the exact dequantized weights the native
    runtime computes, so it is the port-correctness gate (the quantized graph's
    own activation rounding turns a 1e-6 upstream float difference into
    several 1/255 steps, see docs/heocr-ocr.md).
    """
    import copy
    import onnx
    from onnx import numpy_helper

    g = model.graph
    nodes = list(g.node)
    producers = {}
    consumers = {}
    for n in nodes:
        for out in n.output:
            producers[out] = n
        for name in n.input:
            consumers.setdefault(name, []).append(n)
    wp = {init.name: numpy_helper.to_array(init) for init in g.initializer}

    # 1) activation QuantizeLinear -> DequantizeLinear pairs: bypass the
    #    rounding by rewiring consumers to the float activation.
    redirect = {}
    skip_qdq = set()
    for n in nodes:
        if n.op_type != "DequantizeLinear":
            continue
        q = producers.get(n.input[0])
        if q is None or q.op_type != "QuantizeLinear":
            continue
        if q.input[0] in wp:
            continue  # weight/bias DQ (exact float dequantization, keep)
        skip_qdq.update({id(q), id(n)})
        redirect[n.output[0]] = q.input[0]

    # 2) DynamicQuantizeLinear + MatMulInteger blocks -> float MatMul.
    skip = set()
    replacement = {}  # id(DynamicQuantizeLinear node) -> new MatMul node
    new_inits = []
    for n in nodes:
        if n.op_type != "MatMulInteger":
            continue
        dql = producers[n.input[0]]
        if dql.op_type != "DynamicQuantizeLinear":
            raise ValueError(f"MatMulInteger {n.name} is not fed by DynamicQuantizeLinear")
        cast = consumers[n.output[0]][0]
        if cast.op_type != "Cast":
            raise ValueError(f"unexpected MatMulInteger consumer {cast.op_type}")
        mul = consumers[cast.output[0]][0]
        if mul.op_type != "Mul":
            raise ValueError(f"unexpected Cast consumer {mul.op_type}")
        scale_muls = [node for node in nodes if node.op_type == "Mul" and dql.output[1] in node.input]
        if len(scale_muls) != 1:
            raise ValueError(f"expected one activation-scale Mul for {dql.name}")
        base = n.input[1][: -len("_quantized")]
        wf = _dequant_weight(wp, n.input[1])
        wname = "deq_" + base.replace("::", "_")
        new_inits.append(numpy_helper.from_array(wf, wname))
        replacement[id(dql)] = onnx.helper.make_node(
            "MatMul", [dql.input[0], wname], [mul.output[0]], name=mul.name + "_float")
        skip.update({id(dql), id(n), id(cast), id(mul), id(scale_muls[0])})
    if not replacement and not redirect:
        raise ValueError("no DynamicQuantizeLinear+MatMulInteger blocks or QDQ pairs found")

    kept_nodes = []
    for n in nodes:
        if id(n) in replacement:
            kept_nodes.append(replacement[id(n)])
        elif id(n) in skip or id(n) in skip_qdq:
            continue
        else:
            node = copy.deepcopy(n)
            for i, name in enumerate(node.input):
                if name in redirect:
                    node.input[i] = redirect[name]
            kept_nodes.append(node)
    used = {name for n in kept_nodes for name in n.input}
    kept_inits = [init for init in g.initializer if init.name in used]
    graph = onnx.helper.make_graph(kept_nodes, g.name, g.input, g.output, initializer=kept_inits + new_inits)
    out = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    out.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--alphabet", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--heocr-src", required=True, help="heocr source dir with ocr/handwriting_reader.py + ocr/bidi.py")
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", help="optional ground-truth text stored as heocr.label")
    ap.add_argument("--source", default="HeOCR/heocr-reader-handwriting",
                    help="upstream HF repo recorded as general.source")
    ap.add_argument("--float-matmul", action="store_true",
                    help="reference = the same graph with quantized activation rounding (QDQ convs and "
                         "dynamic-int8 MatMul) replaced by float ops on the exactly dequantized weights")
    args = ap.parse_args()

    model = onnx.load(args.onnx)
    layers, stages = find_stage_tensors(model)
    run_model = model
    if args.float_matmul:
        run_model = float_matmul_model(model)
    known = set()
    for node in model.graph.node:
        known.update(node.output)
    missing = {k: v for k, v in stages.items() if v not in known}
    if missing:
        raise SystemExit(f"stage tensors not in graph: {missing}")

    inferred = shape_inference.infer_shapes(run_model)
    value_info = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    graph = run_model.graph
    existing = {o.name for o in graph.output}
    for name in stages.values():
        if name in existing:
            continue
        if name not in value_info:
            raise SystemExit(f"shape inference has no type for {name}")
        graph.output.append(onnx.helper.make_value_info(name, value_info[name].type))

    import onnxruntime as ort
    from PIL import Image

    hr, bidi = _ch.load_upstream(args.heocr_src)
    alphabet = json.loads(Path(args.alphabet).read_bytes())
    chars = ["", *alphabet]
    gray_image = Image.open(args.image)
    if gray_image.mode == "RGBA":
        bg = Image.new("RGBA", gray_image.size, (255, 255, 255, 255))
        gray_image = Image.alpha_composite(bg, gray_image)
    gray_image = gray_image.convert("L")
    pixels = hr.line_pixels(gray_image, 1.0)  # [1, 1, 64, width] float32

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(run_model.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])
    sess_outputs = list(stages.values()) + ["logprobs"]
    results = sess.run(sess_outputs, {"pixels": pixels.astype(np.float32)})
    by_name = dict(zip(sess_outputs, results))
    logprobs = by_name["logprobs"][0]
    width = int(pixels.shape[-1])
    steps = width // hr.STRIDE
    if logprobs.shape[0] != steps:
        raise SystemExit(f"frame count {logprobs.shape[0]} != width/4 {steps}")

    # Full upstream reader (three width scales + beam/LM + bidi logical order).
    onnx_for_reader = args.onnx
    tmp_path = None
    if args.float_matmul:
        import tempfile
        fd, tmp_path = tempfile.mkstemp(suffix=".onnx")
        with open(fd, "wb") as fp:
            fp.write(run_model.SerializeToString())
        onnx_for_reader = tmp_path
    try:
        ref = _ch.upstream_read(args.image, onnx_for_reader, args.alphabet, args.priors, args.heocr_src)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
    best = ref["best"]

    import gguf
    writer = gguf.GGUFWriter(args.output, arch="heocr-reference")
    writer.add_string("general.source", args.source)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("heocr.decoded", ref["text"])
    writer.add_string("heocr.visual", best["visual"])
    writer.add_string("heocr.reference", "dequantized-float-matmul" if args.float_matmul else "dynamic-int8")
    writer.add_float32("heocr.confidence", float(ref["confidence"]))
    writer.add_float32("heocr.scale", float(best["scale"]))
    writer.add_uint32("heocr.steps", steps)
    writer.add_uint32("heocr.input_width", width)
    writer.add_uint32("heocr.num_layers", layers)
    if args.label:
        writer.add_string("heocr.label", args.label)
    captures = {"input_image": pixels[0, 0].astype(np.float32)}
    for key, name in stages.items():
        captures[key] = np.asarray(by_name[name], dtype=np.float32)
    for name, value in captures.items():
        writer.add_tensor(name, value, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}; decoded={ref['text']!r}; visual={best['visual']!r}; "
          f"confidence={ref['confidence']:.7f}; scale={best['scale']}; stages={len(captures)}; "
          f"layers={layers}; width={width}; steps={steps}")


if __name__ == "__main__":
    main()
