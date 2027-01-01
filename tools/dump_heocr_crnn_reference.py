#!/usr/bin/env python3
"""Dump HeOCR 48 px CRNN ONNX intermediates as a crispembed-diff archive.

Works for all six ``heocr.crnn.line.v1`` models (print v1.1, modern v1.1,
literature v1.0, pointed v2.0, fullypointed v1.0, table v1.2).  The captures
come from running the ONNX graph through ONNX Runtime with the intermediate
tensors promoted to graph outputs; nothing is reimplemented in NumPy.

Input canvas: upstream ``heocr.ocr.crnn.CrnnReader._tensor`` (Pillow grayscale
resize to ``(input_width(w, h, 48), 48)`` with the model's BILINEAR/LANCZOS
filter, ``1 - gray/255``).  ``heocr.decoded`` is the upstream reader text
(``CrnnReader.read_many(..., gated=False)`` from the PyPI heocr package) and
``heocr.convention`` is the resolved convention index used for convention
models (0 modern, 1 biblical, 2 liturgical).

``--original`` keeps the published dynamic-int8 graph (activation
DynamicQuantizeLinear + MatMulInteger); the default rewrites those blocks to a
float MatMul on the exactly dequantized per-output-channel int8 weights, which
is the port-correctness reference the native runtime computes.

Usage:
  python3 tools/dump_heocr_crnn_reference.py \
      --onnx heocr-reader-modern-v1.1.onnx --image line.png \
      --heocr-pkg /path/containing/heocr_package_parent \
      --output ref.gguf --source HeOCR/heocr-reader-modern
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parents[1]


def _dequant_weight(wp, wname):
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
    """Replace dynamic-int8 MatMulInteger blocks with float MatMul on dequantized weights."""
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

    skip = set()
    replacement = {}
    new_inits = []
    for n in nodes:
        if n.op_type != "MatMulInteger":
            continue
        dql = producers.get(n.input[0])
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            raise ValueError(f"MatMulInteger {n.name} is not fed by DynamicQuantizeLinear")
        # Find the Cast -> Mul output scale chain.
        cast = consumers.get(n.output[0], [None])[0]
        if cast is None or cast.op_type != "Cast":
            raise ValueError(f"unexpected MatMulInteger consumer for {n.name}")
        mul = consumers.get(cast.output[0], [None])[0]
        if mul is None or mul.op_type != "Mul":
            raise ValueError(f"unexpected Cast consumer for {n.name}")
        scale_muls = [node for node in nodes if node.op_type == "Mul" and dql.output[1] in node.input]
        if len(scale_muls) != 1:
            raise ValueError(f"expected one activation-scale Mul for {dql.name}")
        base = n.input[1][: -len("_quantized")]
        wf = _dequant_weight(wp, n.input[1])
        wname = "deq_" + base.replace("::", "_")
        new_inits.append(numpy_helper.from_array(wf, wname))
        replacement[id(dql)] = onnx.helper.make_node("MatMul", [dql.input[0], wname], [mul.output[0]],
                                                      name=mul.name + "_float")
        skip.update({id(dql), id(n), id(cast), id(mul), id(scale_muls[0])})
    if not replacement:
        raise ValueError("no DynamicQuantizeLinear+MatMulInteger blocks found")

    kept_nodes = []
    for n in nodes:
        if id(n) in replacement:
            kept_nodes.append(replacement[id(n)])
        elif id(n) in skip:
            continue
        else:
            kept_nodes.append(copy.deepcopy(n))
    used = {name for n in kept_nodes for name in n.input}
    kept_inits = [init for init in g.initializer if init.name in used]
    graph = onnx.helper.make_graph(kept_nodes, g.name, g.input, g.output, initializer=kept_inits + new_inits)
    out = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    out.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(out)
    return out


def find_stages(model, layers):
    nodes = list(model.graph.node)
    by_name = {n.name: n for n in nodes if n.name}
    producers = {}
    for n in nodes:
        for out in n.output:
            producers[out] = n

    def by_weight(weight, ops):
        for n in nodes:
            if n.op_type in ops and weight in n.input:
                return n
        raise ValueError(f"no {ops} node consuming {weight}")

    stages = {}
    conv_nodes = [n for n in nodes if n.op_type == "Conv" and n.name.startswith("/cnn/cnn.")]
    if len(conv_nodes) != 6:
        raise ValueError(f"expected 6 cnn convs, found {len(conv_nodes)}")
    for i, conv in enumerate(conv_nodes):
        relu = None
        pool = None
        started = False
        for n in nodes:
            if n is conv:
                started = True
                continue
            if not started:
                continue
            if n.op_type == "Relu" and relu is None:
                relu = n
            elif n.op_type == "MaxPool" and relu is not None and pool is None:
                pool = n
                break
            elif n.op_type == "Conv":
                break
        if relu is None:
            raise ValueError(f"no Relu after conv {i}")
        stages[f"cnn{i}_relu"] = relu.output[0]
        if pool is not None:
            stages[f"cnn{i}_pool"] = pool.output[0]
    collapse = [n for n in nodes if n.op_type == "Conv" and n.name.startswith("/collapse/")][0]
    stages["collapse"] = collapse.output[0]
    crelu = None
    for n in nodes:
        if n is collapse:
            continue
        if collapse.output[0] in n.input and n.op_type == "Relu":
            crelu = n
            break
    if crelu is None:
        raise ValueError("no collapse Relu")
    stages["collapse_relu"] = crelu.output[0]
    squeeze = next(n for n in nodes if n.op_type == "Squeeze" and crelu.output[0] in n.input)
    stages["squeeze"] = squeeze.output[0]
    posconv = by_name.get("/pos/Conv") or next(n for n in nodes if n.op_type == "Conv" and n.name == "/pos/Conv")
    stages["pos_conv"] = posconv.output[0]
    posadd = next(n for n in nodes if n.op_type == "Add" and posconv.output[0] in n.input)
    stages["pos_add"] = posadd.output[0]
    transpose = next(n for n in nodes if n.op_type == "Transpose" and posadd.output[0] in n.input)
    stages["transpose"] = transpose.output[0]

    for i in range(layers):
        p = f"blocks.{i}."
        stages[f"l{i}_norm1"] = by_weight(p + "n1.weight", ("LayerNormalization",)).output[0]
        qkv_add = by_weight(p + "qkv.bias", ("Add",))
        stages[f"l{i}_qkv"] = qkv_add.output[0]
        proj_add = by_weight(p + "proj.bias", ("Add",))
        attn_resid = next(n for n in nodes if n.op_type == "Add" and proj_add.output[0] in n.input)
        stages[f"l{i}_attn_resid"] = attn_resid.output[0]
        stages[f"l{i}_norm2"] = by_weight(p + "n2.weight", ("LayerNormalization",)).output[0]
        up_add = by_weight(p + "ff.0.bias", ("Add",))
        stages[f"l{i}_ffn_up"] = up_add.output[0]
        down_add = by_weight(p + "ff.3.bias", ("Add",))
        # Trace back from the ff.3 Add to the GELU output.
        tensor = next(n for n in down_add.input if n != p + "ff.3.bias")
        for _ in range(16):
            node = producers.get(tensor)
            if node is None:
                break
            if node.op_type in ("MatMul", "MatMulInteger"):
                act = node.input[0]
                producer = producers.get(act)
                if producer is not None and producer.op_type == "DynamicQuantizeLinear":
                    act = producer.input[0]
                stages[f"l{i}_ffn_gelu"] = act
                break
            tensor = node.input[0]
        if f"l{i}_ffn_gelu" not in stages:
            raise ValueError(f"could not locate gelu for block {i}")
        stages[f"l{i}_ffn_linear"] = down_add.output[0]
        out_add = next(n for n in nodes
                       if n.op_type == "Add" and attn_resid.output[0] in n.input and down_add.output[0] in n.input)
        stages[f"l{i}_out"] = out_add.output[0]
    stages["final_norm"] = by_weight("norm.weight", ("LayerNormalization",)).output[0]
    out_add = None
    for n in nodes:
        if n.op_type == "Add" and "out.bias" in n.input:
            out_add = n
            break
    if out_add is None:
        raise ValueError("no head Add with out.bias")
    final_name = model.graph.output[0].name
    stages["trunk_logits"] = out_add.output[0]
    if final_name != out_add.output[0]:
        stages["logits"] = final_name
    else:
        del stages["trunk_logits"]
        stages["logits"] = out_add.output[0]
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--heocr-pkg", required=True,
                    help="directory containing the extracted heocr package (PyPI heocr 0.4.31)")
    ap.add_argument("--convention", type=int, default=-1,
                    help="convention index (0 modern, 1 biblical, 2 liturgical) or -1 auto (router)")
    ap.add_argument("--original", action="store_true",
                    help="reference = unmodified published graph (dynamic int8 activation quant)")
    ap.add_argument("--source", default="HeOCR/heocr-reader")
    ap.add_argument("--label", help="optional ground-truth text stored as heocr.label")
    ap.add_argument("--meta-json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.heocr_pkg).resolve()))
    from heocr.ocr.crnn import CrnnReader, input_width
    from heocr.ocr.convention import CONVENTIONS, CantillationRouter, infer_convention
    from PIL import Image

    model = onnx.load(args.onnx, load_external_data=False)
    md = {p.key: p.value for p in model.metadata_props}
    alphabet = json.loads(md["heocr.crnn.alphabet"])
    num_classes = len(alphabet) + 1
    height = int(md.get("heocr.crnn.height", "48"))
    resample = md.get("heocr.crnn.resample", "bilinear")
    layers = sum(1 for n in model.graph.node
                 if n.op_type == "LayerNormalization" and "/blocks." in n.name and "/n1/" in n.name)
    stages = find_stages(model, layers)

    has_int8 = any(n.op_type == "MatMulInteger" for n in model.graph.node)
    if has_int8 and not args.original:
        run_model = float_matmul_model(model)
        reference_kind = "float-matmul"
    else:
        run_model = model
        reference_kind = "onnx-original" + ("-int8" if has_int8 else "-float")

    known = {out for n in model.graph.node for out in n.output}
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

    img = Image.open(args.image)
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    width_px = input_width(*img.size, height)
    resized = img.convert("L").resize((width_px, height), Image.Resampling[resample.upper()])
    pixels = (1.0 - np.asarray(resized, dtype=np.float32) / 255.0)[None, None, :, :]

    has_convention = any(i.name == "convention" for i in model.graph.input)
    requested = args.convention
    resolved = 0
    if has_convention:
        if requested < 0:
            router = CantillationRouter(md["heocr.crnn.cantillation_router"]) if "heocr.crnn.cantillation_router" in md else None
            tag = infer_convention("")
            if router is not None:
                tag = router.classify(img, "")
            resolved = CONVENTIONS.index(tag)
        else:
            resolved = requested
    feeds = {"image": pixels}
    if has_convention:
        feeds["convention"] = np.asarray([resolved], dtype=np.int64)

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(run_model.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])
    out_names = list(stages.values())
    results = sess.run(out_names, feeds)
    by_name = dict(zip(out_names, results))

    # Upstream reader text (independent of the native decoder).
    raw = Path(args.onnx).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    kwargs = {}
    if has_convention:
        kwargs["convention"] = None if requested < 0 else CONVENTIONS[requested]
    reader = CrnnReader(str(args.onnx), sha, **kwargs)
    readings = reader.read_many([img], gated=False, alternatives=False)
    reading = readings[0]
    decoded = reading.text if reading is not None else ""

    import gguf

    writer = gguf.GGUFWriter(args.output, arch="heocr_crnn-reference")
    writer.add_string("general.source", args.source)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("heocr.reference", reference_kind)
    writer.add_string("heocr.model_onnx_sha256", sha)
    writer.add_string("heocr.decoded", decoded)
    writer.add_float32("heocr.confidence", float(reading.confidence) if (reading and reading.confidence is not None) else 0.0)
    if has_convention:
        # stored as strings so crispembed_diff::Ref (which keeps string
        # metadata) can tell the diff binary which convention to run.
        writer.add_string("heocr.convention", str(resolved))
        writer.add_string("heocr.convention_requested", str(requested))
    writer.add_uint32("heocr.input_width", int(width_px))
    writer.add_uint32("heocr.input_height", height)
    writer.add_uint32("heocr.steps", int(width_px // 4))
    writer.add_uint32("heocr.num_layers", layers)
    writer.add_uint32("heocr.num_classes", num_classes)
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
    summary = {
        "output": args.output, "onnx": args.onnx, "image": args.image, "reference": reference_kind,
        "decoded": decoded, "convention": resolved if has_convention else None,
        "input_width": int(width_px), "steps": int(width_px // 4), "layers": layers,
        "stages": len(captures), "bytes": Path(args.output).stat().st_size,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
