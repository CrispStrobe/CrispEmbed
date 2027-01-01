#!/usr/bin/env python3
"""Convert the HeOCR 48 px CRNN line-reader family (``heocr.crnn.line.v1``) to GGUF.

The family (all Apache-2.0, Hugging Face ``HeOCR/heocr-reader-*``):

  print v1.1       8 blocks 384d/FFN 1536, 162 classes, dynamic-int8 MatMuls
  modern v1.1      6 blocks 320d/FFN 1280, 171 classes, FP16 storage
  literature v1.0  8 blocks 384d/FFN 1536, 162 classes, FP32 storage
  pointed v2.0     8 blocks 384d/FFN 1536, 162 classes, dynamic-int8, convention input, Lanczos
  fullypointed v1.0 same as pointed with bilinear resample
  table v1.2       6 blocks 320d/FFN 1280, 171 classes, FP16 storage

Graph (identical shape across the six):

  input ``image`` [1, 1, 48, width] float32 (``1 - gray/255``)
  -> six 3x3 convs 32/64/128/128/192/192 with ReLU and MaxPool after convs
     0 (2x2), 1 (2x2), 3 (2x1), 5 (2x1)  (height 48 -> 3, width -> width/4)
  -> collapse conv 3x1 -> hidden + ReLU (height 1) -> squeeze
  -> depthwise 1-D conv k=7 pad=3 (per channel) + bias, residual add
  -> transpose [1, T, hidden]
  -> N transformer blocks: LayerNorm eps 1e-5, QKV (hidden -> 3*hidden),
     multi-head self-attention with heads=8 and q scaled by 1/sqrt(head_dim),
     out projection residual; LayerNorm; FFN up (GELU erf) + down residual
  -> final LayerNorm -> head (hidden -> classes) -> raw CTC logits [1, T, classes].

Pointed/fullypointed add a second input ``convention`` int64 [1]
(0 modern, 1 biblical, 2 liturgical) and two post-head correction stages
(per-convention 384->128->162 MLP deltas on the final normalised hidden state
plus an editable-class guard); they are stored as GGUF metadata arrays
(``heocr.router.*`` and ``heocr.router2.*``) so quantization never touches them.

Weights: fp16-stored initializers are upcast to float32; dynamic-int8
MatMulInteger weights are dequantized exactly with their per-output-channel
scale and zero point as ``(q - zp) * scale`` and transposed to ggml layout.
The converter writes raw CTC logits (no LogSoftmax), raw logits are decoded
by the runtime with greedy CTC, softmax confidence over nonblank frames and
the upstream HeOCR post-processing (``heocr.ocr.crnn`` 0.4.31).

Usage:
  python3 models/convert-heocr-crnn-to-gguf.py \
      --onnx heocr-reader-print-v1.1.onnx \
      --output heocr-print-v1.1-f16.gguf --fp16 \
      --version 1.1 --source HeOCR/heocr-reader-print \
      --canonical-marks 1 --name heocr-print-v1.1
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA = "heocr.crnn.line.v1"
ARCH = "heocr_crnn"


def onnx_weights(onnx_path):
    """Return (model, {initializer name: array})."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path, load_external_data=False)
    wp = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    return model, wp


def constant_tensors(model):
    from onnx import numpy_helper

    out = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                out[node.output[0]] = numpy_helper.to_array(attr.t)
    return out


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def transposed(a):
    """ONNX MatMul weight [in, out] -> ggml layout [out, in] C-order."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32).T)


def dequant_per_channel(q, scale, zp, what):
    """ONNX per-output-channel MatMulInteger dequantization: (q - zp) * scale."""
    q = np.asarray(q)
    scale = np.asarray(scale, dtype=np.float32).reshape(-1)
    zp = np.asarray(zp).reshape(-1)
    if q.ndim != 2 or scale.shape[0] != q.shape[1] or zp.shape[0] != q.shape[1]:
        raise ValueError(f"unsupported MatMulInteger layout for {what}: q {q.shape} scale {scale.shape} zp {zp.shape}")
    return ((q.astype(np.float32) - zp.astype(np.float32).reshape(1, -1)) * scale.reshape(1, -1)).astype(np.float32)


def build_tensors(wp, model):
    """Map ONNX initializers/quantized weights to semantic GGUF tensors + topology."""
    consts = constant_tensors(model)
    nodes = list(model.graph.node)
    producers = {}
    for node in nodes:
        for output in node.output:
            producers[output] = node

    def resolved(name, what="value"):
        if name in wp:
            return wp[name]
        if name in consts:
            return consts[name]
        node = producers.get(name)
        if node is not None and node.op_type == "Cast":
            a = resolved(node.input[0], what)
            to = next((attr.i for attr in node.attribute if attr.name == "to"), 1)
            if to == 1:
                return np.asarray(a, dtype=np.float32)
            return a
        raise KeyError(f"cannot resolve {what} {name!r} ({node.op_type if node is not None else 'unknown'})")

    def matmul_node_for_bias(bias_name):
        for node in nodes:
            if node.op_type != "Add" or bias_name not in node.input:
                continue
            tensor = next(n for n in node.input if n != bias_name)
            seen = 0
            while tensor in producers and producers[tensor].op_type not in ("MatMul", "MatMulInteger"):
                tensor = producers[tensor].input[0]
                seen += 1
                if seen > 16:
                    break
            producer = producers.get(tensor)
            if producer is not None and producer.op_type in ("MatMul", "MatMulInteger"):
                return producer
        raise KeyError(f"no MatMul/MatMulInteger feeds bias {bias_name}")

    def linear_weight(bias_name, what):
        node = matmul_node_for_bias(bias_name)
        if node.op_type == "MatMul":
            w = resolved(node.input[1], what)
            if w.ndim != 2:
                raise ValueError(f"{what} MatMul weight shape {w.shape} != 2D")
            return np.asarray(w, dtype=np.float32), int(w.shape[1])
        wname = node.input[1]
        base = wname[: -len("_quantized")] if wname.endswith("_quantized") else wname
        q = wp[wname]
        scale = np.asarray(resolved(base + "_scale", f"{what} scale"))
        zp = np.asarray(resolved(base + "_zero_point", f"{what} zero_point"))
        w = dequant_per_channel(q, scale, zp, what)
        return w, int(w.shape[1])

    tensors = {}
    info = {}

    # --- conv stem: /cnn/cnn.{0,4,8,11,15,18}/Conv in execution order --------
    conv_nodes = [n for n in nodes if n.op_type == "Conv" and n.name.startswith("/cnn/cnn.")]
    if len(conv_nodes) != 6:
        raise ValueError(f"expected 6 stem/block convs, found {len(conv_nodes)}")
    pool_after = {}
    pending_conv = None
    conv_index = 0
    for node in nodes:
        if node.op_type == "Conv" and node.name.startswith("/cnn/cnn."):
            pending_conv = conv_index
            conv_index += 1
        elif node.op_type == "MaxPool" and pending_conv is not None:
            attrs = {a.name: list(a.ints) if a.type == 7 else a.i for a in node.attribute}
            kh, kw = attrs["kernel_shape"]
            sh, sw = attrs.get("strides", [1, 1])
            if [sh, sw] != [kh, kw]:
                raise ValueError(f"unexpected pool strides {sh,sw} for kernel {kh,kw}")
            pool_after[pending_conv] = (kh, kw)
            pending_conv = None
    channels = []
    pool_kh = [0] * 6
    pool_kw = [0] * 6
    for i, node in enumerate(conv_nodes):
        w = np.asarray(resolved(node.input[1], f"conv {i} weight"), dtype=np.float32)
        if w.ndim != 4 or w.shape[2:] != (3, 3):
            raise ValueError(f"conv {i} unexpected shape {w.shape}")
        tensors[f"cnn.{i}.weight"] = f32(w)
        tensors[f"cnn.{i}.bias"] = f32(resolved(node.input[2], f"conv {i} bias"))
        channels.append(int(w.shape[0]))
        if i in pool_after:
            pool_kh[i], pool_kw[i] = pool_after[i]

    # --- collapse conv 3x1 -> hidden + ReLU ----------------------------------
    collapse = [n for n in nodes if n.op_type == "Conv" and n.name.startswith("/collapse/")]
    if len(collapse) != 1:
        raise ValueError(f"expected one collapse conv, found {len(collapse)}")
    cb = collapse[0]
    cw = np.asarray(resolved(cb.input[1], "collapse weight"), dtype=np.float32)
    if cw.ndim != 4 or cw.shape[2:] != (3, 1):
        raise ValueError(f"collapse weight shape {cw.shape} != [hidden, c, 3, 1]")
    hidden = int(cw.shape[0])
    tensors["collapse.weight"] = f32(cw)
    tensors["collapse.bias"] = f32(resolved(cb.input[2], "collapse bias"))

    # --- depthwise 1-D positional conv (k=7, pad=3) --------------------------
    pos_nodes = [n for n in nodes if n.op_type == "Conv" and n.name == "/pos/Conv"]
    if len(pos_nodes) != 1:
        raise ValueError("positional conv /pos/Conv not found")
    pn = pos_nodes[0]
    pw = np.asarray(resolved(pn.input[1], "pos weight"), dtype=np.float32)
    if pw.ndim != 3 or pw.shape != (hidden, 1, 7):
        raise ValueError(f"pos weight shape {pw.shape} != ({hidden}, 1, 7)")
    attrs = {a.name: list(a.ints) if a.type == 7 else a.i for a in pn.attribute}
    if attrs.get("group") != hidden or attrs.get("kernel_shape") != [7] or attrs.get("pads") != [3, 3]:
        raise ValueError(f"unexpected pos conv attributes {attrs}")
    # ONNX [C, 1, 7] -> [7, C] so each tap is a contiguous row for ggml.
    tensors["positional.pos.weight"] = f32(pw[:, 0, :].T)
    tensors["positional.pos.bias"] = f32(resolved(pn.input[2], "pos bias"))
    info["pos_kernel"] = 7
    info["pos_pad"] = 3

    # --- transformer layers --------------------------------------------------
    layers = 0
    while f"/blocks.{layers}/n1/LayerNormalization" in {n.name for n in nodes}:
        layers += 1
    if layers < 1:
        raise ValueError("no transformer blocks found")
    ffn = int(np.asarray(resolved(f"blocks.0.ff.0.bias", "ffn bias"), dtype=np.float32).shape[0])
    heads = None
    for node in nodes:
        if node.op_type == "Concat" and any(out.endswith("/Concat_output_0") for out in node.output):
            # qkv reshape shape is built from [T, -1, 3, heads]
            vals = []
            for inp in node.input:
                if inp in consts:
                    arr = np.asarray(consts[inp]).reshape(-1)
                    if arr.size == 1:
                        vals.append(int(arr[0]))
            if 3 in vals:
                others = [v for v in vals if v > 1 and v != 3]
                if len(others) == 1:
                    heads = others[0]
                    break
    if heads is None:
        raise ValueError("cannot derive attention head count from the qkv reshape constants")
    if hidden % heads != 0:
        raise ValueError(f"heads {heads} does not divide hidden {hidden}")
    head_dim = hidden // heads

    for i in range(layers):
        p = f"blocks.{i}."
        g = f"enc.blk.{i}."
        tensors[g + "norm1.weight"] = f32(resolved(p + "n1.weight", f"block {i} norm1 w"))
        tensors[g + "norm1.bias"] = f32(resolved(p + "n1.bias", f"block {i} norm1 b"))
        qkv, out_dim = linear_weight(p + "qkv.bias", f"block {i} qkv")
        if out_dim != 3 * hidden or qkv.shape[0] != hidden:
            raise ValueError(f"block {i} qkv weight shape {qkv.shape} != ({hidden}, {3*hidden})")
        tensors[g + "attn.qkv.weight"] = transposed(qkv)
        tensors[g + "attn.qkv.bias"] = f32(resolved(p + "qkv.bias", f"block {i} qkv b"))
        proj, out_dim = linear_weight(p + "proj.bias", f"block {i} proj")
        if out_dim != hidden or proj.shape[0] != hidden:
            raise ValueError(f"block {i} proj weight shape {proj.shape}")
        tensors[g + "attn.out.weight"] = transposed(proj)
        tensors[g + "attn.out.bias"] = f32(resolved(p + "proj.bias", f"block {i} proj b"))
        tensors[g + "norm2.weight"] = f32(resolved(p + "n2.weight", f"block {i} norm2 w"))
        tensors[g + "norm2.bias"] = f32(resolved(p + "n2.bias", f"block {i} norm2 b"))
        up, out_dim = linear_weight(p + "ff.0.bias", f"block {i} ff up")
        if out_dim != ffn or up.shape[0] != hidden:
            raise ValueError(f"block {i} ffn up shape {up.shape}")
        tensors[g + "ffn.up.weight"] = transposed(up)
        tensors[g + "ffn.up.bias"] = f32(resolved(p + "ff.0.bias", f"block {i} ff up b"))
        down, out_dim = linear_weight(p + "ff.3.bias", f"block {i} ff down")
        if out_dim != hidden or down.shape[0] != ffn:
            raise ValueError(f"block {i} ffn down shape {down.shape}")
        tensors[g + "ffn.down.weight"] = transposed(down)
        tensors[g + "ffn.down.bias"] = f32(resolved(p + "ff.3.bias", f"block {i} ff down b"))

    tensors["enc.norm.weight"] = f32(resolved("norm.weight", "final norm w"))
    tensors["enc.norm.bias"] = f32(resolved("norm.bias", "final norm b"))
    head_w, num_classes = linear_weight("out.bias", "head")
    if head_w.shape[0] != hidden:
        raise ValueError(f"head weight shape {head_w.shape}")
    tensors["head.weight"] = transposed(head_w)
    tensors["head.bias"] = f32(resolved("out.bias", "head bias"))

    activation_quant = "u8-per-tensor-matmul" if any(n.op_type == "DynamicQuantizeLinear" for n in nodes) else "none"
    info.update({
        "layers": layers,
        "hidden": hidden,
        "ffn": ffn,
        "num_heads": heads,
        "head_dim": head_dim,
        "cnn_channels": channels,
        "pool_kh": pool_kh,
        "pool_kw": pool_kw,
        "collapse_kernel_h": 3,
        "collapse_kernel_w": 1,
        "num_classes": num_classes,
        "activation_quant": activation_quant,
    })

    # --- pointed / fullypointed post-head correction stages -------------------
    router = {}
    prefixes = sorted({name[: -len("cw1")] for name in wp if name.endswith("cw1") and (name[: -len("cw1")] + "cb1") in wp},
                      key=lambda pre: nodes.index(next(n for n in nodes if any(i in wp and i.startswith(pre + "cw") for i in n.input))))
    for idx, pre in enumerate(prefixes):
        need = [pre + k for k in ("cw1", "cb1", "cw2", "cb2", "cpoints", "cfloor", "cmargin")]
        if any(k not in wp for k in need):
            raise ValueError(f"incomplete correction stage {pre!r}: missing {[k for k in need if k not in wp]}")
        stage = {
            "w1": f32(wp[pre + "cw1"]), "b1": f32(wp[pre + "cb1"]),
            "w2": f32(wp[pre + "cw2"]), "b2": f32(wp[pre + "cb2"]),
            "cpoints": [int(bool(x)) for x in np.asarray(wp[pre + "cpoints"]).reshape(-1)],
            "cfloor": float(np.asarray(wp[pre + "cfloor"]).reshape(-1)[0]),
            "cmargin": float(np.asarray(wp[pre + "cmargin"]).reshape(-1)[0]),
        }
        el_key = "eligible_conventions"
        if el_key in wp:
            stage["eligible"] = [int(bool(x)) for x in np.asarray(wp[el_key]).reshape(-1)]
        router["stage1" if idx == 0 else "stage2"] = stage
    if router:
        info["router"] = router
    return tensors, info


def write_gguf(output, tensors, meta, info, fp16):
    import gguf

    alphabet = json.loads(meta["alphabet"]) if isinstance(meta["alphabet"], str) else list(meta["alphabet"])
    classes = info["num_classes"]
    if len(alphabet) + 1 != classes:
        raise ValueError(f"alphabet has {len(alphabet)} entries but model has {classes} classes")

    writer = gguf.GGUFWriter(str(output), arch=ARCH)
    writer.add_string("general.name", meta.get("name", "heocr-crnn"))
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", meta.get("source", "HeOCR/heocr-reader"))
    if meta.get("source_sha256"):
        writer.add_string("general.source_onnx_sha256", meta["source_sha256"])
    writer.add_uint32("heocr.format_version", 1)
    writer.add_string("heocr.version", meta.get("version", "1.0"))
    writer.add_string("heocr.schema", meta.get("schema", SCHEMA))
    writer.add_uint32("heocr.line_height", int(meta.get("height", 48)))
    writer.add_uint32("heocr.max_width", 2048)
    writer.add_uint32("heocr.min_width", 4)
    writer.add_uint32("heocr.stride", 4)
    writer.add_uint32("heocr.height_stride", int(meta.get("height", 48)) // 3)
    writer.add_uint32("heocr.num_classes", classes)
    writer.add_array("heocr.alphabet", list(alphabet))
    writer.add_float32("heocr.min_confidence", float(meta.get("min_confidence", 0.0)))
    writer.add_string("heocr.resample", meta.get("resample", "bilinear"))
    writer.add_float32("heocr.margin_y", float(meta.get("margin_y", 0.0)))
    writer.add_uint32("heocr.canonical_marks", int(meta.get("canonical_marks", 0)))
    writer.add_uint32("heocr.hidden_size", info["hidden"])
    writer.add_uint32("heocr.ffn_size", info["ffn"])
    writer.add_uint32("heocr.num_layers", info["layers"])
    writer.add_uint32("heocr.num_heads", info["num_heads"])
    writer.add_uint32("heocr.head_dim", info["head_dim"])
    writer.add_array("heocr.cnn_channels", [int(c) for c in info["cnn_channels"]])
    writer.add_array("heocr.cnn_pool_kh", [int(x) for x in info["pool_kh"]])
    writer.add_array("heocr.cnn_pool_kw", [int(x) for x in info["pool_kw"]])
    writer.add_uint32("heocr.collapse_kernel_h", int(info["collapse_kernel_h"]))
    writer.add_uint32("heocr.collapse_kernel_w", int(info["collapse_kernel_w"]))
    writer.add_uint32("heocr.pos_kernel", int(info["pos_kernel"]))
    writer.add_uint32("heocr.pos_pad", int(info["pos_pad"]))
    writer.add_string("heocr.activation_quant", info["activation_quant"])

    if "conventions" in meta:
        writer.add_string("heocr.conventions", meta["conventions"])
        writer.add_uint32("heocr.num_conventions", len(json.loads(meta["conventions"])))
    if "cantillation_router" in meta:
        writer.add_string("heocr.cantillation_router", meta["cantillation_router"])

    router = info.get("router", {})
    for stage_name, prefix, allow_gate in (("stage1", "heocr.router", True), ("stage2", "heocr.router2", False)):
        st = router.get(stage_name)
        if st is None:
            continue
        w1, b1, w2, b2 = st["w1"], st["b1"], st["w2"], st["b2"]
        nconv = int(w1.shape[0])
        hidden = info["hidden"]
        mid = int(w1.shape[2])
        classes_n = classes
        if w1.shape != (nconv, hidden, mid) or w2.shape != (nconv, mid, classes_n):
            raise ValueError(f"router {stage_name} weight shapes {w1.shape} {w2.shape} unexpected")
        if b1.size != nconv * mid or b2.size != nconv * classes_n:
            raise ValueError(f"router {stage_name} bias sizes {b1.shape} {b2.shape} unexpected")
        writer.add_array(prefix + ".w1", [float(x) for x in w1.reshape(-1)])
        writer.add_array(prefix + ".b1", [float(x) for x in b1.reshape(-1)])
        writer.add_array(prefix + ".w2", [float(x) for x in w2.reshape(-1)])
        writer.add_array(prefix + ".b2", [float(x) for x in b2.reshape(-1)])
        writer.add_array(prefix + ".cpoints", [int(x) for x in st["cpoints"]])
        writer.add_float32(prefix + ".cfloor", float(st["cfloor"]))
        writer.add_float32(prefix + ".cmargin", float(st["cmargin"]))
        writer.add_uint32(prefix + ".nconv", nconv)
        if allow_gate and "eligible" in st:
            writer.add_array(prefix + ".eligible", [int(x) for x in st["eligible"]])

    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        # The CTC head and the positional conv vector stay F32 under --fp16:
        # the head is the decision boundary and the positional conv feeds a
        # residual add with F32 hidden states.
        keep_f32 = name in ("head.weight", "positional.pos.weight")
        if fp16 and not keep_f32 and arr.ndim >= 2 and arr.size >= 256:
            arr = arr.astype(np.float16)
            dtype = gguf.GGMLQuantizationType.F16
        writer.add_tensor(name, arr, raw_dtype=dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    total = sum(t.size for t in tensors.values())
    for stage_name in ("stage1", "stage2"):
        st = router.get(stage_name)
        if st is not None:
            total += st["w1"].size + st["b1"].size + st["w2"].size + st["b2"].size
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="HeOCR heocr.crnn.line.v1 ONNX file")
    ap.add_argument("--alphabet", help="JSON alphabet file (required when the ONNX metadata lacks heocr.crnn.alphabet)")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D tensors as F16 (head and positional conv stay F32)")
    ap.add_argument("--version", default="1.0", help="Model version recorded in heocr.version")
    ap.add_argument("--source", default="HeOCR/heocr-reader", help="Hugging Face source repo recorded as general.source")
    ap.add_argument("--name", help="general.name")
    ap.add_argument("--canonical-marks", type=int, choices=(0, 1), default=None,
                    help="Sort combining marks by canonical combining class after bidi (upstream sets it for print and convention-aware readers)")
    ap.add_argument("--min-confidence", type=float, default=None, help="Override heocr.crnn.min_confidence")
    ap.add_argument("--resample", choices=("bilinear", "lanczos"), default=None, help="Override heocr.crnn.resample")
    ap.add_argument("--margin-y", type=float, default=None, help="Override heocr.crnn.margin_y")
    ap.add_argument("--meta-json", help="Write the GGUF metadata summary as JSON")
    args = ap.parse_args()

    onnx_bytes = Path(args.onnx).read_bytes()
    model, wp = onnx_weights(args.onnx)
    md = {p.key: p.value for p in model.metadata_props}
    if md.get("heocr.crnn.schema") != SCHEMA:
        raise SystemExit(f"unexpected schema {md.get('heocr.crnn.schema')!r} (need {SCHEMA})")

    alphabet_json = md.get("heocr.crnn.alphabet")
    if alphabet_json is None:
        if not args.alphabet:
            raise SystemExit("ONNX metadata has no heocr.crnn.alphabet; pass --alphabet")
        alphabet_json = Path(args.alphabet).read_text()
    alphabet = json.loads(alphabet_json)
    if not alphabet or any(not isinstance(c, str) or len(c) != 1 for c in alphabet) or len(set(alphabet)) != len(alphabet):
        raise SystemExit("invalid alphabet metadata")

    height = int(md.get("heocr.crnn.height", "48"))
    if height != 48:
        raise SystemExit(f"unexpected line height {height} (family is 48 px)")
    min_conf = args.min_confidence if args.min_confidence is not None else float(md.get("heocr.crnn.min_confidence", "0.0"))
    resample = args.resample or md.get("heocr.crnn.resample", "bilinear")
    if resample not in ("bilinear", "lanczos"):
        raise SystemExit(f"unknown resample filter {resample!r}")
    margin_y = args.margin_y if args.margin_y is not None else float(md.get("heocr.crnn.margin_y", "0.0"))
    conventions = md.get("heocr.crnn.conventions")
    if args.canonical_marks is not None:
        canonical_marks = args.canonical_marks
    else:
        # Upstream heocr sets canonical mark ordering for the print reader and
        # for every convention-aware (pointed/fullypointed) reader.
        canonical_marks = 1 if (conventions or "print" in args.source) else 0

    meta = {
        "alphabet": json.dumps(alphabet, ensure_ascii=False),
        "version": args.version,
        "source": args.source,
        "source_sha256": hashlib.sha256(onnx_bytes).hexdigest(),
        "name": args.name,
        "height": height,
        "min_confidence": min_conf,
        "resample": resample,
        "margin_y": margin_y,
        "canonical_marks": canonical_marks,
        "schema": SCHEMA,
    }
    if conventions:
        meta["conventions"] = conventions
    if "heocr.crnn.cantillation_router" in md:
        meta["cantillation_router"] = md["heocr.crnn.cantillation_router"]

    tensors, info = build_tensors(wp, model)
    total = write_gguf(args.output, tensors, meta, info, args.fp16)
    summary = {
        "output": str(args.output),
        "onnx": str(args.onnx),
        "onnx_sha256": meta["source_sha256"],
        "paradigm": "heocr_crnn",
        "version": args.version,
        "source": args.source,
        "bytes": os.path.getsize(args.output),
        "tensors": len(tensors),
        "params": total,
        "classes": info["num_classes"],
        "alphabet": len(alphabet),
        "height": height,
        "hidden": info["hidden"],
        "layers": info["layers"],
        "heads": info["num_heads"],
        "head_dim": info["head_dim"],
        "ffn": info["ffn"],
        "cnn_channels": info["cnn_channels"],
        "pool_kh": info["pool_kh"],
        "pool_kw": info["pool_kw"],
        "activation_quant": info["activation_quant"],
        "min_confidence": min_conf,
        "resample": resample,
        "margin_y": margin_y,
        "canonical_marks": canonical_marks,
        "conventions": json.loads(conventions) if conventions else None,
        "router_stages": sorted(info.get("router", {}).keys()),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
