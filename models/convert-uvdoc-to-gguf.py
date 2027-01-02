#!/usr/bin/env python3
"""Convert HeOCR flatten-uvdoc v1.0 (UVDoc ONNX) to GGUF.

Upstream: HeOCR/heocr-flatten-uvdoc (MIT, a copy of UVDoc by Tanguy Magne et al.
at tanguymagne/UVDoc commit 4c9b82b537057aff2526e6dd118a847cdd072e82), ONNX file
heocr-flatten-uvdoc-v1.0.onnx (7,966,657 bytes) / uvdoc_flat_int8.onnx.  The
published ONNX file is the UVDocnet (num_filter=32, kernel_size=5) network with
the larger initializers packed as int8 per output channel (DequantizeLinear
axis 0); everything else is float32.

Graph (ONNX Runtime verification, input image float32 [1,3,712,488] RGB / 255):
  resnet_head: Conv5x5 s2 3->32 (pad2) ReLU, Conv5x5 s2 32->32 (pad2) ReLU
  layer1: 3 residual blocks 32ch (5x5 d1, ReLU, 5x5, add, ReLU; blocks 1-2 d3)
  layer2: downsample Conv5x5 s2 32->64; 4 blocks 64ch (first conv1 s2 32->64
          + downsample skip; blocks 1-3 d3)
  layer3: downsample Conv5x5 s2 64->128; 6 blocks 128ch (first conv1 s2 64->128
          + downsample skip; blocks 1-5 d3)
  bridges from layer3 (all 128ch 3x3 dilated): bridge1 d1; bridge2 d2;
          bridge3 d5; bridge4 d8,d3,d2; bridge5 d12,d7,d4; bridge6 d18,d12,d6
  concat (768ch) -> 1x1 Conv 768->128 ReLU
  out_point_positions2D: reflect-pad 2 -> Conv5x5 128->32 (valid)
          -> PRelu (single scalar slope) -> reflect-pad 2 -> Conv5x5 32->2
          -> grid [1,2,45,31] = (x, y) on the photo in [-1, 1]

Weights are dequantized exactly ``(q - zp) * scale`` per output channel and kept
in the numpy [OC, IC, KH, KW] row-major layout that is already ggml's
ne=[KW,KH,IC,OC] conv layout.  Biases and the PRelu slope stay F32 under --fp16.

Usage:
  python3 models/convert-uvdoc-to-gguf.py \
      --onnx heocr-flatten-uvdoc-v1.0.onnx \
      --output heocr-flatten-uvdoc-v1.0-f16.gguf --fp16 \
      --source HeOCR/heocr-flatten-uvdoc \
      --source-revision 0ba4107b4c4fbd58336e398a102c027c9e6276af
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ARCH = "uvdoc"
FORMAT_VERSION = 1

INPUT_W, INPUT_H = 488, 712
GRID_H, GRID_W = 45, 31
AROUND_ROWS, AROUND_COLS = 4, 3
EDGE_STEPS = 4
BENT_DEG = 7.5
SPREAD_DEG = 3.0
SURER = 1.01


def onnx_weights(onnx_path):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path, load_external_data=False)
    wp = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    return model, wp


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def dequant_axis0(wp, qname, what):
    """Resolve an initializer or DequantizeLinear(axis=0) tensor to float32."""
    if qname in wp:
        return np.asarray(wp[qname], dtype=np.float32)
    base = qname
    if base + "_q" in wp:
        q = np.asarray(wp[base + "_q"])
        s = np.asarray(wp[base + "_s"], dtype=np.float32)
        z = np.asarray(wp[base + "_z"])
    else:
        raise KeyError(f"cannot resolve {what} weight {qname!r}")
    if q.ndim < 2 or s.shape[0] != q.shape[0] or z.shape[0] != q.shape[0]:
        raise ValueError(f"unsupported per-channel layout for {what}: q {q.shape} s {s.shape} z {z.shape}")
    return ((q.astype(np.float32) - z.reshape(-1, *[1] * (q.ndim - 1))) *
            s.reshape(-1, *[1] * (q.ndim - 1))).astype(np.float32)


def attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == 7:
                return list(a.ints)
            if a.type == 2:
                return a.i
            if a.type == 3:
                return a.s.decode()
    return default


def conv_semantic_name(name):
    """Map an ONNX Conv node name to the GGUF tensor prefix."""
    m = re.match(r"^/net/resnet_head/resnet_head\.(\d+)/Conv$", name)
    if m:
        return "head.1" if m.group(1) == "3" else "head.0"
    m = re.match(r"^/net/resnet_down/layer(\d+)/layer\d+\.(\d+)/(conv1|conv2)(?:/\w[\w.]*)?/Conv$", name)
    if m:
        return f"layer{m.group(1)}.{m.group(2)}.{m.group(3)}"
    m = re.match(r"^/net/resnet_down/layer(\d+)/layer\d+\.(\d+)/downsample/.*/Conv$", name)
    if m:
        if m.group(1) not in ("2", "3") or m.group(2) != "0":
            raise ValueError(f"unexpected downsample placement: {name}")
        return f"layer{m.group(1)}.downsample"
    m = re.match(r"^/net/bridge_(\d+)/bridge_\d+\.(\d+)/bridge_\d+\.\d+\.0/Conv$", name)
    if m:
        return f"bridge.{m.group(1)}.{m.group(2)}"
    if name == "/net/bridge_concat/bridge_concat.0/Conv":
        return "bridge_concat"
    m = re.match(r"^/net/out_point_positions2D/out_point_positions2D\.(\d+)/Conv$", name)
    if m:
        return f"out.{m.group(1)}"
    raise ValueError(f"unrecognised Conv node {name}")


def build_tensors(wp, model):
    nodes = list(model.graph.node)
    producers = {}
    for node in nodes:
        for out in node.output:
            producers[out] = node

    def weight_of(qname, what):
        # Resolve a DequantizeLinear output back to its _q/_s/_z initializer names.
        if qname in wp:
            return np.asarray(wp[qname], dtype=np.float32)
        node = producers.get(qname)
        if node is not None and node.op_type == "DequantizeLinear":
            q = np.asarray(wp[node.input[0]])
            base = node.input[0]
            if base.endswith("_q"):
                base = base[: -len("_q")]
                s = np.asarray(wp[base + "_s"], dtype=np.float32)
                z = np.asarray(wp[base + "_z"])
            else:
                s = np.asarray(wp[node.input[1]], dtype=np.float32)
                z = np.asarray(wp[node.input[2]])
            axis = attr(node, "axis", 0)
            if axis != 0:
                raise ValueError(f"unexpected DequantizeLinear axis {axis} for {what}")
            if s.shape[0] != q.shape[0] or z.shape[0] != q.shape[0]:
                raise ValueError(f"unsupported per-channel layout for {what}: q {q.shape} s {s.shape}")
            return ((q.astype(np.float32) - z.reshape(-1, *[1] * (q.ndim - 1))) *
                    s.reshape(-1, *[1] * (q.ndim - 1))).astype(np.float32)
        if qname.endswith("_q") and qname[:-2] + "_s" in wp:
            return dequant_axis0(wp, qname[:-2], what)
        raise KeyError(f"cannot resolve {what} weight {qname!r}")

    def bias_of(name, what):
        if name in wp:
            return np.asarray(wp[name], dtype=np.float32)
        raise KeyError(f"cannot resolve {what} bias {name!r}")

    tensors = {}
    counts = {"layer1": 0, "layer2": 0, "layer3": 0, "bridge1": 0, "bridge2": 0, "bridge3": 0,
              "bridge4": 0, "bridge5": 0, "bridge6": 0}
    for node in nodes:
        if node.op_type != "Conv":
            continue
        sem = conv_semantic_name(node.name)
        w = weight_of(node.input[1], sem)
        b = bias_of(node.input[2], sem)
        if w.ndim != 4:
            raise ValueError(f"{sem} weight is not 4D: {w.shape}")
        k = attr(node, "kernel_shape")
        if k != [w.shape[2], w.shape[3]]:
            raise ValueError(f"{sem} kernel_shape {k} != weight {w.shape}")
        # Flat bytes match ggml ne=[KW,KH,IC,OC]; store as 2-D [OC, IC*KH*KW]
        # so the quantizer can flatten/quantize conv weights (the runtime
        # dequantizes and reshapes them back to 4-D).
        tensors[f"{sem}.weight"] = f32(w.reshape(w.shape[0], -1))
        tensors[f"{sem}.bias"] = f32(b)
        if sem.startswith("bridge."):
            counts["bridge" + sem.split(".")[1]] += 1
        elif sem.startswith("layer"):
            counts["layer" + sem[5]] += 1
            if sem.endswith(".conv1"):
                counts["layer" + sem[5]] += 0  # conv2 counted on the same block
    # Validate the expected architecture.
    if counts["layer1"] != 6 or counts["layer2"] != 9 or counts["layer3"] != 13:
        raise ValueError(f"unexpected UVDoc block conv counts: {counts}")
    if [counts[f"bridge{k}"] for k in range(1, 7)] != [1, 1, 1, 3, 3, 3]:
        raise ValueError(f"unexpected bridge conv counts: {counts}")
    for name in ("head.0", "head.1", "bridge_concat", "out.0", "out.3"):
        if name + ".weight" not in tensors:
            raise ValueError(f"missing conv {name}")

    # PRelu slope (single scalar, ONNX shape [1,1,1]).
    prelu = None
    for node in nodes:
        if node.op_type == "PRelu":
            prelu = np.asarray(wp[node.input[1]], dtype=np.float32)
    if prelu is None or prelu.size != 1:
        raise ValueError("expected one scalar PRelu slope")
    tensors["out.prelu"] = f32(prelu.reshape(1))

    # Sanity check the conv shapes against the derived topology.
    expected = {
        "head.0.weight": (32, 3, 5, 5), "head.1.weight": (32, 32, 5, 5),
        "layer2.downsample.weight": (64, 32, 5, 5), "layer2.0.conv1.weight": (64, 32, 5, 5),
        "layer3.downsample.weight": (128, 64, 5, 5), "layer3.0.conv1.weight": (128, 64, 5, 5),
        "bridge_concat.weight": (128, 768, 1, 1), "out.0.weight": (32, 128, 5, 5),
        "out.3.weight": (2, 32, 5, 5),
    }
    for name, shape in expected.items():
        flat = (shape[0], shape[1] * shape[2] * shape[3])
        if tuple(tensors[name].shape) != flat:
            raise ValueError(f"{name} shape {tensors[name].shape} != {flat}")
    return tensors


def write_gguf(output, tensors, meta, fp16):
    import gguf

    writer = gguf.GGUFWriter(str(output), arch=ARCH)
    writer.add_string("general.name", meta.get("name", "heocr-flatten-uvdoc-v1.0"))
    writer.add_string("general.license", "MIT")
    writer.add_string("general.source", meta.get("source", "HeOCR/heocr-flatten-uvdoc"))
    writer.add_string("general.source_onnx", meta.get("onnx_file", "heocr-flatten-uvdoc-v1.0.onnx"))
    if meta.get("source_revision"):
        writer.add_string("general.source_revision", meta["source_revision"])
    if meta.get("source_sha256"):
        writer.add_string("general.source_onnx_sha256", meta["source_sha256"])
    writer.add_string("general.upstream", "https://github.com/tanguymagne/UVDoc @ 4c9b82b537057aff2526e6dd118a847cdd072e82")
    writer.add_uint32("uvdoc.format_version", FORMAT_VERSION)
    writer.add_string("uvdoc.version", meta.get("version", "1.0"))
    writer.add_uint32("uvdoc.input_width", INPUT_W)
    writer.add_uint32("uvdoc.input_height", INPUT_H)
    writer.add_uint32("uvdoc.grid_rows", GRID_H)
    writer.add_uint32("uvdoc.grid_cols", GRID_W)
    writer.add_uint32("uvdoc.around_rows", AROUND_ROWS)
    writer.add_uint32("uvdoc.around_cols", AROUND_COLS)
    writer.add_uint32("uvdoc.edge_steps", EDGE_STEPS)
    writer.add_float32("uvdoc.bent_deg", BENT_DEG)
    writer.add_float32("uvdoc.spread_deg", SPREAD_DEG)
    writer.add_float32("uvdoc.surer", SURER)
    writer.add_string("uvdoc.weight_storage", "int8-per-output-channel-dequantized")
    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        keep_f32 = name.endswith(".bias") or name == "out.prelu"
        if fp16 and not keep_f32 and arr.ndim >= 2 and arr.size >= 256:
            arr = arr.astype(np.float16)
            dtype = gguf.GGMLQuantizationType.F16
        writer.add_tensor(name, arr, raw_dtype=dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return sum(t.size for t in tensors.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="heocr-flatten-uvdoc-v1.0.onnx")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D conv weights as F16 (biases/PRelu stay F32)")
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--source", default="HeOCR/heocr-flatten-uvdoc")
    ap.add_argument("--source-revision", default="")
    ap.add_argument("--name", default="heocr-flatten-uvdoc-v1.0")
    ap.add_argument("--meta-json", help="Write a JSON metadata summary")
    args = ap.parse_args()

    onnx_bytes = Path(args.onnx).read_bytes()
    src_sha = hashlib.sha256(onnx_bytes).hexdigest()
    model, wp = onnx_weights(args.onnx)
    tensors = build_tensors(wp, model)
    meta = {
        "name": args.name,
        "version": args.version,
        "source": args.source,
        "source_revision": args.source_revision,
        "onnx_file": Path(args.onnx).name,
        "source_sha256": src_sha,
    }
    params = write_gguf(args.output, tensors, meta, args.fp16)
    out_sha = hashlib.sha256(Path(args.output).read_bytes()).hexdigest()
    summary = dict(meta, params=int(params), tensors=len(tensors), output_sha256=out_sha,
                   fp16=bool(args.fp16), input=[1, 3, INPUT_H, INPUT_W], grid=[1, 2, GRID_H, GRID_W],
                   activation_quant="none")
    print(json.dumps(summary, indent=1))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
