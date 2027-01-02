#!/usr/bin/env python3
"""Convert HeOCR scan-table detector v1.3 to GGUF (page-level table boxes + link head).

Upstream: HeOCR/heocr-scan-table-detector (Apache-2.0), ONNX file
heocr-scan-table-detector-v1.3.onnx (257,585 bytes, sha256
18c081c0cfd0834b3e9a709f0eccd6e722bb6626fa74e1ea569b4a9b2e16dfaa), the same
bytes that ship in the heocr wheel as ``heocr/models_data/scan_tables.onnx``.

Graph (ONNX Runtime verification):
  page_ink float32 [pages, 1, 512, 384]  grey ink (255 - gray) / 255 on a white
      384 x 512 letterbox canvas
  -> nine 3x3 convs with ReLU: 1->16 s2, 16->24 s2, 24->32 s2, 32->48 s2,
     48->64 s1, 64->64 d2, 64->80 d3, 80->80 d4, 80->64 1x1
  -> center head 1x1 64->1 -> center_logits [pages, 1, 32, 24]
  -> distance head 1x1 64->4 -> Sigmoid -> box_ltrb [pages, 4, 32, 24]
  pair_features float32 [pairs, 68]
  -> Quantize/Dequant -> MatMul [68,240] + bias 240 -> ReLU
  -> Quantize/Dequant -> MatMul [240,1] + bias 1 -> continuation_logit [pairs, 1]

The published ONNX file is statically int8 quantized: conv/MatMul weights and
biases are stored as int8/int32 with per-output-channel scale and zero point,
and activations are QuantizeLinear/DequantizeLinear rounded around every layer.
The converter reconstructs the exact float weights ``(q - zp) * scale`` and
transposes the MatMul weights to ggml layout ([in,out] -> [out,in]).  The native
runtime computes the dequantized-weight float graph; the reference dumper emits
both the float-rewritten ONNX graph (port-correctness gate) and the published
int8 graph (deployment parity).

Usage:
  python3 models/convert-heocr-table-det-to-gguf.py \
      --onnx heocr-scan-table-detector-v1.3.onnx \
      --output heocr-table-det-v1.3-f16.gguf --fp16 \
      --source HeOCR/heocr-scan-table-detector \
      --source-revision cb91b9437bc4bde535e12232f04a9e10fe76c93b
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARCH = "heocr_table_det"
FORMAT_VERSION = 1

PAGE_W, PAGE_H = 384, 512
STRIDE = 16
GRID_H, GRID_W = PAGE_H // STRIDE, PAGE_W // STRIDE  # 32, 24
LINK_DIM = 68

# page_features convs in execution order: (kernel, stride, dilation, pad, out_ch)
PAGE_CONVS = [
    (3, 2, 1, 1, 16),
    (3, 2, 1, 1, 24),
    (3, 2, 1, 1, 32),
    (3, 2, 1, 1, 48),
    (3, 1, 1, 1, 64),
    (3, 1, 2, 2, 64),
    (3, 1, 3, 3, 80),
    (3, 1, 4, 4, 80),
    (1, 1, 1, 0, 64),
]


def onnx_weights(onnx_path):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path, load_external_data=False)
    wp = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    return model, wp


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def transposed(a):
    """ONNX MatMul weight [in, out] -> ggml layout [out, in] (C order)."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32).T)


def dequant_axis(q, scale, zp, axis, what):
    """Exact ONNX DequantizeLinear: (q - zp) * scale along ``axis``."""
    q = np.asarray(q)
    scale = np.asarray(scale, dtype=np.float32)
    zp = np.asarray(zp, dtype=np.float32)
    if scale.size == 1:
        return ((q.astype(np.float32) - float(zp.reshape(-1)[0])) * float(scale.reshape(-1)[0])).astype(np.float32)
    if q.ndim == 2 and axis == 1:
        if scale.shape[0] != q.shape[1] or zp.shape[0] != q.shape[1]:
            raise ValueError(f"unsupported axis-1 DequantizeLinear layout for {what}: q {q.shape} s {scale.shape}")
        return ((q.astype(np.float32) - zp.reshape(1, -1)) * scale.reshape(1, -1)).astype(np.float32)
    if scale.shape[0] != q.shape[0]:
        raise ValueError(f"unsupported DequantizeLinear layout for {what}: q {q.shape} s {scale.shape}")
    return ((q.astype(np.float32) - zp.reshape(-1, *[1] * (q.ndim - 1))) *
            scale.reshape(-1, *[1] * (q.ndim - 1))).astype(np.float32)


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


def build_tensors(wp, model):
    nodes = list(model.graph.node)
    producers = {}
    for node in nodes:
        for out in node.output:
            producers[out] = node

    def dequant_operand(name, what):
        """Resolve `name` to a float array, following DequantizeLinear nodes."""
        if name in wp and wp[name].dtype in (np.int8, np.int32, np.uint8):
            # Raw quantized initializer (link head v13_Wq/v13_Vq): resolve its
            # _s/_z companions (per-output-channel axis=1 for MatMul weights).
            base = name[:-2] if name.endswith("_q") else name
            if base + "_s" in wp:
                q = np.asarray(wp[name])
                scale = np.asarray(wp[base + "_s"], dtype=np.float32)
                zp = np.asarray(wp[base + "_z"])
                axis = 1 if (q.ndim == 2 and scale.size == q.shape[1]) else 0
                return dequant_axis(q, scale, zp, axis, what)
        if name in wp:
            return np.asarray(wp[name], dtype=np.float32)
        node = producers.get(name)
        if node is None or node.op_type != "DequantizeLinear":
            raise KeyError(f"cannot resolve {what} {name!r} ({node.op_type if node else 'missing'})")
        q = np.asarray(wp[node.input[0]]) if node.input[0] in wp else None
        if q is None:
            raise KeyError(f"cannot resolve quantized input for {what} {name!r}")
        scale = np.asarray(wp[node.input[1]], dtype=np.float32)
        zp = np.asarray(wp[node.input[2]]) if len(node.input) > 2 else np.int8(0)
        axis = attr(node, "axis", 1)
        base = node.input[0]
        if base.endswith("_quantized"):
            base = base[: -len("_quantized")]
        # Prefer the producer names for clearer errors (scale/zero_point of the Conv_X pair).
        if base + "_scale" in wp:
            scale = np.asarray(wp[base + "_scale"], dtype=np.float32)
        if base + "_zero_point" in wp:
            zp = np.asarray(wp[base + "_zero_point"])
        return dequant_axis(q, scale, zp, axis, what)

    tensors = {}
    info = {}

    # --- page feature convs in topological order ---------------------------
    page_conv_nodes = []
    for node in nodes:
        if node.op_type != "Conv":
            continue
        if node.name.startswith("/page_features/"):
            page_conv_nodes.append(node)
    if len(page_conv_nodes) != len(PAGE_CONVS):
        raise ValueError(f"expected {len(PAGE_CONVS)} page convs, found {len(page_conv_nodes)}")
    for i, node in enumerate(page_conv_nodes):
        w = dequant_operand(node.input[1], f"page conv {i} weight")
        b = dequant_operand(node.input[2], f"page conv {i} bias")
        k, s, d, p, oc = PAGE_CONVS[i]
        if w.ndim != 4 or w.shape[0] != oc or w.shape[2:] != (k, k):
            raise ValueError(f"page conv {i} unexpected weight shape {w.shape} (expected {oc},{k},{k})")
        if attr(node, "kernel_shape") != [k, k] or attr(node, "strides") != [s, s] or \
                attr(node, "dilations", [1, 1]) != [d, d] or attr(node, "pads") != [p, p, p, p] or \
                attr(node, "group", 1) != 1:
            raise ValueError(f"page conv {i} attributes do not match the expected topology")
        tensors[f"page.{i}.weight"] = f32(w.reshape(w.shape[0], -1))
        tensors[f"page.{i}.bias"] = f32(b)
    info["page_channels"] = [16, 24, 32, 48, 64, 64, 80, 80, 64]

    # --- heads -------------------------------------------------------------
    centers = [n for n in nodes if n.op_type == "Conv" and n.name == "/centers/Conv"]
    distances = [n for n in nodes if n.op_type == "Conv" and n.name == "/distances/Conv"]
    if len(centers) != 1 or len(distances) != 1:
        raise ValueError("expected /centers/Conv and /distances/Conv")
    cw = dequant_operand(centers[0].input[1], "centers weight")
    cb = dequant_operand(centers[0].input[2], "centers bias")
    dw = dequant_operand(distances[0].input[1], "distances weight")
    db = dequant_operand(distances[0].input[2], "distances bias")
    if cw.shape != (1, 64, 1, 1) or cb.shape != (1,):
        raise ValueError(f"unexpected centers head shapes {cw.shape} {cb.shape}")
    if dw.shape != (4, 64, 1, 1) or db.shape != (4,):
        raise ValueError(f"unexpected distances head shapes {dw.shape} {db.shape}")
    tensors["centers.weight"] = f32(cw.reshape(1, -1))
    tensors["centers.bias"] = f32(cb)
    tensors["distances.weight"] = f32(dw.reshape(4, -1))
    tensors["distances.bias"] = f32(db)

    # --- link head ---------------------------------------------------------
    def find_matmul(name):
        for n in nodes:
            if n.op_type == "MatMul" and n.name == name:
                return n
        raise KeyError(name)

    mm1 = find_matmul("v13_affine")
    mm2 = find_matmul("v13_project")
    w1 = dequant_operand(mm1.input[1], "link w1")
    b1 = np.asarray(wp["v13_b"], dtype=np.float32)
    v1 = dequant_operand(mm2.input[1], "link v1")
    c1 = np.asarray(wp["v13_c"], dtype=np.float32)
    if w1.shape != (LINK_DIM, 240) or b1.shape != (240,):
        raise ValueError(f"unexpected link first layer shapes {w1.shape} {b1.shape}")
    if v1.shape != (240, 1) or c1.shape != (1,):
        raise ValueError(f"unexpected link second layer shapes {v1.shape} {c1.shape}")
    # ggml mul_mat weight layout is [in, out] in numpy shape ([out, in] C order).
    tensors["link.w1"] = transposed(w1)   # [240, 68] -> ggml ne [68, 240]
    tensors["link.b1"] = f32(b1)
    tensors["link.w2"] = transposed(v1)   # [1, 240] -> ggml ne [240, 1]
    tensors["link.b2"] = f32(c1)
    info["link_dim"] = LINK_DIM
    info["link_hidden"] = 240

    # Record the published activation-quantization scales so the deployment
    # reference can be recognised (the runtime computes the float graph).
    quant_scales = []
    for node in nodes:
        if node.op_type == "QuantizeLinear" and node.input[1] in wp:
            s = wp[node.input[1]]
            quant_scales.append(float(np.asarray(s).reshape(-1)[0]))
    info["activation_quant"] = "int8"
    info["quant_scale_count"] = len(quant_scales)
    return tensors, info


def write_gguf(output, tensors, meta, info, fp16):
    import gguf

    writer = gguf.GGUFWriter(str(output), arch=ARCH)
    writer.add_string("general.name", meta.get("name", "heocr-scan-table-detector-v1.3"))
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", meta.get("source", "HeOCR/heocr-scan-table-detector"))
    writer.add_string("general.source_onnx", meta.get("onnx_file", "heocr-scan-table-detector-v1.3.onnx"))
    if meta.get("source_revision"):
        writer.add_string("general.source_revision", meta["source_revision"])
    if meta.get("source_sha256"):
        writer.add_string("general.source_onnx_sha256", meta["source_sha256"])
    writer.add_uint32("heocr_table_det.format_version", FORMAT_VERSION)
    writer.add_string("heocr_table_det.version", meta.get("version", "1.3"))
    writer.add_uint32("heocr_table_det.page_width", PAGE_W)
    writer.add_uint32("heocr_table_det.page_height", PAGE_H)
    writer.add_uint32("heocr_table_det.stride", STRIDE)
    writer.add_uint32("heocr_table_det.grid_rows", GRID_H)
    writer.add_uint32("heocr_table_det.grid_cols", GRID_W)
    writer.add_uint32("heocr_table_det.link_dim", info["link_dim"])
    writer.add_uint32("heocr_table_det.link_hidden", info["link_hidden"])
    writer.add_array("heocr_table_det.page_channels", [int(c) for c in info["page_channels"]])
    writer.add_string("heocr_table_det.activation_quant", info["activation_quant"])
    writer.add_uint32("heocr_table_det.quant_scale_count", info["quant_scale_count"])
    # Upstream decode constants (heocr.pdf.scantables / scanlinks).
    writer.add_float32("heocr_table_det.score_threshold", 0.25)
    writer.add_float32("heocr_table_det.nms_iou", 0.45)
    writer.add_uint32("heocr_table_det.max_tables", 12)
    writer.add_float32("heocr_table_det.min_box_width", 0.05)
    writer.add_float32("heocr_table_det.min_box_height", 0.03)
    writer.add_float32("heocr_table_det.link_logit_cut", 4.401722192764282)
    writer.add_float32("heocr_table_det.link_veto", -12.0)
    writer.add_float32("heocr_table_det.foot_share", 0.72)
    writer.add_float32("heocr_table_det.head_share", 0.28)

    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        if fp16 and arr.ndim >= 2 and arr.size >= 256:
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
    ap.add_argument("--onnx", required=True, help="heocr-scan-table-detector-v1.3.onnx")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D tensors as F16")
    ap.add_argument("--version", default="1.3")
    ap.add_argument("--source", default="HeOCR/heocr-scan-table-detector")
    ap.add_argument("--source-revision", default="")
    ap.add_argument("--name", default="heocr-scan-table-detector-v1.3")
    ap.add_argument("--meta-json", help="Write a JSON metadata summary")
    args = ap.parse_args()

    onnx_bytes = Path(args.onnx).read_bytes()
    src_sha = hashlib.sha256(onnx_bytes).hexdigest()
    model, wp = onnx_weights(args.onnx)
    tensors, info = build_tensors(wp, model)
    meta = {
        "name": args.name,
        "version": args.version,
        "source": args.source,
        "source_revision": args.source_revision,
        "onnx_file": Path(args.onnx).name,
        "source_sha256": src_sha,
    }
    params = write_gguf(args.output, tensors, meta, info, args.fp16)
    out_sha = hashlib.sha256(Path(args.output).read_bytes()).hexdigest()
    summary = dict(meta, params=int(params), tensors=len(tensors),
                   output_sha256=out_sha, fp16=bool(args.fp16), **info)
    print(json.dumps(summary, indent=1))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
