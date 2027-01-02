#!/usr/bin/env python3
"""Dump HeOCR scan-table detector v1.3 ONNX intermediates as a crispembed-diff archive.

Inputs mirror upstream ``heocr.pdf.scantables.page_tensor`` (Pillow L grayscale,
letterbox-resized into 384 x 512 with Pillow bilinear, ink = (255 - gray) / 255)
and a 68-dimensional pair-feature vector for the link head (upstream
``heocr.pdf.scanlinks.LINK_DIM``).

The published ONNX graph is statically int8 quantized: activations are rounded
through QuantizeLinear/DequantizeLinear around every conv and MatMul.  By
default this dumper rewrites those activation pairs away, keeping the exactly
dequantized float weights, so the reference is the dequantized-weight float
graph the native runtime computes (the port-correctness gate).  ``--original``
keeps the published int8 graph (deployment parity).

Stages: input page_ink; page.0..page.8; center_logits; distances; box_ltrb;
link_input; link_affine; link_bias; link_hidden; link_project;
continuation_logit.  Metadata ``heocr_table_det.boxes`` stores the decoded
boxes (JSON) and ``heocr_table_det.link_logits`` the continuation logits.

Usage:
  python3 tools/dump_heocr_table_det_reference.py \
      --onnx heocr-scan-table-detector-v1.3.onnx --image page.png \
      --output table-det-ref.gguf --source HeOCR/heocr-scan-table-detector \
      [--features-json pair.json] [--original]
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx

WIDTH, HEIGHT, STRIDE = 384, 512, 16
GRID_H, GRID_W = HEIGHT // STRIDE, WIDTH // STRIDE  # 32, 24
SCORE, NMS, MOST = 0.25, 0.45, 12
SMALLEST = (0.05, 0.03)
LINK_DIM = 68


def page_tensor(img):
    """Upstream heocr.pdf.scantables.page_tensor."""
    from PIL import Image

    gray = img.convert("L")
    w, h = gray.size
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (WIDTH - nw) // 2, (HEIGHT - nh) // 2
    canvas = np.zeros((1, 1, HEIGHT, WIDTH), dtype=np.float32)
    resized = gray.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas[0, 0, y:y + nh, x:x + nw] = (255 - np.asarray(resized, dtype=np.float32)) / 255
    place = dict(width=w, height=h, new_width=nw, new_height=nh, x=x, y=y)
    return canvas, place


def _iou(a, b):
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def decode_boxes(heat, ltrb, place):
    """Upstream heocr.pdf.scantables.detect decoding on the model outputs."""
    rows, cols = GRID_H, GRID_W
    scores = 1 / (1 + np.exp(-np.clip(heat[0].reshape(rows, cols), -40, 40)))
    padded = np.pad(scores, 1, constant_values=-1)
    peak = scores >= np.maximum.reduce([padded[dy:dy + rows, dx:dx + cols] for dy in range(3) for dx in range(3)])
    ys, xs = np.nonzero(peak & (scores >= SCORE))
    order = np.argsort(-scores[ys, xs], kind="stable")[:128]
    kept = []

    def to_page(box):
        sx, sy = place["width"] / place["new_width"], place["height"] / place["new_height"]
        x0, y0, x1, y1 = ((box[0] * WIDTH - place["x"]) * sx, (box[1] * HEIGHT - place["y"]) * sy,
                          (box[2] * WIDTH - place["x"]) * sx, (box[3] * HEIGHT - place["y"]) * sy)
        return [min(max(x0, 0), place["width"]), min(max(y0, 0), place["height"]),
                min(max(x1, 0), place["width"]), min(max(y1, 0), place["height"])]

    for yy, xx in zip(ys[order], xs[order]):
        cx, cy = (xx + 0.5) / cols, (yy + 0.5) / rows
        left, top, right, bottom = ltrb[0][:, yy, xx]
        box = to_page([cx - left, cy - top, cx + right, cy + bottom])
        if box[2] - box[0] < SMALLEST[0] * place["width"] or box[3] - box[1] < SMALLEST[1] * place["height"]:
            continue
        if all(_iou(box, other) <= NMS for _, other in kept):
            kept.append((float(scores[yy, xx]), box))
            if len(kept) == MOST:
                break
    return [(round(float(s), 6), [round(float(v), 4) for v in b]) for s, b in kept]


def float_graph_model(model):
    """Rewrite the activation QuantizeLinear/DequantizeLinear pairs to float."""
    g = model.graph
    wp = {init.name for init in g.initializer}
    nodes = list(g.node)
    # Activation quantize nodes: input is not an initializer (graph input or computed).
    producers = {}
    for n in nodes:
        for out in n.output:
            producers[out] = n
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    skip = set()
    rename = {}
    for q in nodes:
        if q.op_type != "QuantizeLinear" or q.input[0] in wp:
            continue
        # A DequantizeLinear consumer with the same scale/zero point is the
        # round-trip half of this activation quantization.
        for d in consumers.get(q.output[0], []):
            if d.op_type != "DequantizeLinear":
                continue
            if len(q.input) > 1 and d.input[1:] == q.input[1:]:
                rename[d.output[0]] = q.input[0]
                skip.add(id(q))
                skip.add(id(d))
                break

    def resolve(name):
        seen = 0
        while name in rename and seen < 32:
            name = rename[name]
            seen += 1
        return name

    new_nodes = []
    for n in nodes:
        if id(n) in skip:
            continue
        nn = copy.deepcopy(n)
        for k, i in enumerate(nn.input):
            if i:
                nn.input[k] = resolve(i)
        # Drop dangling input references (e.g. absent optional inputs kept as '').
        new_nodes.append(nn)

    graph = onnx.helper.make_graph(new_nodes, g.name, g.input, g.output, initializer=g.initializer)
    out = onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    out.producer_name = model.producer_name
    # Re-map graph outputs through the rename map.
    for o in out.graph.output:
        o.name = resolve(o.name)
    # Deduplicate outputs (center_logits may resolve to the same tensor name).
    seen = set()
    kept = []
    for o in out.graph.output:
        if o.name not in seen:
            seen.add(o.name)
            kept.append(o)
    del out.graph.output[:]
    out.graph.output.extend(kept)
    onnx.checker.check_model(out)
    return out, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--source", default="HeOCR/heocr-scan-table-detector")
    ap.add_argument("--features-json", help="JSON file with 68 pair features (default deterministic pattern)")
    ap.add_argument("--original", action="store_true", help="keep published int8 graph")
    ap.add_argument("--meta-json")
    args = ap.parse_args()

    import onnx
    from PIL import Image

    model = onnx.load(args.onnx, load_external_data=False)
    resolve = lambda x: x
    if args.original:
        run_model = model
        reference_kind = "onnx-original-int8"
    else:
        run_model, resolve = float_graph_model(model)
        reference_kind = "float-dequantized-weights"
    nodes = list(run_model.graph.node)
    prods = {}
    for n in nodes:
        for out in n.output:
            prods[out] = n
    by_name = {n.name: n for n in nodes}

    stage_names = {}
    # page feature relu outputs: the Relu after each /page_features/page_features.i/conv
    for i in range(9):
        relu = [n for n in nodes if n.op_type == "Relu"
                and f"/page_features/page_features.{i}/" in n.name]
        if len(relu) != 1:
            raise SystemExit(f"expected one relu for page feature {i}")
        stage_names[f"page.{i}"] = relu[0].output[0]
    if args.original:
        stage_names["center_logits"] = "center_logits"
        stage_names["distances"] = "/distances/Conv_output_0_DequantizeLinear_Output"
        stage_names["link_input"] = "v13_pair"
    else:
        stage_names["center_logits"] = resolve("center_logits")
        stage_names["distances"] = "/distances/Conv_output_0"
    stage_names["box_ltrb"] = "box_ltrb"
    stage_names["link_affine"] = "v13_affine"
    stage_names["link_bias"] = "v13_bias"
    stage_names["link_hidden"] = "v13_hidden"
    stage_names["link_project"] = "v13_project"
    stage_names["continuation_logit"] = "continuation_logit"

    known = {out for n in nodes for out in n.output} | {i.name for i in run_model.graph.input}
    missing = {k: v for k, v in stage_names.items() if v not in known}
    if missing:
        raise SystemExit(f"stage tensors not in graph: {missing}")

    inferred = onnx.shape_inference.infer_shapes(run_model)
    value_info = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    existing = {o.name for o in run_model.graph.output}
    for name in stage_names.values():
        if name in existing:
            continue
        if name not in value_info:
            raise SystemExit(f"shape inference has no type for {name}")
        run_model.graph.output.append(onnx.helper.make_value_info(name, value_info[name].type))

    img = Image.open(args.image)
    ink, place = page_tensor(img)
    features = np.zeros((2, LINK_DIM), dtype=np.float32)
    if args.features_json:
        vec = np.asarray(json.loads(Path(args.features_json).read_text()), dtype=np.float32).reshape(-1)
        if vec.size != LINK_DIM:
            raise SystemExit(f"features must have {LINK_DIM} values")
        features[1] = np.clip(vec, -1, 1)
    else:
        features[1] = np.linspace(-1.0, 1.0, LINK_DIM, dtype=np.float32)

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    if not args.original:
        # ORT_ENABLE_ALL fuses DequantizeLinear+MatMul into a quantized integer
        # kernel whose accumulation differs from the float MatMul by ~7e-3.
        # The port-correctness reference must be the exact float graph.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(run_model.SerializeToString(), sess_options=options,
                                providers=["CPUExecutionProvider"])
    wanted = list(stage_names.values())
    results = sess.run(wanted, {"page_ink": np.ascontiguousarray(ink),
                                "pair_features": np.ascontiguousarray(features)})
    tensors = dict(zip(stage_names.keys(), results))
    if args.original:
        tensors["link_input"] = np.asarray(tensors.get("link_input", features), dtype=np.float32)
    else:
        tensors["link_input"] = features

    heat = np.asarray(tensors["center_logits"], dtype=np.float32)
    ltrb = np.asarray(tensors["box_ltrb"], dtype=np.float32)
    boxes = decode_boxes(heat, ltrb, place)
    logits = np.asarray(tensors["continuation_logit"], dtype=np.float32).reshape(-1)

    # Upstream heocr.pdf.scantables.available() pins this sha256.
    raw = Path(args.onnx).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()

    import gguf

    writer = gguf.GGUFWriter(args.output, arch="heocr_table_det-reference")
    writer.add_string("general.source", args.source)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("heocr_table_det.reference", reference_kind)
    writer.add_string("heocr_table_det.model_onnx_sha256", sha)
    writer.add_string("heocr_table_det.boxes", json.dumps(boxes))
    writer.add_string("heocr_table_det.link_logits", json.dumps([float(v) for v in logits]))
    writer.add_uint32("heocr_table_det.page_width", WIDTH)
    writer.add_uint32("heocr_table_det.page_height", HEIGHT)
    writer.add_uint32("heocr_table_det.grid_rows", GRID_H)
    writer.add_uint32("heocr_table_det.grid_cols", GRID_W)
    writer.add_uint32("heocr_table_det.pairs", 2)
    writer.add_uint32("heocr_table_det.image_width", img.width)
    writer.add_uint32("heocr_table_det.image_height", img.height)
    writer.add_string("heocr_table_det.place", json.dumps(place))
    writer.add_tensor("input_page_ink", np.ascontiguousarray(ink[0, 0], dtype=np.float32),
                      raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.add_tensor("pair_features", np.ascontiguousarray(features, dtype=np.float32),
                      raw_dtype=gguf.GGMLQuantizationType.F32)
    for key, arr in tensors.items():
        writer.add_tensor(key, np.ascontiguousarray(np.asarray(arr, dtype=np.float32)),
                          raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    summary = {
        "output": args.output, "onnx": args.onnx, "image": args.image, "reference": reference_kind,
        "boxes": boxes, "link_logits": [float(v) for v in logits], "place": place,
        "stages": len(tensors) + 2, "bytes": Path(args.output).stat().st_size,
    }
    print(json.dumps(summary))
    if args.meta_json:
        Path(args.meta_json).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
