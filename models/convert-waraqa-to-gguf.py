#!/usr/bin/env python3
"""Convert the Waraqa v1 Arabic line recognizer ONNX model to GGUF.

Waraqa (ieasybooks-org/waraqa, Apache-2.0) is an 11.78M-parameter Arabic
printed-line CTC recognizer: a 3x3 convolutional stem (width downsampled 4x,
height 64 -> 8), a 384-wide projection, a depthwise 9-tap positional
convolution, six 384-wide / 6-head transformer encoder layers with exact GELU
and an output head over 224 CTC classes (class 0 = blank).  The ONNX graph
stores most dense/convolution weights as F16 and casts them to F32 at graph
entry; this converter dequantizes those casts, folds the single eval-mode
BatchNorm into the preceding convolution, transposes ONNX MatMul weights to
ggml's [in, out] layout, and writes every tensor as F32 (or F16 with
``--fp16``, keeping 1-D biases/norms F32).

The alphabet JSON, line_height and max_width from the ONNX metadata are kept
verbatim in GGUF metadata (``waraqa.alphabet``, ``waraqa.line_height``,
``waraqa.max_width``) so the runtime reproduces upstream preprocessing and
greedy CTC decoding exactly.

Usage:
  python models/convert-waraqa-to-gguf.py --onnx v1.onnx \
      --output waraqa-v1-f32.gguf --fp16
  python models/convert-waraqa-to-gguf.py --onnx v1.onnx \
      --output waraqa-v1-f32.gguf --parity-image line.png --crispembed build/crispembed
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

# Fixed architecture of the Waraqa v1 graph (verified from the ONNX nodes).
STEM_CHANNELS = (32, 64, 96, 128)  # conv0 -> conv1 -> conv2 -> conv3 (after BN)
HEAD_DIM_FALLBACK = 64
PAD_RIGHT = 16  # upstream PAD_RIGHT (blank columns after each line)


def onnx_weights(onnx_path):
    """Return {name: np.float32 array} for every initializer with >4 elements."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    wp = {}
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        wp[init.name] = arr
    return model, wp


def meta_dict(model):
    out = {}
    for prop in model.metadata_props:
        out[prop.key] = prop.value
    return out


def as_f32(a):
    return np.ascontiguousarray(a.astype(np.float32))


def transposed(a):
    """ONNX MatMul weight [in, out] -> ggml layout (out, in) C-order."""
    return np.ascontiguousarray(a.astype(np.float32).T)


def head_dim_from_model(model, hidden):
    from onnx import shape_inference

    # value_info is often stripped; infer shapes to read the attention reshape
    # [s76, heads*batch, head_dim] written by node "view_2".
    try:
        inf = shape_inference.infer_shapes(model)
        for vi in list(inf.graph.value_info) + list(inf.graph.output):
            if vi.name == "view_2":
                dims = vi.type.tensor_type.shape.dim
                last = dims[-1].dim_value
                if last:
                    return int(last)
    except Exception:
        pass
    return HEAD_DIM_FALLBACK


def build_tensors(wp, model):
    """Map ONNX initializers to semantic GGUF tensor names and layouts."""
    tensors = {}

    def put(name, arr):
        tensors[name] = as_f32(arr)

    def bn_fold(w_name, bn_prefix):
        w = wp[w_name].astype(np.float32)
        gamma = wp[bn_prefix + ".weight"].astype(np.float32)
        beta = wp[bn_prefix + ".bias"].astype(np.float32)
        mean = wp[bn_prefix + ".running_mean"].astype(np.float32)
        var = wp[bn_prefix + ".running_var"].astype(np.float32)
        eps = 1e-5  # training_mode=0, epsilon attr on the BatchNormalization node
        scale = gamma / np.sqrt(var + eps)
        w = w * scale[:, None, None, None]
        b = beta - mean * scale
        return w, b

    # --- convolutional stem -------------------------------------------------
    put("stem.0.weight", wp["stem.0.weight"])
    put("stem.0.bias", wp["stem.0.weight_bias"])
    put("stem.1.weight", wp["stem.3.weight_fp16"])
    put("stem.1.bias", wp["stem.3.weight_bias"])
    put("stem.2.weight", wp["stem.6.weight_fp16"])
    put("stem.2.bias", wp["stem.6.weight_bias"])
    put("stem.3.a.weight", wp["stem.9.a.0.weight_fp16"])
    put("stem.3.a.bias", wp["stem.9.a.0.weight_bias"])
    put("stem.3.b.weight", wp["stem.9.a.3.weight_fp16"])
    put("stem.3.b.bias", wp["stem.9.a.3.weight_bias"])
    w10, b10 = bn_fold("stem.10.weight_fp16", "stem.11")
    put("stem.4.weight", w10)
    put("stem.4.bias", b10)
    put("stem.5.a.weight", wp["stem.13.a.0.weight_fp16"])
    put("stem.5.a.bias", wp["stem.13.a.0.weight_bias"])
    put("stem.5.b.weight", wp["stem.13.a.3.weight_fp16"])
    put("stem.5.b.bias", wp["stem.13.a.3.weight_bias"])

    # --- projection and positional depthwise convolution --------------------
    hidden = int(wp["proj.bias"].shape[0])
    proj_in = int(wp["val_156_fp16"].shape[0])
    put("proj.weight", transposed(wp["val_156_fp16"]))
    put("proj.bias", wp["proj.bias"])
    posw = wp["pos.weight"].astype(np.float32).reshape(hidden, 9)
    for k in range(9):
        put(f"pos.weight.{k}", posw[:, k])
    put("pos.bias", wp["pos.bias"])

    # --- encoder layers -----------------------------------------------------
    layers = 0
    while f"enc.layers.{layers}.norm1.weight" in wp:
        layers += 1
    ffn = int(wp["enc.layers.0.linear1.bias"].shape[0])
    # The anonymous fp16 initializers are named val_<id>_fp16; recover their
    # per-layer role from their shapes and keep the ONNX node order (ascending
    # id), which matches layer order 0..layers-1.
    def val_ids(pred):
        found = []
        for name, arr in wp.items():
            if not name.startswith("val_") or not name.endswith("_fp16"):
                continue
            if pred(arr.shape):
                found.append((int(name.split("_")[1]), name))
        return [n for _, n in sorted(found)]

    in_proj_names = val_ids(lambda s: len(s) == 2 and s[0] == hidden and s[1] == 3 * hidden)
    up_names = val_ids(lambda s: len(s) == 2 and s[0] == hidden and s[1] == ffn)
    down_names = val_ids(lambda s: len(s) == 2 and s[0] == ffn and s[1] == hidden)
    head_names = val_ids(lambda s: len(s) == 2 and s[0] == hidden and s[1] not in (3 * hidden, ffn, hidden))
    if len(in_proj_names) != layers or len(up_names) != layers or len(down_names) != layers or len(head_names) != 1:
        raise ValueError(
            f"unexpected anonymous weight inventory: in_proj={len(in_proj_names)} up={len(up_names)} "
            f"down={len(down_names)} head={len(head_names)} layers={layers}"
        )
    for i in range(layers):
        p = f"enc.layers.{i}."
        g = f"enc.blk.{i}."
        put(g + "norm1.weight", wp[p + "norm1.weight"])
        put(g + "norm1.bias", wp[p + "norm1.bias"])
        put(g + "attn.qkv.weight", transposed(wp[in_proj_names[i]]))
        put(g + "attn.qkv.bias", wp[p + "self_attn.in_proj_bias"])
        put(g + "attn.out.weight", wp[p + "self_attn.out_proj.weight_fp16"])
        put(g + "attn.out.bias", wp[p + "self_attn.out_proj.bias"])
        put(g + "norm2.weight", wp[p + "norm2.weight"])
        put(g + "norm2.bias", wp[p + "norm2.bias"])
        put(g + "ffn.up.weight", transposed(wp[up_names[i]]))
        put(g + "ffn.up.bias", wp[p + "linear1.bias"])
        put(g + "ffn.down.weight", transposed(wp[down_names[i]]))
        put(g + "ffn.down.bias", wp[p + "linear2.bias"])
    put("enc.norm.weight", wp["norm.weight"])
    put("enc.norm.bias", wp["norm.bias"])
    put("head.weight", transposed(wp[head_names[0]]))
    put("head.bias", wp["head.bias"])

    num_classes = int(wp["head.bias"].shape[0])
    head_dim = head_dim_from_model(model, hidden)
    if head_dim <= 0 or hidden % head_dim != 0:
        head_dim = HEAD_DIM_FALLBACK
    info = {
        "hidden": hidden,
        "proj_in": proj_in,
        "ffn": ffn,
        "layers": layers,
        "num_heads": hidden // head_dim,
        "head_dim": head_dim,
        "num_classes": num_classes,
    }
    return tensors, info


def write_gguf(output, tensors, meta, info, fp16):
    import gguf

    alphabet = json.loads(meta["alphabet"])
    classes = info["num_classes"]
    if len(alphabet) + 1 != classes:
        raise ValueError(f"alphabet has {len(alphabet)} entries but model has {classes} classes")

    writer = gguf.GGUFWriter(str(output), arch="waraqa")
    writer.add_string("general.name", "waraqa-v1-arabic-line-ocr")
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", "ieasybooks-org/waraqa")
    writer.add_uint32("waraqa.format_version", 1)
    writer.add_string("waraqa.version", meta.get("version", "unknown"))
    writer.add_uint32("waraqa.line_height", int(meta.get("line_height", 64)))
    writer.add_uint32("waraqa.max_width", int(meta.get("max_width", 2048)))
    writer.add_uint32("waraqa.num_classes", classes)
    writer.add_array("waraqa.alphabet", list(alphabet))
    writer.add_uint32("waraqa.hidden_size", info["hidden"])
    writer.add_uint32("waraqa.proj_in", info["proj_in"])
    writer.add_uint32("waraqa.ffn_size", info["ffn"])
    writer.add_uint32("waraqa.num_layers", info["layers"])
    writer.add_uint32("waraqa.num_heads", info["num_heads"])
    writer.add_uint32("waraqa.stem_channels", len(STEM_CHANNELS))
    for i, c in enumerate(STEM_CHANNELS):
        writer.add_uint32(f"waraqa.stem.c{i}", int(c))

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
    total = sum(t.size for t in tensors.values())
    return total


# ---------------------------------------------------------------------------
# Reference preprocessing / decoding (mirrors waraqa/src/waraqa/ocr.py)
# ---------------------------------------------------------------------------
def _scale_to_height(gray, line_height=64, max_width=2048):
    import cv2

    h, w = gray.shape
    new_width = max(8, min(max_width, round(w * line_height / h)))
    interp = cv2.INTER_CUBIC if h < line_height else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_width, line_height), interpolation=interp)
    return 1.0 - resized.astype(np.float32) / 255.0


def _to_gray(image):
    from PIL import Image

    if isinstance(image, str) or isinstance(image, Path):
        image = Image.open(image)
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, image).convert("L")
    else:
        image = image.convert("L")
    return np.asarray(image)


def reference_onnx(onnx_path, image_path, meta):
    """Run the ONNX reference on the same scaled-line input as the runtime."""
    import onnxruntime as ort

    alpha = json.loads(meta["alphabet"])
    line_h = int(meta.get("line_height", 64))
    max_w = int(meta.get("max_width", 2048))
    gray = _to_gray(image_path)
    scaled = _scale_to_height(gray, line_h, max_w)
    h, w = scaled.shape
    width = ((w + PAD_RIGHT + 3) // 4) * 4
    x = np.zeros((1, 1, h, width), np.float32)
    x[0, 0, :, :w] = scaled
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logprobs, lengths = sess.run(None, {"image": x, "widths": np.array([w], np.int64)})
    steps = int(lengths[0])
    lp = logprobs[0, :steps]
    best = lp.argmax(-1)
    probs = np.exp(lp.max(-1))
    chars, conf = [], []
    prev = 0
    for k, p in zip(best, probs):
        if k != 0 and k != prev:
            chars.append(alpha[k - 1])
            conf.append(float(p))
        elif k != 0:
            conf[-1] = max(conf[-1], float(p))
        prev = k
    visual = "".join(chars).strip()
    return {
        "visual": visual,
        "logical": logical_from_visual(visual).strip(),
        "confidence": float(np.mean(conf)) if conf else 0.0,
        "steps": steps,
        "width": width,
        "scaled_width": w,
        "logprobs": lp,
    }


# Unicode bi-directional classes needed for the upstream visual -> logical
# conversion (waraqa/bidi.py _islands, digits_join=True).
_MIRROR = {
    "(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{",
    "<": ">", ">": "<", "«": "»", "»": "«", "‹": "›", "›": "‹",
}


def _bidi_class(ch):
    o = ord(ch)
    if ch.isascii() and ch.isalpha():
        return "L"
    if "0" <= ch <= "9":
        return "EN"
    if 0x0660 <= o <= 0x0669 or 0x06F0 <= o <= 0x06F9:
        return "AN"
    if (0x0621 <= o <= 0x063F or 0x0641 <= o <= 0x064A or 0x066E <= o <= 0x06D5
            or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF or o == 0x0671):
        return "AL"
    if 0x0610 <= o <= 0x061A or 0x064B <= o <= 0x065F or o == 0x0670 or 0x06D6 <= o <= 0x06ED:
        return "NSM"
    return "ON"


def _has_rtl(s):
    classes = [_bidi_class(c) for c in s]
    if any(c in ("R", "AL") for c in classes):
        return True
    if any(c == "L" for c in classes):
        return False
    return any(c == "AN" for c in classes) or any(c in "،؛؟«»" for c in s)


def _open_brackets(s):
    return sum(s.count(o) - s.count(c) for o, c in ("()", "[]", "{}"))


def logical_from_visual(visual):
    """Mirror of waraqa.bidi.logical_from_visual's first candidate (_islands)."""
    if not _has_rtl(visual):
        return visual
    digits_join = True

    def kind(c):
        b = _bidi_class(c)
        if b == "L" or (digits_join and b in ("EN", "AN")):
            return "ltr"
        if b in ("R", "AL"):
            return "rtl"
        return "digit" if b in ("EN", "AN") else "neutral"

    kinds = [kind(c) for c in visual]
    tokens, i, n = [], 0, len(visual)
    while i < n:
        if kinds[i] in ("ltr", "digit"):
            k, j, last = kinds[i], i, i
            while j < n and kinds[j] != "rtl" and not (kinds[j] in ("ltr", "digit") and kinds[j] != k):
                if kinds[j] == k:
                    last = j
                j += 1
            while last + 1 < n and visual[last + 1] in ")]}" and _open_brackets(visual[i:last + 1]) > 0:
                last += 1
            tokens.append(visual[i:last + 1])
            i = last + 1
        else:
            tokens.append(_MIRROR.get(visual[i], visual[i]))
            i += 1
    return "".join(reversed(tokens))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="Waraqa v1.onnx (or v1-int8.onnx is not supported)")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D tensors as F16 (1-D stays F32)")
    ap.add_argument("--parity-image", help="Run the ONNX reference on this line image and print its decoded text")
    ap.add_argument("--crispembed", help="CrispEmbed CLI binary for end-to-end parity text comparison")
    ap.add_argument("--parity-json", help="Optional path to write parity results as JSON")
    args = ap.parse_args()

    model, wp = onnx_weights(args.onnx)
    meta = meta_dict(model)
    for need in ("alphabet", "line_height", "max_width"):
        if need not in meta:
            raise KeyError(f"ONNX metadata missing '{need}'")
    alphabet = json.loads(meta["alphabet"])
    tensors, info = build_tensors(wp, model)
    total = write_gguf(args.output, tensors, meta, info, args.fp16)
    print(
        f"wrote {args.output}: {len(tensors)} tensors, {total} params, "
        f"{info['layers']} layers, hidden {info['hidden']}, heads {info['num_heads']}, "
        f"{len(alphabet)} alphabet chars, line_height {meta['line_height']}, max_width {meta['max_width']}"
    )

    report = None
    if args.parity_image:
        ref = reference_onnx(args.onnx, args.parity_image, meta)
        report = {
            "onnx_text": ref["logical"],
            "onnx_visual": ref["visual"],
            "onnx_confidence": ref["confidence"],
            "steps": ref["steps"],
            "scaled_width": ref["scaled_width"],
            "input_width": ref["width"],
        }
        print(
            f"onnx-reference: text={ref['logical']!r} visual={ref['visual']!r} "
            f"confidence={ref['confidence']:.7f} steps={ref['steps']} input_width={ref['width']}"
        )
        if args.crispembed:
            cmd = [args.crispembed, "-m", args.output, "--ocr", args.parity_image]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            cr_text = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            report["crispembed_text"] = cr_text
            report["crispembed_rc"] = proc.returncode
            report["crispembed_stderr"] = proc.stderr[-2000:]
            ok = proc.returncode == 0 and cr_text == ref["logical"]
            print(f"crispembed:    text={cr_text!r} rc={proc.returncode} match={ok}")
            if not ok:
                report["match"] = False
                if args.parity_json:
                    Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
                return 1
            report["match"] = True
    if args.parity_json and report is not None:
        Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
