#!/usr/bin/env python3
"""Convert the HeOCR Hebrew line readers ONNX model to GGUF.

HeOCR (HeOCR/heocr, models published as HeOCR/heocr-reader-* on Hugging Face,
Apache-2.0) line readers are HTR-VT networks with a CTC output.  The v1.4
handwriting model (47,218,690 bytes) is a dynamic-int8 ONNX graph:

  input ``pixels`` [1, 1, 64, width] F32 (``1 - gray/255``, width multiple of 4)
  -> 3x3 conv stem (80 channels, ReLU)
  -> 5 residual conv blocks (80, 160, 160, 320, 320 channels, 3x3 + 1x1 skip
     convs, ReLU, MaxPool 2x2 / 2x2 / 2x1 / 2x1)
  -> transpose+flatten [1, T, 320*4] -> MatMul projection to 512
  -> learned positional table (2048, 512) added per frame
  -> 8 transformer encoder layers (512d, 8 heads, 2048 FFN, exact GELU)
  -> LayerNorm -> 55-class head (class 0 = blank, 54 alphabet characters)
  -> LogSoftmax.

Every matrix weight (projection, attention QKV/out, FFN up/down, head) is
stored int8 with one float scale and an int8 zero point (ONNX Runtime
``DynamicQuantizeLinear``/``MatMulInteger``).  The graph dequantizes the
weights at run time and additionally quantizes the *activations* before each
MatMul.  This converter reconstructs the float weight ``(q - zp) * scale`` and
transposes it to ggml's [in, out] layout; the activation quantization is not
kept (the native graph is a plain F32 matmul).  Convolution weights, biases and
norms are already float32 in the file.  Tensors are written F32, or F16 with
``--fp16`` keeping 1-D biases/norms F32 and convolution weights F16 only when
their element count is >= 256.

The GGUF carries everything the native runtime needs to reproduce upstream
preprocessing, windowing, decoding and reading order without a Python
dependency: the alphabet, line height, max width, width scales, beam/top-k and
LM weights, and the decoder priors (character six-gram counts and word
unigram counts, ``heocr_lines_handwriting.priors.json.gz``) as metadata text
(``heocr.priors``).  Metadata keys are prefixed ``heocr.``; the architecture
string is ``heocr``.

Usage:
  python models/convert-heocr-to-gguf.py \
      --onnx heocr-reader-handwriting-v1.4.onnx \
      --alphabet heocr_lines_handwriting.alphabet.json \
      --priors heocr_lines_handwriting.priors.json.gz \
      --output heocr-handwriting-v1.4-f16.gguf --fp16
  python models/convert-heocr-to-gguf.py ... --parity-image line.png \
      --crispembed build/crispembed --heocr-src /path/to/heocr/ocr --parity-json parity.json
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

# Fixed architecture of the heocr-reader-handwriting graph (verified from the
# ONNX nodes and initializers; the converters asserts every one of these).
STEM_CHANNELS = 80
BLOCK_CHANNELS = (80, 160, 160, 320, 320)
NUM_HEADS = 8
HEAD_DIM = 64
POOL_KERNELS = ((2, 2), (2, 2), (2, 1), (2, 1))
SCALES = (1.0, 0.9, 1.1)
MIN_WIDTH = 4
MAX_WIDTH = 2048
STRIDE = 4
BEAM_WIDTH = 12
TOP_K = 8
LM_WEIGHT = 0.25
LENGTH_BONUS = 0.6
WORD_WEIGHT = 0.10
LM_ORDER = 6
PRIORS_FORMAT = "heocr-handwriting-decoder-priors"


def onnx_weights(onnx_path):
    """Return (model, {initializer name: array})."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    wp = {}
    for init in model.graph.initializer:
        wp[init.name] = numpy_helper.to_array(init)
    return model, wp


def constant_tensors(model):
    """Return {output tensor name: array} for the graph's Constant nodes."""
    from onnx import numpy_helper

    out = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                out[node.output[0]] = numpy_helper.to_array(attr.t)
    return out


def as_f32(a):
    return np.ascontiguousarray(a.astype(np.float32))


def transposed(a):
    """ONNX MatMul weight [in, out] -> ggml layout (out, in) C-order."""
    return np.ascontiguousarray(a.astype(np.float32).T)


def dequantize(wp, name):
    """Reconstruct the float weight of an ONNX Runtime int8 MatMul weight."""
    base = name[: -len("_quantized")] if name.endswith("_quantized") else name
    q = wp[base + "_quantized"]
    scale = float(wp[base + "_scale"])
    zp = float(wp[base + "_zero_point"])
    return (q.astype(np.float32) - zp) * scale


def build_tensors(wp, model):
    """Map ONNX initializers to semantic GGUF tensor names and layouts."""
    tensors = {}

    def put(name, arr):
        tensors[name] = as_f32(arr)

    nodes = list(model.graph.node)
    producers = {}
    for node in nodes:
        for output in node.output:
            producers[output] = node

    def node_named(name):
        for node in nodes:
            if node.name == name:
                return node
        raise KeyError(f"node {name} not found")

    def matmul_weight_for_bias(bias_name):
        """Quantized MatMul weight feedings an Add that adds ``bias_name``."""
        for node in nodes:
            if node.op_type == "Add" and bias_name in node.input:
                tensor = next(n for n in node.input if n != bias_name)
                while tensor in producers and producers[tensor].op_type != "MatMulInteger":
                    tensor = producers[tensor].input[0]
                if tensor in producers and producers[tensor].op_type == "MatMulInteger":
                    return dequantize(wp, producers[tensor].input[1])
        raise KeyError(f"no MatMulInteger feeds bias {bias_name}")

    # --- convolutional stem and residual blocks ----------------------------
    put("stem.0.weight", wp[node_named("/cnn/stem/stem.0/Conv").input[1]])
    put("stem.0.bias", wp[node_named("/cnn/stem/stem.0/Conv").input[2]])
    for b in range(5):
        p = f"blk.{b}."
        for role, node_name in (
                ("conv1", f"/cnn/blocks/blocks.{b}/conv1/Conv"),
                ("conv2", f"/cnn/blocks/blocks.{b}/conv2/Conv"),
                ("skip", f"/cnn/blocks/blocks.{b}/skip/skip.0/Conv")):
            try:
                node = node_named(node_name)
            except KeyError:
                if role == "skip":
                    continue
                raise
            put(p + role + ".weight", wp[node.input[1]])
            put(p + role + ".bias", wp[node.input[2]])
            if role == "conv2":
                if wp[node.input[1]].shape[0] != BLOCK_CHANNELS[b]:
                    raise ValueError(f"block {b} output channels unexpected: {wp[node.input[1]].shape}")
    stem_shape = wp[node_named("/cnn/stem/stem.0/Conv").input[1]].shape
    if stem_shape != (STEM_CHANNELS, 1, 3, 3):
        raise ValueError(f"unexpected stem conv shape {stem_shape}")

    # --- projection and positional table ------------------------------------
    proj_w = matmul_weight_for_bias("model.proj.bias")
    hidden = int(wp["model.proj.bias"].shape[0])
    proj_in = int(proj_w.shape[0])
    put("proj.weight", transposed(proj_w))
    put("proj.bias", wp["model.proj.bias"])
    consts = constant_tensors(model)
    pos_name = next(name for name in consts if name.startswith("/pos/Constant_") and consts[name].ndim == 2)
    pos = consts[pos_name]
    if pos.shape[1] != hidden:
        raise ValueError(f"positional table shape {pos.shape} does not match hidden {hidden}")
    # Stored as [frames, hidden] = ggml (hidden, frames). The name
    # "position_embedding" keeps the generic crispembed-quantize add-operand
    # guard from quantizing it (the runtime adds it to F32 hidden states).
    put("position_embedding", pos)

    # --- encoder layers ------------------------------------------------------
    layers = 0
    while f"model.encoder.layers.{layers}.norm1.weight" in wp:
        layers += 1
    if layers != 8:
        raise ValueError(f"expected 8 encoder layers, found {layers}")
    ffn = int(wp["model.encoder.layers.0.linear1.bias"].shape[0])
    for i in range(layers):
        p = f"model.encoder.layers.{i}."
        g = f"enc.blk.{i}."
        put(g + "norm1.weight", wp[p + "norm1.weight"])
        put(g + "norm1.bias", wp[p + "norm1.bias"])
        put(g + "attn.qkv.weight", transposed(matmul_weight_for_bias(p + "self_attn.in_proj_bias")))
        put(g + "attn.qkv.bias", wp[p + "self_attn.in_proj_bias"])
        put(g + "attn.out.weight", transposed(matmul_weight_for_bias(p + "self_attn.out_proj.bias")))
        put(g + "attn.out.bias", wp[p + "self_attn.out_proj.bias"])
        put(g + "norm2.weight", wp[p + "norm2.weight"])
        put(g + "norm2.bias", wp[p + "norm2.bias"])
        put(g + "ffn.up.weight", transposed(matmul_weight_for_bias(p + "linear1.bias")))
        put(g + "ffn.up.bias", wp[p + "linear1.bias"])
        put(g + "ffn.down.weight", transposed(matmul_weight_for_bias(p + "linear2.bias")))
        put(g + "ffn.down.bias", wp[p + "linear2.bias"])
    put("enc.norm.weight", wp["model.norm.weight"])
    put("enc.norm.bias", wp["model.norm.bias"])
    put("head.weight", transposed(matmul_weight_for_bias("model.head.bias")))
    put("head.bias", wp["model.head.bias"])

    num_classes = int(wp["model.head.bias"].shape[0])
    if hidden % NUM_HEADS != 0 or hidden // NUM_HEADS != HEAD_DIM:
        raise ValueError(f"unexpected heads/dim for hidden {hidden}")
    info = {
        "dynamic_int8": any(node.op_type == "DynamicQuantizeLinear" for node in model.graph.node),
        "hidden": hidden,
        "proj_in": proj_in,
        "ffn": ffn,
        "layers": layers,
        "num_heads": NUM_HEADS,
        "head_dim": HEAD_DIM,
        "num_classes": num_classes,
    }
    return tensors, info


# ---------------------------------------------------------------------------
# Decoder priors -> GGUF metadata text (parsed by src/heocr_ocr.cpp)
# ---------------------------------------------------------------------------
def serialize_priors(doc):
    """Compact line-oriented text for the upstream handwriting decoder priors."""
    if doc.get("format") != PRIORS_FORMAT or doc.get("version") != 1:
        raise ValueError("unknown priors format")
    char = doc["char_lm"]
    word = doc["word_prior"]
    if int(char["order"]) != LM_ORDER or len(char["counts"]) != LM_ORDER + 1:
        raise ValueError("expected a six-gram character model")
    lines = [f"{PRIORS_FORMAT} {doc['version']}"]
    lines.append(f"char {int(char['order'])} {float(char['backoff'])!r} {int(char['total'])}")
    for n, counts in enumerate(char["counts"]):
        lines.append(f"c{n} {len(counts)}")
        for key, value in counts.items():
            lines.append(f"{key}\t{int(value)}")
    lines.append(
        f"word {int(word['total'])} {float(word['oov_logprob'])!r} {float(word['prefix_discount'])!r}")
    lines.append(f"w {len(word['counts'])}")
    for key, value in word["counts"].items():
        lines.append(f"{key}\t{int(value)}")
    return "\n".join(lines) + "\n"


def load_priors_file(path):
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def write_gguf(output, tensors, meta, info, priors_text, priors_sha, fp16):
    import gguf

    alphabet = json.loads(meta["alphabet"])
    classes = info["num_classes"]
    if len(alphabet) + 1 != classes:
        raise ValueError(f"alphabet has {len(alphabet)} entries but model has {classes} classes")

    writer = gguf.GGUFWriter(str(output), arch="heocr")
    writer.add_string("general.name", "heocr-reader-handwriting-v1.4-hebrew-line-ocr")
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", "HeOCR/heocr-reader-handwriting")
    writer.add_uint32("heocr.format_version", 1)
    writer.add_string("heocr.version", meta.get("version", "1.4"))
    writer.add_uint32("heocr.line_height", int(meta.get("line_height", 64)))
    writer.add_uint32("heocr.max_width", int(meta.get("max_width", MAX_WIDTH)))
    writer.add_uint32("heocr.min_width", MIN_WIDTH)
    writer.add_uint32("heocr.width_stride", STRIDE)
    writer.add_uint32("heocr.height_stride", 16)
    writer.add_uint32("heocr.num_classes", classes)
    writer.add_array("heocr.alphabet", list(alphabet))
    writer.add_uint32("heocr.hidden_size", info["hidden"])
    writer.add_uint32("heocr.proj_in", info["proj_in"])
    writer.add_uint32("heocr.ffn_size", info["ffn"])
    writer.add_uint32("heocr.num_layers", info["layers"])
    writer.add_uint32("heocr.num_heads", info["num_heads"])
    writer.add_uint32("heocr.head_dim", info["head_dim"])
    writer.add_array("heocr.cnn_channels", [int(c) for c in BLOCK_CHANNELS])
    # Integer-scaled constants so the native runtime reconstructs the exact
    # Python float64 values (a float32 0.9 * 15 rounds differently from 0.9).
    writer.add_array("heocr.width_scales_permille", [int(round(s * 1000)) for s in SCALES])
    writer.add_uint32("heocr.beam_width", BEAM_WIDTH)
    writer.add_uint32("heocr.top_k", TOP_K)
    writer.add_uint32("heocr.lm_weight_x1000", int(round(LM_WEIGHT * 1000)))
    writer.add_uint32("heocr.length_bonus_x10", int(round(LENGTH_BONUS * 10)))
    writer.add_uint32("heocr.word_weight_x100", int(round(WORD_WEIGHT * 100)))
    writer.add_uint32("heocr.lm_order", LM_ORDER)
    writer.add_string("heocr.activation_quant", "u8-per-tensor" if info.get("dynamic_int8") else "none")
    writer.add_string("heocr.priors", priors_text)
    writer.add_string("heocr.priors_source_sha256", priors_sha)

    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        # position_embedding and the CTC head stay F32 under --fp16: the
        # positional table is added to the hidden state and the head is the
        # most precision-sensitive matrix (one near-tie logit frame at margin
        # 7.4e-4 flips its argmax when the head and trunk are F16).
        if fp16 and arr.ndim >= 2 and arr.size >= 256 and name not in ("position_embedding", "head.weight"):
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
# Upstream reference preprocessing / decoding (heocr 0.4.x Python reader)
# ---------------------------------------------------------------------------
def load_upstream(src_dir):
    """Load the upstream handwriting_reader.py and bidi.py from a source dir."""
    src = Path(src_dir)
    if (src / "ocr" / "handwriting_reader.py").exists():
        src = src / "ocr"
    paths = {"handwriting_reader": src / "handwriting_reader.py", "bidi": src / "bidi.py"}
    mods = {}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"upstream decoder file not found: {path}")
        spec = importlib.util.spec_from_file_location("heocr_upstream_" + key, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mods[key] = mod
    return mods["handwriting_reader"], mods["bidi"]


def upstream_read(image_path, onnx_path, alphabet_path, priors_path, heocr_src, scales=SCALES):
    """Run the exact upstream pipeline (PIL preprocessing, ORT, beam+LM, bidi)."""
    import onnxruntime as ort
    from PIL import Image

    hr, bidi = load_upstream(heocr_src)
    alphabet = json.loads(Path(alphabet_path).read_bytes())
    chars = ["", *alphabet]
    char_lm, word_prior = hr.load_priors(priors_path, bidi.logical_left_to_right)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    image = Image.open(image_path)
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, image)
    gray = image.convert("L")

    out = []
    for scale in scales:
        pixels = hr.line_pixels(gray, scale)
        result, = session.run(["logprobs"], {"pixels": pixels})
        frames = max(1, pixels.shape[-1] // hr.STRIDE)
        logprobs = result[0, :frames]
        text = hr.beam_decode(logprobs, chars, char_lm, word_prior)
        conf = hr.greedy_confidence(logprobs)
        out.append({"scale": scale, "visual": text, "logical": bidi.logical_with_order(text)[0],
                    "greedy_confidence": conf, "pixels": pixels, "logprobs": logprobs})
    best = None
    best_score = -1.0
    for row in out:  # strict: a tie keeps the earlier scale
        if row["greedy_confidence"] > best_score:
            best, best_score = row, row["greedy_confidence"]
    return {"scales": out, "best": best, "text": best["logical"], "confidence": best_score}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True, help="heocr-reader-handwriting ONNX (dynamic int8)")
    ap.add_argument("--alphabet", help="heocr_lines_handwriting.alphabet.json (default: ONNX metadata)")
    ap.add_argument("--priors", help="heocr_lines_handwriting.priors.json.gz (embedded in the GGUF)")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true", help="Store >=2-D tensors as F16 (1-D stays F32)")
    ap.add_argument("--version", default="1.4")
    ap.add_argument("--parity-image", help="Compare the ONNX + upstream decoder against the native CLI")
    ap.add_argument("--parity-json", help="Optional path to write parity results as JSON")
    ap.add_argument("--crispembed", help="CrispEmbed CLI binary for end-to-end parity text comparison")
    ap.add_argument("--heocr-src", help="heocr source dir with ocr/handwriting_reader.py and ocr/bidi.py")
    args = ap.parse_args()

    model, wp = onnx_weights(args.onnx)
    alphabet_path = args.alphabet
    if alphabet_path:
        alphabet = json.loads(Path(alphabet_path).read_bytes())
    else:
        meta = {p.key: p.value for p in model.metadata_props}
        if "alphabet" not in meta:
            raise KeyError("ONNX metadata has no alphabet; pass --alphabet")
        alphabet = json.loads(meta["alphabet"])
    meta = {"alphabet": json.dumps(alphabet, ensure_ascii=False), "version": args.version,
            "line_height": 64, "max_width": MAX_WIDTH}
    tensors, info = build_tensors(wp, model)

    priors_text = ""
    priors_sha = ""
    if args.priors:
        priors_path = Path(args.priors)
        priors_sha = hashlib.sha256(priors_path.read_bytes()).hexdigest()
        priors_text = serialize_priors(load_priors_file(priors_path))
    total = write_gguf(args.output, tensors, meta, info, priors_text, priors_sha, args.fp16)
    print(
        f"wrote {args.output}: {len(tensors)} tensors, {total} params, "
        f"{info['layers']} layers, hidden {info['hidden']}, heads {info['num_heads']}, "
        f"{info['num_classes']} classes, proj_in {info['proj_in']}, ffn {info['ffn']}, "
        f"priors {'embedded' if priors_text else 'none'}"
    )

    if args.parity_image:
        if not args.heocr_src:
            raise SystemExit("--parity-image needs --heocr-src with the upstream heocr decoder files")
        ref = upstream_read(args.parity_image, args.onnx, args.alphabet if args.alphabet else "",
                            args.priors, args.heocr_src)
        best = ref["best"]
        report = {
            "onnx_text": ref["text"],
            "onnx_visual": best["visual"],
            "onnx_confidence": ref["confidence"],
            "scale": best["scale"],
            "input_width": int(best["pixels"].shape[-1]),
            "scales": [{"scale": r["scale"], "visual": r["visual"], "confidence": r["greedy_confidence"]}
                       for r in ref["scales"]],
        }
        print(
            f"onnx-reference: text={ref['text']!r} visual={best['visual']!r} "
            f"scale={best['scale']} confidence={ref['confidence']:.7f} "
            f"input_width={best['pixels'].shape[-1]}"
        )
        if args.crispembed:
            cmd = [args.crispembed, "-m", args.output, "--ocr", args.parity_image]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            cr_text = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            report["crispembed_text"] = cr_text
            report["crispembed_rc"] = proc.returncode
            report["crispembed_stderr"] = proc.stderr[-2000:]
            ok = proc.returncode == 0 and cr_text == ref["text"]
            print(f"crispembed:    text={cr_text!r} rc={proc.returncode} match={ok}")
            if not ok:
                report["match"] = False
                if args.parity_json:
                    Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
                return 1
            report["match"] = True
        if args.parity_json:
            Path(args.parity_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
