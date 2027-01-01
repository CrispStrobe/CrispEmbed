#!/usr/bin/env python3
"""Convert the Muharaf Arabic handwriting CNN-Transformer-CTC backbone to GGUF.

Upstream: sdkv2/muharaf-arabic-ocr (MIT), models/ctc_backbone/model.pt
(17,016,105 bytes, 4,245,671 parameters).  The checkpoint is a ``torch.save``
dict with ``model_state``, ``charset`` (165 characters) and ``model_config``.

Architecture (submission_code/torch_models.py, CNNTransformerCTC):

  input grayscale line, height 96, aspect-preserving resize (PIL BILINEAR),
  pixels / 255.0 (white background = 1.0)
  -> conv stem (3x3 pad 1 stride 1): 1->64 + BN + GELU + MaxPool 2x2,
     64->128 + BN + GELU + MaxPool 2x2, 128->256 + BN + GELU,
     256->256 + BN + GELU   (feature map H/4 = 24, width / 4 = T frames)
  -> HeightAttentionPool: score = Conv1x1(256->64) + GELU + Conv1x1(64->1),
     softmax over the height axis, weighted sum -> [T, 256]
  -> Linear projection 256->256
  -> sinusoidal positional encoding (max_len 8192)
  -> 4 transformer encoder layers (d_model 256, 8 heads, FFN 1024, pre-norm,
     exact GELU, no dropout at eval)
  -> LayerNorm -> Linear 166-class head (class 0 = CTC blank, classes 1..165
     are the charset in order).

The eval-mode BatchNorm parameters are folded into the preceding convolution
(scaling the weights, adjusting the bias), PyTorch Linear weights are already
[out, in] = ggml [in, out] so they are stored unchanged, and convolution
weights keep PyTorch OIHW = ggml [KW, KH, IN, OUT] order.  The sinusoidal
positional table is not stored; the native runtime reproduces the exact
formula from the metadata parameters.  With ``--fp16`` all >=2-D tensors
except the output head (head.weight stays F32: the most precision-sensitive
matrix) are stored F16; 1-D biases/norms stay F32.

The GGUF carries everything the native runtime needs: alphabet, line height,
width limit, architecture dimensions, pooling mode and decode metadata.
Metadata keys are prefixed ``muharaf.``; the architecture string is
``muharaf``.

Usage:
  python3 models/convert-muharaf-to-gguf.py \
      --checkpoint models/ctc_backbone/model.pt \
      --output muharaf-arabic-ocr-f16.gguf --fp16
  python3 models/convert-muharaf-to-gguf.py ... --parity-image line.png \
      --crispembed build/crispembed --parity-json parity.json
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ARCH = "muharaf"
LICENSE = "mit"
SOURCE = "sdkv2/muharaf-arabic-ocr"
LINE_HEIGHT = 96
WIDTH_STRIDE = 4
MAX_WIDTH = 4096  # runtime line guard; upstream has no clamp but the
# positional table ends at 8192 frames (32768 px).  Real line crops are far
# below this; wider images are rejected by preprocessing rather than resized.
POOL_HIDDEN = 64
NUM_LAYERS = 4
NUM_HEADS = 8
HEAD_DIM = 32
D_MODEL = 256
FFN = 1024
LN_EPS = 1e-5
BN_EPS = 1e-5
POSITIONAL_MAX_LEN = 8192
BLANK_ID = 0


def as_f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def load_checkpoint(path, device="cpu"):
    import torch

    ck = torch.load(str(path), map_location=device, weights_only=False)
    if not isinstance(ck, dict) or "model_state" not in ck or "charset" not in ck:
        raise SystemExit(f"unexpected checkpoint layout in {path}: keys={list(ck.keys()) if isinstance(ck, dict) else type(ck)}")
    return ck


def fold_bn(conv_w, conv_b, bn_w, bn_b, bn_mean, bn_var, eps=BN_EPS):
    """Eval-mode BatchNorm2d folded into the preceding Conv2d (NCHW)."""
    scale = bn_w / np.sqrt(bn_var + np.float32(eps))
    w = conv_w * scale[:, None, None, None]
    b = (conv_b - bn_mean) * scale + bn_b
    return as_f32(w), as_f32(b)


def build_tensors(state):
    """Map the PyTorch state_dict to GGUF tensor names and ggml layouts."""
    t = {k: v.detach().cpu().numpy() for k, v in state.items()}
    out = {}

    def put(name, arr):
        out[name] = as_f32(arr)

    # --- folded CNN frontend -------------------------------------------------
    # frontend: 0 conv, 1 BN, 2 GELU, 3 pool, 4 conv, 5 BN, 6 GELU, 7 pool,
    #           8 conv, 9 BN, 10 GELU, 11 conv, 12 BN, 13 GELU
    stem = [(0, 1, 2), (4, 5, 6), (8, 9, 10), (11, 12, 13)]
    for idx, (ci, bi, _gi) in enumerate(stem):
        w, b = fold_bn(
            t[f"frontend.{ci}.weight"],
            t[f"frontend.{ci}.bias"],
            t[f"frontend.{bi}.weight"],
            t[f"frontend.{bi}.bias"],
            t[f"frontend.{bi}.running_mean"],
            t[f"frontend.{bi}.running_var"],
        )
        put(f"stem.{idx}.weight", w)
        put(f"stem.{idx}.bias", b)
        # PyTorch Conv2d weight [out, in, kh, kw] has flat layout
        # [kw fastest, kh, in, out] = ggml [KW, KH, IN, OUT]; stored as-is.

    # --- height attention pooling -------------------------------------------
    for src, dst in (
        ("height_attention.score.0.", "height_attention.score.0."),
        ("height_attention.score.2.", "height_attention.score.2."),
    ):
        put(dst + "weight", t[src + "weight"])
        put(dst + "bias", t[src + "bias"])

    # --- projection and encoder ---------------------------------------------
    # PyTorch Linear weight [out, in] C-order has "in" fastest = ggml
    # [in, out]; ggml_mul_mat(w, x) with x [in, T] gives [out, T].  No transpose.
    put("projection.weight", t["projection.weight"])
    put("projection.bias", t["projection.bias"])

    layers = 0
    while f"encoder.layers.{layers}.norm1.weight" in t:
        layers += 1
    if layers != NUM_LAYERS:
        raise SystemExit(f"expected {NUM_LAYERS} transformer layers, found {layers}")
    for i in range(layers):
        p = f"encoder.layers.{i}."
        g = f"enc.blk.{i}."
        put(g + "norm1.weight", t[p + "norm1.weight"])
        put(g + "norm1.bias", t[p + "norm1.bias"])
        put(g + "attn.qkv.weight", t[p + "self_attn.in_proj_weight"])
        put(g + "attn.qkv.bias", t[p + "self_attn.in_proj_bias"])
        put(g + "attn.out.weight", t[p + "self_attn.out_proj.weight"])
        put(g + "attn.out.bias", t[p + "self_attn.out_proj.bias"])
        put(g + "norm2.weight", t[p + "norm2.weight"])
        put(g + "norm2.bias", t[p + "norm2.bias"])
        put(g + "ffn.up.weight", t[p + "linear1.weight"])
        put(g + "ffn.up.bias", t[p + "linear1.bias"])
        put(g + "ffn.down.weight", t[p + "linear2.weight"])
        put(g + "ffn.down.bias", t[p + "linear2.bias"])

    put("enc.norm.weight", t["norm.weight"])
    put("enc.norm.bias", t["norm.bias"])
    put("head.weight", t["classifier.weight"])
    put("head.bias", t["classifier.bias"])

    info = {
        "hidden": int(t["projection.weight"].shape[0]),
        "ffn": int(t["encoder.layers.0.linear1.weight"].shape[0]),
        "layers": layers,
        "num_heads": NUM_HEADS,
        "head_dim": int(t["projection.weight"].shape[0]) // NUM_HEADS,
        "num_classes": int(t["classifier.weight"].shape[0]),
        "conv_channels": [int(t[f"frontend.{ci}.weight"].shape[0]) for ci, _, _ in stem],
    }
    return out, info


def write_gguf(output, tensors, alphabet, info, fp16, model_config=None):
    import gguf

    num_classes = info["num_classes"]
    if len(alphabet) + 1 != num_classes:
        raise SystemExit(f"charset has {len(alphabet)} entries but head has {num_classes} classes")
    if info["hidden"] != D_MODEL or info["ffn"] != FFN or info["num_heads"] != NUM_HEADS:
        raise SystemExit(f"unexpected architecture dimensions {info}")

    writer = gguf.GGUFWriter(str(output), arch=ARCH)
    writer.add_string("general.name", "muharaf-arabic-ocr-arabic-handwriting-line-ctc")
    writer.add_string("general.license", LICENSE)
    writer.add_string("general.source", SOURCE)
    writer.add_string("general.description",
                      "4.25M CNN-Transformer-CTC Arabic handwritten line recognizer with "
                      "attention height pooling (Muharaf)")
    writer.add_uint32("muharaf.format_version", 1)
    writer.add_string("muharaf.version", "1.0")
    writer.add_uint32("muharaf.line_height", LINE_HEIGHT)
    writer.add_uint32("muharaf.width_stride", WIDTH_STRIDE)
    writer.add_uint32("muharaf.max_width", MAX_WIDTH)
    writer.add_uint32("muharaf.num_classes", num_classes)
    writer.add_uint32("muharaf.blank_id", BLANK_ID)
    writer.add_uint32("muharaf.hidden_size", info["hidden"])
    writer.add_uint32("muharaf.ffn_size", info["ffn"])
    writer.add_uint32("muharaf.num_layers", info["layers"])
    writer.add_uint32("muharaf.num_heads", info["num_heads"])
    writer.add_uint32("muharaf.head_dim", info["head_dim"])
    writer.add_uint32("muharaf.pool_hidden", POOL_HIDDEN)
    writer.add_uint32("muharaf.positional_max_len", POSITIONAL_MAX_LEN)
    writer.add_uint32("muharaf.layer_norm_eps_x1e9", int(round(LN_EPS * 1e9)))
    writer.add_string("muharaf.height_pooling", "attention")
    writer.add_string("muharaf.normalization", "grayscale, resize-to-height-96 aspect preserved, pixels/255.0")
    writer.add_string("muharaf.decode", "greedy_ctc")
    writer.add_string("muharaf.positional_encoding", "sinusoidal")
    writer.add_array("muharaf.alphabet", list(alphabet))
    writer.add_array("muharaf.conv_channels", [int(c) for c in info["conv_channels"]])
    if model_config:
        # Keep the upstream config assertions documented in metadata.
        assert model_config.get("height_pooling", "attention") == "attention"
        assert int(model_config.get("image_height", LINE_HEIGHT)) == LINE_HEIGHT

    for name in sorted(tensors):
        arr = tensors[name]
        dtype = gguf.GGMLQuantizationType.F32
        # head.weight stays F32 under --fp16 (most precision-sensitive matrix);
        # 1-D biases/norms stay F32.  The 3x3 frontend convolutions also stay
        # F32 under --fp16: storing them F16 drops intermediate GELU rows in
        # near-cancelling channels below the 0.999 per-row stage gate.  The
        # quantizer keeps muharaf 4-D conv kernels at source precision, so
        # they are not flattened to 2-D or quantized.
        is_conv = arr.ndim == 4 and name.startswith("stem.")
        if fp16 and arr.ndim >= 2 and arr.size >= 256 and name != "head.weight" and not is_conv:
            arr = arr.astype(np.float16)
            dtype = gguf.GGMLQuantizationType.F16
        writer.add_tensor(name, arr, raw_dtype=dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return sum(t.size for t in tensors.values())


# ---------------------------------------------------------------------------
# Upstream reference (real PyTorch model + submission_code helpers)
# ---------------------------------------------------------------------------
def upstream_reference(checkpoint_path, image_path, repo_dir=None):
    import torch
    from PIL import Image

    repo_dir = Path(repo_dir) if repo_dir else Path(checkpoint_path).resolve().parents[2]
    sys.path.insert(0, str(repo_dir))
    from submission_code.torch_models import load_ctc_backbone, recognise_line

    model, charset, cfg = load_ctc_backbone(checkpoint_path, device=torch.device("cpu"))
    image = Image.open(image_path)
    text = recognise_line(model, charset, image)
    # Recompute the canvas for reporting.
    from submission_code.ocr_helpers import ImageConfig, preprocess_image

    arr = preprocess_image(image, ImageConfig(target_height=int(cfg.get("image_height", LINE_HEIGHT)),
                                              grayscale=True, normalize=True))
    return {"text": text, "input_width": int(arr.shape[1]), "input_height": int(arr.shape[0]),
            "steps": int(arr.shape[1]) // WIDTH_STRIDE, "params": sum(p.numel() for p in model.parameters())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="models/ctc_backbone/model.pt")
    ap.add_argument("--output", required=True, help="Output GGUF path")
    ap.add_argument("--fp16", action="store_true",
                    help="Store >=2-D tensors as F16 except head.weight (1-D stays F32)")
    ap.add_argument("--parity-image", help="Run the upstream PyTorch model on this line image")
    ap.add_argument("--crispembed", help="CrispEmbed CLI binary for end-to-end parity text comparison")
    ap.add_argument("--parity-json", help="Optional path to write parity results as JSON")
    ap.add_argument("--repo-dir", help="Upstream repo root containing submission_code/ (default: checkpoint/../../..)")
    args = ap.parse_args()

    ck = load_checkpoint(args.checkpoint)
    alphabet = [str(c) for c in ck["charset"]]
    tensors, info = build_tensors(ck["model_state"])
    total = write_gguf(args.output, tensors, alphabet, info, args.fp16, ck.get("model_config"))
    print(
        f"wrote {args.output}: {len(tensors)} tensors, {total} params, "
        f"{info['layers']} layers, hidden {info['hidden']}, heads {info['num_heads']}, "
        f"{len(alphabet)} alphabet chars (+ blank), line_height {LINE_HEIGHT}, "
        f"conv_channels {info['conv_channels']}"
    )

    report = None
    if args.parity_image:
        ref = upstream_reference(args.checkpoint, args.parity_image, args.repo_dir)
        report = {
            "torch_text": ref["text"],
            "steps": ref["steps"],
            "input_width": ref["input_width"],
            "input_height": ref["input_height"],
            "params": ref["params"],
        }
        print(f"torch-reference: text={ref['text']!r} steps={ref['steps']} "
              f"input={ref['input_height']}x{ref['input_width']} params={ref['params']}")
        if args.crispembed:
            cmd = [args.crispembed, "-m", args.output, "--ocr", args.parity_image]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            cr_text = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
            report["crispembed_text"] = cr_text
            report["crispembed_rc"] = proc.returncode
            report["crispembed_stderr"] = proc.stderr[-2000:]
            ok = proc.returncode == 0 and cr_text == ref["text"]
            print(f"crispembed:     text={cr_text!r} rc={proc.returncode} match={ok}")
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
