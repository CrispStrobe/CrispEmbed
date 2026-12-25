#!/usr/bin/env python3
"""Convert an official PP-OCRv6 safetensors model to CrispEmbed GGUF.

The official PP-OCRv6 Hugging Face repositories contain the inference graph
already translated to Transformers naming.  This converter deliberately keeps
that graph's tensor names stable, folds inference BatchNorm into its preceding
convolution, and writes one GGUF per detector/recognizer size.

Supported model names:
  PP-OCRv6_{tiny,small,medium}_{det,rec}

Large source and output files should live on the external model volume, e.g.:
  python models/convert-ppocrv6-to-gguf.py \
    --model-dir /Volumes/backups/ai/crispembed-gguf/source/PP-OCRv6_small_rec_safetensors \
    --output /Volumes/backups/ai/crispembed-gguf/PP-OCRv6_small_rec-f16.gguf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def _fuse(w: np.ndarray, b: np.ndarray | None, gamma: np.ndarray,
          beta: np.ndarray, mean: np.ndarray, var: np.ndarray,
          eps: float, channel_axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    scale = gamma / np.sqrt(var + eps)
    shape = [1] * w.ndim
    shape[channel_axis] = scale.shape[0]
    centered_bias = (np.zeros_like(mean) if b is None else b) - mean
    return w * scale.reshape(shape), centered_bias * scale + beta


def _tokens(model_dir: Path, kind: str) -> list[str]:
    # inference.yml is shipped by the official repositories and is the
    # driving post-process configuration, including the exact dictionary.
    try:
        import yaml
        doc = yaml.safe_load((model_dir / "inference.yml").read_text())
        chars = doc.get("PostProcess", {}).get("character_dict", [])
        if chars:
            tokens = [str(x) for x in chars]
            # The PP-OCRv6 training configs set use_space_char, so PaddleOCR's
            # BaseRecLabelDecode appends ' ' to the dictionary before
            # CTCLabelDecode prepends 'blank'.  The label list is therefore
            # blank + dict + ' ', which is exactly the head_out_channels the
            # checkpoint carries (18710 against an 18708-entry dict).  Emitting
            # only the dict leaves the last class decoding to nothing, so every
            # space is silently dropped and the page comes out run-on.
            if " " not in tokens:
                tokens.append(" ")
            return tokens
    except (ImportError, OSError, ValueError):
        pass
    return []


def _short_name(name: str) -> str:
    """Keep GGUF tensor names below ggml's 64-byte name limit."""
    replacements = (
        ("backbone.encoder.convolution", "bb.stem"),
        ("backbone.encoder.blocks", "bb.blk"),
        ("neck.intraclass_blocks", "nk.ic"),
        ("horizontal_small_to_long_conv_longratio", "hsl"),
        ("horizontal_small_to_long_conv_midratio", "hsm"),
        ("horizontal_small_to_long_conv_shortratio", "hss"),
        ("vertical_long_to_small_conv_longratio", "vll"),
        ("vertical_long_to_small_conv_midratio", "vlm"),
        ("vertical_long_to_small_conv_shortratio", "vls"),
        ("symmetric_conv_long_longratio", "sll"),
        ("symmetric_conv_long_midratio", "slm"),
        ("symmetric_conv_long_shortratio", "sls"),
        (".blocks.", ".b."),
        (".channel_conv1.convolution", ".cm1"),
        (".channel_conv2.convolution", ".cm2"),
        (".token_squeeze_excitation.convolutions.0", ".se1"),
        (".token_squeeze_excitation.convolutions.2", ".se2"),
        (".token_conv.convolution", ".dw"),
        (".token_conv", ".dw"),
        (".convolution", ".conv"),
        (".normalization", ".norm"),
    )
    for old, new in replacements:
        name = name.replace(old, new)
    return name


def _fuse_rep_dw(data: dict[str, np.ndarray], prefix: str, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Algebraically fuse Kraken RepDWConv: bn(conv_bn(x) + conv1(x) + x) into a single 3x3 DWConv+bias."""
    w3, b3 = _fuse(
        data[prefix + "conv.conv.weight"],
        data.get(prefix + "conv.conv.bias"),
        data[prefix + "conv.bn.weight"],
        data[prefix + "conv.bn.bias"],
        data[prefix + "conv.bn.running_mean"],
        data[prefix + "conv.bn.running_var"],
        eps,
    )
    w3 = w3.copy()
    w1 = data[prefix + "conv1.weight"]  # [C, 1, 1, 1]
    kh, kw = w3.shape[2], w3.shape[3]
    cy, cx = kh // 2, kw // 2
    w3[:, :, cy, cx] += w1[:, :, 0, 0] + 1.0
    if prefix + "conv1.bias" in data:
        b3 = b3 + data[prefix + "conv1.bias"]
    return _fuse(
        w3,
        b3,
        data[prefix + "bn.weight"],
        data[prefix + "bn.bias"],
        data[prefix + "bn.running_mean"],
        data[prefix + "bn.running_var"],
        eps,
    )


def _find_kraken_safetensors(model_path: Path) -> Path | None:
    if model_path.is_file() and model_path.suffix == ".safetensors":
        return model_path
    if model_path.is_dir() and not (model_path / "config.json").exists():
        candidates = sorted(model_path.glob("*.safetensors"))
        if len(candidates) == 1:
            return candidates[0]
    return None


def _read_kraken_meta(st_path: Path) -> tuple[str, dict] | None:
    with safe_open(str(st_path), framework="numpy") as src:
        meta = src.metadata() or {}
    raw = meta.get("kraken_meta")
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not parsed:
        return None
    for uid, entry in parsed.items():
        if isinstance(entry, dict) and entry.get("_model") == "PPOCRv6Model":
            return uid, entry
    return None


def _convert_kraken(st_path: Path, args: argparse.Namespace, uid: str, kmeta: dict) -> None:
    variant = str(kmeta.get("variant", "")).lower()
    if variant not in ("tiny", "small", "medium"):
        raise SystemExit(f"unsupported Kraken PP-OCRv6 variant: {variant!r}")
    num_classes = int(kmeta["num_classes"])
    input_height = int(kmeta.get("height", 96))
    codec = kmeta.get("codec") or {}
    if not isinstance(codec, dict) or not codec:
        raise SystemExit("Kraken PP-OCRv6 checkpoint is missing codec metadata")

    # Kraken PytorchCodec stores c2l = {grapheme: [class_id, ...]} with class 0 = CTC blank.
    tokens = [""] * (num_classes - 1)
    for grapheme, ids in codec.items():
        if not isinstance(ids, list) or len(ids) != 1:
            raise SystemExit(f"unsupported multi-label Kraken codec entry {grapheme!r}: {ids!r}")
        cid = int(ids[0])
        if cid <= 0 or cid >= num_classes:
            raise SystemExit(f"out-of-range Kraken codec class id {cid} for {grapheme!r} (num_classes={num_classes})")
        tokens[cid - 1] = str(grapheme)

    prefix_uid = f"{uid}.nn."
    data: dict[str, np.ndarray] = {}
    with safe_open(str(st_path), framework="numpy") as src:
        for raw_name in src.keys():
            if raw_name.endswith(".num_batches_tracked"):
                continue
            if raw_name.startswith(prefix_uid):
                name = raw_name[len(prefix_uid):]
            elif raw_name.startswith("nn."):
                name = raw_name[3:]
            else:
                name = raw_name
            # Discard auxiliary NRTR training head if present.
            if name.startswith("nrtr."):
                continue
            data[name] = src.get_tensor(raw_name).astype(np.float32, copy=False)

    out_tensors: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    eps = 1e-5

    def fuse_conv_bn(conv_w_key: str, bn_prefix: str, target_prefix: str, conv_b_key: str | None = None) -> None:
        w, b = _fuse(
            data[conv_w_key],
            data.get(conv_b_key) if conv_b_key else None,
            data[bn_prefix + "weight"],
            data[bn_prefix + "bias"],
            data[bn_prefix + "running_mean"],
            data[bn_prefix + "running_var"],
            eps,
        )
        out_tensors[target_prefix + ".weight"] = w
        out_tensors[target_prefix + ".bias"] = b
        consumed.add(conv_w_key)
        if conv_b_key and conv_b_key in data:
            consumed.add(conv_b_key)
        for sfx in ("weight", "bias", "running_mean", "running_var"):
            consumed.add(bn_prefix + sfx)

    def copy_pair(src_prefix: str, dst_prefix: str) -> None:
        out_tensors[dst_prefix + ".weight"] = data[src_prefix + ".weight"]
        out_tensors[dst_prefix + ".bias"] = data[src_prefix + ".bias"]
        consumed.update({src_prefix + ".weight", src_prefix + ".bias"})

    # 1. Stem
    if variant == "tiny":
        for stem_part in ("conv1", "conv2"):
            fuse_conv_bn(
                f"backbone.conv1.{stem_part}.conv.weight",
                f"backbone.conv1.{stem_part}.bn.",
                f"bb.stem.{stem_part}.conv",
            )
    else:
        for stem_part in ("stem1", "stem2a", "stem2b", "stem3", "stem4"):
            fuse_conv_bn(
                f"backbone.conv1.{stem_part}.conv.weight",
                f"backbone.conv1.{stem_part}.bn.",
                f"bb.stem.{stem_part}.conv",
            )

    # 2. Backbone stages (blocks2..blocks5 -> bb.blk.0..3)
    for stage_num, si in ((2, 0), (3, 1), (4, 2), (5, 3)):
        bi = 0
        while True:
            bp = f"backbone.blocks{stage_num}.{bi}."
            if bp + "channel_mixer.expand.conv.weight" not in data:
                break
            dst = f"bb.blk.{si}.b.{bi}"
            rep_prefix = bp + "token_mixer.rep_dw."
            dw_prefix = bp + "token_mixer.dw_conv."
            if rep_prefix + "conv.conv.weight" in data:
                w, b = _fuse_rep_dw(data, rep_prefix, eps)
                out_tensors[dst + ".dw.weight"] = w
                out_tensors[dst + ".dw.bias"] = b
                consumed.update({
                    rep_prefix + "conv.conv.weight",
                    rep_prefix + "conv1.weight",
                    rep_prefix + "conv.bn.weight",
                    rep_prefix + "conv.bn.bias",
                    rep_prefix + "conv.bn.running_mean",
                    rep_prefix + "conv.bn.running_var",
                    rep_prefix + "bn.weight",
                    rep_prefix + "bn.bias",
                    rep_prefix + "bn.running_mean",
                    rep_prefix + "bn.running_var",
                })
                for opt_b in (rep_prefix + "conv.conv.bias", rep_prefix + "conv1.bias"):
                    if opt_b in data:
                        consumed.add(opt_b)
            else:
                fuse_conv_bn(dw_prefix + "conv.weight", dw_prefix + "bn.", dst + ".dw")

            se_prefix = bp + "token_mixer.se."
            if se_prefix + "conv1.weight" in data:
                copy_pair(se_prefix + "conv1", dst + ".se1")
                copy_pair(se_prefix + "conv2", dst + ".se2")

            fuse_conv_bn(bp + "channel_mixer.expand.conv.weight", bp + "channel_mixer.expand.bn.", dst + ".cm1")
            fuse_conv_bn(bp + "channel_mixer.compress.conv.weight", bp + "channel_mixer.compress.bn.", dst + ".cm2")
            bi += 1

    # 3. Neck & Head
    if variant == "tiny":
        # Fold 1D BatchNorm directly into the 1x5 DW and 1x1 PW guide convs.
        w1, b1 = _fuse(
            data["head.guide_layer.block.0.weight"],
            None,
            data["head.guide_layer.block.1.weight"],
            data["head.guide_layer.block.1.bias"],
            data["head.guide_layer.block.1.running_mean"],
            data["head.guide_layer.block.1.running_var"],
            eps,
        )
        # Reshape [C, 1, 5] -> [C, 1, 1, 5] so flat GGUF storage matches [C, 5].
        out_tensors["head.conv1.weight"] = w1[:, :, np.newaxis, :]
        out_tensors["head.conv1.bias"] = b1
        consumed.update({
            "head.guide_layer.block.0.weight",
            "head.guide_layer.block.1.weight",
            "head.guide_layer.block.1.bias",
            "head.guide_layer.block.1.running_mean",
            "head.guide_layer.block.1.running_var",
        })
        w2, b2 = _fuse(
            data["head.guide_layer.block.3.weight"],
            None,
            data["head.guide_layer.block.4.weight"],
            data["head.guide_layer.block.4.bias"],
            data["head.guide_layer.block.4.running_mean"],
            data["head.guide_layer.block.4.running_var"],
            eps,
        )
        out_tensors["head.conv2.weight"] = w2[:, :, np.newaxis, :]
        out_tensors["head.conv2.bias"] = b2
        consumed.update({
            "head.guide_layer.block.3.weight",
            "head.guide_layer.block.4.weight",
            "head.guide_layer.block.4.bias",
            "head.guide_layer.block.4.running_mean",
            "head.guide_layer.block.4.running_var",
        })
        copy_pair("head.fc1", "head.fc1")
        copy_pair("head.fc2", "head.fc2")
        hidden_size = int(data["head.fc1.weight"].shape[0])
    else:
        fuse_conv_bn("neck.skip_conv.conv.weight", "neck.skip_conv.norm.", "head.encoder.conv_block.0.conv")
        fuse_conv_bn("neck.conv_reduce.conv.weight", "neck.conv_reduce.norm.", "head.encoder.conv_block.1.conv")
        fuse_conv_bn("neck.local_conv.0.weight", "neck.local_conv.1.", "head.encoder.conv_block.2.conv")
        bi = 0
        while f"neck.svtr_block.{bi}.norm1.weight" in data:
            sp = f"neck.svtr_block.{bi}."
            dp = f"head.encoder.svtr_block.{bi}."
            copy_pair(sp + "norm1", dp + "layer_norm1")
            copy_pair(sp + "mixer.qkv", dp + "self_attn.qkv")
            copy_pair(sp + "mixer.proj", dp + "self_attn.projection")
            copy_pair(sp + "norm2", dp + "layer_norm2")
            copy_pair(sp + "mlp.fc1", dp + "mlp.fc1")
            copy_pair(sp + "mlp.fc2", dp + "mlp.fc2")
            bi += 1
        copy_pair("neck.norm", "head.encoder.norm")
        copy_pair("head.fc", "head.head")
        hidden_size = int(data["neck.norm.weight"].shape[0])

    leftover = sorted(set(data.keys()) - consumed)
    if leftover:
        raise SystemExit(f"unconsumed Kraken PP-OCRv6 tensors ({len(leftover)}): {leftover[:10]}")

    model_name = args.model_name or f"kraken-ppocrv6-{variant}"
    source_repo = args.source_repo or f"small-models-for-glam/kraken-ppocrv6-{variant}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), arch="ppocrv6")
    writer.add_string("general.name", model_name)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", source_repo)
    writer.add_string("ppocrv6.source_format", "kraken")
    writer.add_string("ppocrv6.kind", "rec")
    writer.add_string("ppocrv6.variant", variant)
    writer.add_uint32("ppocrv6.fused_batch_norm", 1)
    writer.add_uint32("ppocrv6.input_height", input_height)
    writer.add_uint32("ppocrv6.input_width", 0)
    writer.add_string("ppocrv6.input_norm", "invert_rgb")
    writer.add_uint32("ppocrv6.right_context", 56)
    writer.add_uint32("ppocrv6.padding_x", int(args.kraken_pad_x))
    writer.add_float32("ppocrv6.svtr_norm_eps", 1e-6)
    writer.add_uint32("ppocrv6.vocab_size", num_classes)
    writer.add_uint32("ppocrv6.hidden_size", hidden_size)
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.tokens", tokens)

    dtype = gguf.GGMLQuantizationType.F32 if args.fp32 else gguf.GGMLQuantizationType.F16
    count = 0
    for out_name in sorted(out_tensors):
        value = out_tensors[out_name]
        if value.ndim == 4:
            value = value.reshape(value.shape[0], -1)
        critical = out_name.startswith("head.")
        raw = value if args.fp32 or critical or value.ndim < 2 else value.astype(np.float16)
        raw_dtype = gguf.GGMLQuantizationType.F32 if args.fp32 or critical or raw.ndim < 2 else dtype
        full_name = f"rec.{out_name}"
        if len(full_name) >= 64:
            raise SystemExit(f"GGUF tensor name exceeds 63 bytes: {full_name}")
        writer.add_tensor(full_name, raw, raw_dtype=raw_dtype)
        count += 1
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} ({count} tensors, kraken/{variant}, H={input_height}, "
          f"classes={num_classes}, {args.output.stat().st_size / 1048576:.1f} MiB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path,
                    help="Paddle HF model directory or Kraken .safetensors file/directory")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model-name", help="Override the model name")
    ap.add_argument("--source-format", choices=("auto", "paddle", "kraken"), default="auto",
                    help="Checkpoint layout (default: auto-detect)")
    ap.add_argument("--source-repo", help="Override general.source metadata for Kraken models")
    ap.add_argument("--kraken-pad-x", type=int, default=16,
                    help="Default left/right white padding for Kraken models (default: 16)")
    ap.add_argument("--fp32", action="store_true", help="Keep floating tensors as F32")
    args = ap.parse_args()

    kraken_st = _find_kraken_safetensors(args.model_dir) if args.source_format in ("auto", "kraken") else None
    if kraken_st is not None:
        kinfo = _read_kraken_meta(kraken_st)
        if kinfo is not None:
            _convert_kraken(kraken_st, args, kinfo[0], kinfo[1])
            return
        if args.source_format == "kraken":
            raise SystemExit(f"{kraken_st} does not contain PPOCRv6Model kraken_meta")
    elif args.source_format == "kraken":
        raise SystemExit(f"no Kraken .safetensors checkpoint found at {args.model_dir}")

    cfg = json.loads((args.model_dir / "config.json").read_text())
    model_name = args.model_name or cfg["model_type"].replace("pp_ocrv6_", "PP-OCRv6_")
    if not model_name.startswith("PP-OCRv6_") or not model_name.endswith(("_det", "_rec")):
        raise SystemExit(f"unsupported PP-OCRv6 model name: {model_name}")
    kind = "det" if model_name.endswith("_det") else "rec"
    variant = model_name.split("_")[1]
    st_path = args.model_dir / "model.safetensors"
    if not st_path.exists():
        raise SystemExit(f"missing {st_path}")

    with safe_open(str(st_path), framework="numpy") as src:
        names = list(src.keys())
        data = {name: src.get_tensor(name).astype(np.float32, copy=False) for name in names}

    # Fuse all Conv/BN pairs.  The official inference graph exposes running
    # statistics, so leaving BN as a runtime op would needlessly complicate the
    # C++ graph and makes quantization more fragile.
    fused: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    eps = 1e-5
    for name, value in data.items():
        if not name.endswith(".convolution.weight"):
            continue
        stem = name[:-len("convolution.weight")]
        # Backbone layers use `.normalization`; the detector neck/head uses
        # `.norm`.  Both are inference BatchNorm and must be folded before
        # writing GGUF so detector and recognizer share the same runtime path.
        norm = stem + ("normalization." if stem + "normalization.weight" in data else "norm.")
        if all(norm + x in data for x in ("weight", "bias", "running_mean", "running_var")):
            bias_name = stem + "convolution.bias"
            # Paddle Conv2DTranspose kernels are [in, out, kh, kw], while
            # ordinary convolutions are [out, in, kh, kw].  Its BN therefore
            # scales axis 1, not axis 0.
            transpose_bn = "head.conv_up.convolution.weight" in name
            w, b = _fuse(value, data.get(bias_name), data[norm + "weight"],
                         data[norm + "bias"], data[norm + "running_mean"],
                         data[norm + "running_var"], eps, 1 if transpose_bn else 0)
            fused[name] = w
            fused[bias_name] = b
            consumed.update({name, bias_name, norm + "weight", norm + "bias",
                             norm + "running_mean", norm + "running_var"})

    for name, value in data.items():
        if name in consumed:
            continue
        # A few original Paddle layers use `token_conv.weight` + BN naming
        # rather than the Transformers `convolution` spelling.  Their BN is
        # retained until the C++ loader sees the exact pair.
        fused[name] = value

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.output), arch="ppocrv6")
    writer.add_string("general.name", model_name)
    writer.add_string("general.license", "Apache-2.0")
    writer.add_string("general.source", f"PaddlePaddle/{model_name}_safetensors")
    writer.add_string("ppocrv6.kind", kind)
    writer.add_string("ppocrv6.variant", variant)
    writer.add_uint32("ppocrv6.fused_batch_norm", 1)
    writer.add_uint32("ppocrv6.input_height", 48 if kind == "rec" else 0)
    writer.add_uint32("ppocrv6.input_width", 320 if kind == "rec" else 0)
    tokens = _tokens(args.model_dir, kind)
    # Use the standard GGUF tokenizer key consumed by CrispEmbed.  Keep the
    # short legacy alias for tools that used the first prototype converter.
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_array("tokenizer.tokens", tokens)
    if kind == "rec":
        writer.add_uint32("ppocrv6.vocab_size", int(cfg.get("head_out_channels", 0)))
        writer.add_uint32("ppocrv6.hidden_size", int(cfg.get("hidden_size", 0)))

    dtype = gguf.GGMLQuantizationType.F32 if args.fp32 else gguf.GGMLQuantizationType.F16
    count = 0
    for name in sorted(fused):
        value = fused[name]
        # GGUF tensors are named without the HF wrapper's leading `model.`.
        out_name = name[6:] if name.startswith("model.") else name
        out_name = _short_name(out_name)
        # Preserve row-major flat storage for convolution kernels.  The C++
        # runtime interprets [out, in, kh, kw] in this exact order.
        if value.ndim == 4:
            value = value.reshape(value.shape[0], -1)
        # The DB/SVTR output head is the most sensitive part of this small
        # CNN/CTC family.  Keep it in F32 even for the compact F16 artifact;
        # this is the same critical-weight policy used by the other GGUF
        # converters and prevents threshold/logit drift from compounding at
        # the final output.
        critical = out_name.startswith("head.")
        raw = value if args.fp32 or critical or value.ndim < 2 else value.astype(np.float16)
        raw_dtype = gguf.GGMLQuantizationType.F32 if args.fp32 or critical or raw.ndim < 2 else dtype
        writer.add_tensor(f"{kind}.{out_name}", raw, raw_dtype=raw_dtype)
        count += 1
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} ({count} tensors, {args.output.stat().st_size / 1048576:.1f} MiB)")


if __name__ == "__main__":
    main()
