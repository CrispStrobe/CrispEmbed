#!/usr/bin/env python3
"""Export an untied gated-GELU ByT5 checkpoint as a CrispEmbed candidate GGUF."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import gguf
import numpy as np
from safetensors import safe_open


ARCH = "byt5"
NUMERIC_FIELDS = {
    "num_layers": "enc_layers",
    "num_decoder_layers": "dec_layers",
    "d_model": "hidden_size",
    "num_heads": "n_heads",
    "d_kv": "d_kv",
    "d_ff": "d_ff",
    "vocab_size": "vocab_size",
    "relative_attention_num_buckets": "rel_attn_buckets",
    "relative_attention_max_distance": "rel_attn_max_dist",
}


def expected_tensors(config):
    profile = {
        "model_type": "t5",
        "tokenizer_class": "ByT5Tokenizer",
        "is_encoder_decoder": True,
        "tie_word_embeddings": False,
        "scale_decoder_outputs": False,
        "feed_forward_proj": "gated-gelu",
        "layer_norm_epsilon": 1e-6,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "decoder_start_token_id": 0,
    }
    for key, value in profile.items():
        if config.get(key) != value:
            raise ValueError(f"{key} must be {value!r} in the supported ByT5 profile")
    for key in NUMERIC_FIELDS:
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"Expected a positive integer in config.{key}")
    buckets = config["relative_attention_num_buckets"]
    if config["vocab_size"] < 259 or buckets % 4 or config["relative_attention_max_distance"] <= buckets // 2:
        raise ValueError("Invalid byte vocabulary or relative attention bucket configuration")
    width = config["d_model"]
    inner = config["num_heads"] * config["d_kv"]
    ffn = config["d_ff"]
    embedding = (config["vocab_size"], width)
    bias = (buckets, config["num_heads"])
    yield "shared.weight", "shared.weight", embedding
    yield "encoder.embed_tokens.weight", "enc_emb.weight", embedding
    yield "decoder.embed_tokens.weight", "dec_emb.weight", embedding
    yield "lm_head.weight", "lm_head.weight", embedding
    yield "encoder.final_layer_norm.weight", "encoder.layernorm.weight", (width,)
    yield "decoder.final_layer_norm.weight", "dec_final_ln.weight", (width,)

    def attention(source, target):
        for hf, local in (("q", "query"), ("k", "key"), ("v", "value"), ("o", "output")):
            yield f"{source}.{hf}.weight", f"{target}.{local}.weight", (
                (width, inner) if hf == "o" else (inner, width)
            )

    def feed_forward(source, target):
        for name in ("wi_0", "wi_1", "wo"):
            yield f"{source}.DenseReluDense.{name}.weight", f"{target}.{name}.weight", (
                (width, ffn) if name == "wo" else (ffn, width)
            )

    for index in range(config["num_layers"]):
        source, target = f"encoder.block.{index}.layer", f"enc.{index}"
        yield from attention(f"{source}.0.SelfAttention", f"{target}.attention")
        if index == 0:
            yield (f"{source}.0.SelfAttention.relative_attention_bias.weight",
                   f"{target}.attention.relative_position_embedding.weight", bias)
        yield f"{source}.0.layer_norm.weight", f"{target}.pre_attn_ln.weight", (width,)
        yield f"{source}.1.layer_norm.weight", f"{target}.pre_mlp_ln.weight", (width,)
        yield from feed_forward(f"{source}.1", f"{target}.mlp")
    for index in range(config["num_decoder_layers"]):
        source, target = f"decoder.block.{index}.layer", f"dec.{index}"
        yield from attention(f"{source}.0.SelfAttention", f"{target}.sattn")
        if index == 0:
            yield (f"{source}.0.SelfAttention.relative_attention_bias.weight",
                   f"{target}.sattn.relative_position_embedding.weight", bias)
        yield from attention(f"{source}.1.EncDecAttention", f"{target}.xattn")
        for layer, norm in enumerate(("sa_ln", "xa_ln", "ffn_ln")):
            yield f"{source}.{layer}.layer_norm.weight", f"{target}.{norm}.weight", (width,)
        yield from feed_forward(f"{source}.2", f"{target}.mlp")


def convert(model_dir, output, fp16=False, *, source=None, licence=None):
    config = json.loads((model_dir / "config.json").read_bytes())
    specs = list(expected_tensors(config))
    if output.exists():
        raise FileExistsError(output)
    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as weights:
        expected = {key for key, _, _ in specs}
        actual = set(weights.keys())
        if expected != actual:
            raise ValueError(f"Tensor inventory differs: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
        writer = gguf.GGUFWriter(None, ARCH)
        writer.add_name(model_dir.name)
        if source:
            writer.add_string("general.source", source)
        if licence:
            writer.add_license(licence)
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if fp16 else gguf.LlamaFileType.ALL_F32)
        for hf, local in NUMERIC_FIELDS.items():
            writer.add_uint32(f"{ARCH}.{local}", config[hf])
        writer.add_uint32(f"{ARCH}.byte_offset", 3)
        writer.add_uint32("tokenizer.ggml.eos_token_id", config["eos_token_id"])
        writer.add_uint32("tokenizer.ggml.padding_token_id", config["pad_token_id"])
        writer.add_uint32(f"{ARCH}.decoder_start_token_id", config["decoder_start_token_id"])
        writer.add_float32(f"{ARCH}.layer_norm_epsilon", config["layer_norm_epsilon"])
        tensor_plan = []
        for key, name, shape in specs:
            info = weights.get_slice(key)
            if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                raise ValueError(f"{key} must have shape {shape} and source dtype F32")
            use_half = fp16 and len(shape) == 2 and not name.endswith(".relative_position_embedding.weight")
            dtype = np.dtype(np.float16 if use_half else np.float32)
            writer.add_tensor_info(name, shape, dtype, int(np.prod(shape)) * dtype.itemsize)
            tensor_plan.append((key, dtype))
        with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as tmp:
            staged = Path(tmp) / output.name
            try:
                writer.write_header_to_file(staged)
                writer.write_kv_data_to_file()
                writer.write_ti_data_to_file()
                for key, dtype in tensor_plan:
                    writer.write_tensor_data(weights.get_tensor(key).astype(dtype, copy=False))
            finally:
                writer.close()
            os.link(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true", help="Store matrices in F16, keeping RMS norms and relative biases in F32")
    parser.add_argument("--source", help="Source checkpoint URL with immutable revision")
    parser.add_argument("--license", help="Source SPDX licence identifier")
    args = parser.parse_args()
    convert(args.model_dir, args.output, args.fp16, source=args.source, licence=args.license)


if __name__ == "__main__":
    main()
