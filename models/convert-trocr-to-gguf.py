#!/usr/bin/env python
"""Convert any TrOCR VisionEncoderDecoderModel to GGUF.

Supports both ONNX models (like pix2text-mfr) and PyTorch checkpoints
(like microsoft/trocr-small-handwritten). Auto-detects the format.

Usage:
    python models/convert-trocr-to-gguf.py \
        --model-dir /mnt/storage/models/trocr-small-handwritten \
        --output /mnt/storage/models/trocr-small-handwritten.gguf

    python models/convert-trocr-to-gguf.py \
        --model-dir /mnt/storage/models/pix2tex \
        --output /mnt/storage/models/pix2tex-mfr.gguf
"""

import argparse
import json
import sys
from pathlib import Path

import gguf
import numpy as np


def load_weights_safetensors(model_dir: Path):
    """Load weights from model.safetensors (or sharded safetensors) without PyTorch."""
    sf_path = model_dir / "model.safetensors"
    idx_path = model_dir / "model.safetensors.index.json"

    paths = []
    if sf_path.exists():
        paths = [sf_path]
    elif idx_path.exists():
        with open(idx_path) as f:
            idx = json.load(f)
        seen = []
        for fn in idx.get("weight_map", {}).values():
            p = model_dir / fn
            if p not in seen:
                seen.append(p)
        paths = seen
    else:
        return None

    from safetensors import safe_open

    weights = {}
    for p in paths:
        with safe_open(str(p), framework="numpy") as f:
            for k in f.keys():
                arr = f.get_tensor(k)
                weights[k] = arr.astype(np.float32, copy=False)
    return weights


def load_weights_pytorch(model_dir: Path):
    """Load weights from legacy pytorch_model.bin (requires PyTorch)."""
    pt_path = model_dir / "pytorch_model.bin"
    if not pt_path.exists():
        return None

    import torch

    sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    return {k: v.detach().float().cpu().numpy() for k, v in sd.items()}


def load_weights_onnx(model_dir: Path):
    """Load weights from ONNX encoder + decoder models."""
    for name in ("encoder_model.onnx", "decoder_model.onnx"):
        if not (model_dir / name).exists():
            return None

    import onnx

    weights = {}
    for name, prefix in [("encoder_model.onnx", "enc."), ("decoder_model.onnx", "dec.")]:
        path = model_dir / name
        model = onnx.load(str(path))
        for init in model.graph.initializer:
            arr = onnx.numpy_helper.to_array(init)
            weights[prefix + init.name] = arr

    return weights


def load_image_processor_config(model_dir: Path):
    """Load ViT/DeiT image processor config from preprocessor_config.json or processor_config.json."""
    for fname in ("preprocessor_config.json", "processor_config.json"):
        path = model_dir / fname
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        if isinstance(data.get("image_processor"), dict):
            return data["image_processor"]
        return data
    return {}


def main():
    p = argparse.ArgumentParser(
        description="Convert TrOCR VisionEncoderDecoderModel to GGUF"
    )
    p.add_argument("--model-dir", required=True, help="Model directory")
    p.add_argument("--output", required=True, help="Output GGUF path")
    p.add_argument("--fp16", action="store_true", help="FP16 weights (keeps 1D norms/biases in F32)")
    p.add_argument("--name", default=None, help="Model name for metadata")
    p.add_argument("--license", default=None, help="SPDX license string for general.license metadata")
    p.add_argument("--source", default=None, help="Upstream model repo/URL for general.source metadata")
    args = p.parse_args()

    model_dir = Path(args.model_dir)

    # Load config
    config_path = model_dir / "config.json"
    if not config_path.exists():
        print(f"ERROR: {config_path} not found", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    enc_cfg = config.get("encoder", {})
    dec_cfg = config.get("decoder", {})

    gen_cfg = {}
    gen_cfg_path = model_dir / "generation_config.json"
    if gen_cfg_path.exists():
        with open(gen_cfg_path) as f:
            gen_cfg = json.load(f)

    proc_cfg = load_image_processor_config(model_dir)

    print(f"Encoder: {enc_cfg.get('model_type', '?')} — "
          f"{enc_cfg.get('num_hidden_layers', '?')}L, "
          f"h={enc_cfg.get('hidden_size', '?')}")
    print(f"Decoder: {dec_cfg.get('model_type', '?')} — "
          f"{dec_cfg.get('decoder_layers', '?')}L, "
          f"d={dec_cfg.get('d_model', '?')}, "
          f"vocab={dec_cfg.get('vocab_size', '?')}")

    # Load weights (ONNX → safetensors [no torch] → pytorch_model.bin)
    print("\nLoading weights...")
    weights = load_weights_onnx(model_dir)
    source = "ONNX"

    if weights is None:
        weights = load_weights_safetensors(model_dir)
        source = "safetensors"

    if weights is None:
        weights = load_weights_pytorch(model_dir)
        source = "PyTorch"

    if weights is None:
        print("ERROR: No model weights found (tried ONNX + safetensors + PyTorch)",
              file=sys.stderr)
        sys.exit(1)

    print(f"  Source: {source}")
    print(f"  Tensors: {len(weights)}")

    # Print sample keys
    for k in sorted(weights)[:8]:
        print(f"    {k}: {weights[k].shape}")
    if len(weights) > 8:
        print(f"    ... ({len(weights) - 8} more)")

    # Load tokenizer — try tokenizer.json first, fall back to SentencePiece / vocab.json
    tok_tokens = None
    byte_level_bpe = False
    tok_path = model_dir / "tokenizer.json"
    spm_path = model_dir / "sentencepiece.bpe.model"

    if tok_path.exists():
        with open(tok_path) as f:
            tok_data = json.load(f)
        decoder_type = (tok_data.get("decoder") or {}).get("type", "")
        if decoder_type == "ByteLevel":
            byte_level_bpe = True
        vocab = tok_data.get("model", {}).get("vocab", {})
        if vocab:
            id_to_tok = {int(v): k for k, v in vocab.items()}
            for added in tok_data.get("added_tokens", []):
                aid = added.get("id")
                content = added.get("content")
                if aid is not None and content is not None and int(aid) not in id_to_tok:
                    id_to_tok[int(aid)] = content
            max_id = max(id_to_tok)
            n_vocab = max(max_id + 1, int(dec_cfg.get("vocab_size", 0)))
            tok_tokens = [id_to_tok.get(i, f"<unk_{i}>") for i in range(n_vocab)]

    if tok_tokens is None and spm_path.exists():
        # XLM-R / TrOCR uses SentencePiece BUT with a fairseq vocab offset.
        # The HF tokenizer handles this correctly. Always prefer HF tokenizer
        # to get the right token ID → string mapping.
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(model_dir))
            n_tokens = dec_cfg.get("vocab_size", tok.vocab_size)
            tok_tokens = []
            # Use convert_ids_to_tokens to preserve ▁ space markers
            for i in range(n_tokens):
                try:
                    piece = tok.convert_ids_to_tokens(i)
                    if piece is None:
                        piece = f"<unk_{i}>"
                    tok_tokens.append(piece)
                except Exception:
                    tok_tokens.append(f"<unk_{i}>")
            print(f"Loaded {len(tok_tokens)} tokens via AutoTokenizer (XLM-R/SentencePiece)")
        except Exception:
            # Fallback to raw SentencePiece (may have offset issues)
            try:
                import sentencepiece as spm
                sp = spm.SentencePieceProcessor(model_file=str(spm_path))
                tok_tokens = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
                print(f"Loaded {len(tok_tokens)} tokens from sentencepiece.bpe.model (raw)")
            except Exception as e:
                print(f"WARNING: cannot load tokenizer: {e}")

    if tok_tokens is None:
        # Try vocab.json (GPT-2 / RoBERTa style)
        vocab_json = model_dir / "vocab.json"
        if vocab_json.exists():
            with open(vocab_json) as f:
                vocab = json.load(f)
            sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
            tok_tokens = [t[0] for t in sorted_vocab]
            byte_level_bpe = True
            # GPT-2 BPE uses byte-level encoding (Ġ = space)
            print(f"Loaded {len(tok_tokens)} tokens from vocab.json (GPT-2/RoBERTa)")

    if tok_tokens is None:
        # Last resort: use AutoTokenizer
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(model_dir))
            n_tokens = dec_cfg.get("vocab_size", tok.vocab_size)
            tok_tokens = [tok.convert_ids_to_tokens(i) or f"<unk_{i}>"
                          for i in range(n_tokens)]
            print(f"Loaded {len(tok_tokens)} tokens via AutoTokenizer (fallback)")
        except Exception as e:
            print(f"WARNING: cannot load tokenizer: {e}")

    # Match HF VisionEncoderDecoderModel precedence: top-level config overrides
    # decoder subconfig and generation_config. Microsoft TrOCR leaves top-level
    # decoder_start_token_id unset (falling back to 2), whereas fine-tunes like
    # Manicule_2026 and tridis_v2 explicitly set top-level decoder_start_token_id=0.
    def pick_special_id(key: str, default: int) -> int:
        for src in (config, dec_cfg, gen_cfg):
            val = src.get(key)
            if val is not None:
                return int(val)
        return default

    vocab_size = int(dec_cfg.get("vocab_size", config.get("vocab_size", 1200)))

    # Write GGUF
    model_name = args.name or model_dir.name
    writer = gguf.GGUFWriter(str(args.output), arch="trocr")

    writer.add_string("general.architecture", "trocr")
    writer.add_string("general.name", model_name)
    if args.license:
        writer.add_string("general.license", args.license)
    if args.source:
        writer.add_string("general.source", args.source)

    # Encoder
    writer.add_uint32("encoder.num_hidden_layers",
                      enc_cfg.get("num_hidden_layers", 12))
    writer.add_uint32("encoder.num_attention_heads",
                      enc_cfg.get("num_attention_heads", 6))
    writer.add_uint32("encoder.hidden_size",
                      enc_cfg.get("hidden_size", 384))
    writer.add_uint32("encoder.intermediate_size",
                      enc_cfg.get("intermediate_size", 1536))
    writer.add_uint32("encoder.image_size",
                      enc_cfg.get("image_size", 384))
    writer.add_uint32("encoder.patch_size",
                      enc_cfg.get("patch_size", 16))
    if "layer_norm_eps" in enc_cfg and enc_cfg["layer_norm_eps"] is not None:
        writer.add_float32("encoder.layer_norm_eps", float(enc_cfg["layer_norm_eps"]))

    img_mean = proc_cfg.get("image_mean")
    img_std = proc_cfg.get("image_std")
    if isinstance(img_mean, (list, tuple)) and img_mean:
        writer.add_float32("encoder.image_mean", float(img_mean[0]))
    elif isinstance(img_mean, (int, float)):
        writer.add_float32("encoder.image_mean", float(img_mean))
    if isinstance(img_std, (list, tuple)) and img_std:
        writer.add_float32("encoder.image_std", float(img_std[0]))
    elif isinstance(img_std, (int, float)):
        writer.add_float32("encoder.image_std", float(img_std))
    # PIL resample code from preprocessor_config.json (0 nearest, 1 lanczos,
    # 2 bilinear, 3 bicubic; HF ViTImageProcessor default = 3). The medieval-data
    # fine-tunes ship resample=2 (bilinear), so the runtime must not assume
    # bicubic for every RGB ViT image processor.
    if "resample" in proc_cfg and proc_cfg["resample"] is not None:
        writer.add_uint32("encoder.resample", int(proc_cfg["resample"]))

    # ViTImageProcessor feeds 3-channel RGB resized via PIL (critical for color
    # medieval manuscripts with rubrication and parchment tint).
    proc_type = str(proc_cfg.get("image_processor_type", ""))
    num_channels = int(enc_cfg.get("num_channels", 3))
    if num_channels == 3 and (
        "ViT" in proc_type
        or "DeiT" in proc_type
        or (isinstance(img_mean, (list, tuple)) and len(img_mean) == 3)
    ):
        writer.add_bool("encoder.rgb_input", True)

    # Decoder
    writer.add_uint32("decoder.decoder_layers",
                      dec_cfg.get("decoder_layers", 6))
    writer.add_uint32("decoder.decoder_attention_heads",
                      dec_cfg.get("decoder_attention_heads", 8))
    writer.add_uint32("decoder.d_model",
                      dec_cfg.get("d_model", 256))
    writer.add_uint32("decoder.decoder_ffn_dim",
                      dec_cfg.get("decoder_ffn_dim", 1024))
    writer.add_uint32("decoder.vocab_size", vocab_size)
    writer.add_uint32("decoder.max_position_embeddings",
                      dec_cfg.get("max_position_embeddings", 512))
    writer.add_uint32("decoder.cross_attention_hidden_size",
                      dec_cfg.get("cross_attention_hidden_size",
                                  enc_cfg.get("hidden_size", 384)))
    writer.add_uint32("decoder.bos_token_id", pick_special_id("bos_token_id", 0))
    writer.add_uint32("decoder.eos_token_id", pick_special_id("eos_token_id", 2))
    writer.add_uint32("decoder.pad_token_id", pick_special_id("pad_token_id", 1))
    writer.add_uint32("decoder.decoder_start_token_id",
                      pick_special_id("decoder_start_token_id", 2))

    # Critical TrOCR decoder config flags (math_ocr.cpp defaults scale_embedding=True,
    # activation_function="relu", layer_norm_eps=1e-6 if absent).
    if "scale_embedding" in dec_cfg:
        writer.add_bool("decoder.scale_embedding", bool(dec_cfg["scale_embedding"]))
    if "activation_function" in dec_cfg and dec_cfg["activation_function"]:
        writer.add_string("decoder.activation_function", str(dec_cfg["activation_function"]))
    if dec_cfg.get("model_type") == "trocr":
        # HF TrOCRDecoder uses PyTorch nn.LayerNorm default eps=1e-5.
        writer.add_float32("decoder.layer_norm_eps",
                           float(dec_cfg.get("layer_norm_eps", 1e-5)))

    # Tokenizer
    if tok_tokens:
        writer.add_array("tokenizer.tokens", tok_tokens)
        if byte_level_bpe:
            writer.add_bool("trocr.byte_level_bpe", True)
            writer.add_string("tokenizer.ggml.model", "gpt2")
        print(f"\nTokenizer: {len(tok_tokens)} tokens embedded"
              f"{' (byte-level BPE)' if byte_level_bpe else ''}")
    else:
        print("\nTokenizer: not embedded (no tokenizer.json)")

    # Tensors
    dtype_np = np.float16 if args.fp16 else np.float32
    dtype_gguf = (gguf.GGMLQuantizationType.F16 if args.fp16
                  else gguf.GGMLQuantizationType.F32)

    # Resolve dual embed_tokens tables (e.g. tridis_v2 contains both a trained
    # decoder.embed_tokens.weight [8000, 1024] matching vocab_size=8000 and a
    # stale pretrained decoder.model.decoder.embed_tokens.weight [50265, 1024]).
    preferred_embed_key = None
    skip_keys = set()
    embed_keys = [k for k in weights if k.endswith("embed_tokens.weight")]
    if len(embed_keys) > 1:
        matching = [k for k in embed_keys if weights[k].shape[0] == vocab_size]
        if matching:
            preferred_embed_key = (
                "decoder.embed_tokens.weight"
                if "decoder.embed_tokens.weight" in matching
                else matching[0]
            )
            for k in embed_keys:
                if k != preferred_embed_key:
                    skip_keys.add(k)
                    print(f"Skipping stale embedding table {k} {list(weights[k].shape)} "
                          f"(using {preferred_embed_key} {list(weights[preferred_embed_key].shape)})")
    elif len(embed_keys) == 1:
        preferred_embed_key = embed_keys[0]

    # Map HuggingFace PyTorch key names to the convention math_ocr.cpp expects.
    # The ONNX converter produces: enc.XXX and dec.XXX with dots.
    # PyTorch safetensors has: encoder.XXX and decoder.model.decoder.XXX
    def map_tensor_name(name):
        """Map HF PyTorch tensor name to math_ocr.cpp convention."""
        if name == preferred_embed_key and name == "decoder.embed_tokens.weight":
            return "dec.d.embed_tokens.weight"
        # Encoder: encoder.X.Y.Z → enc.X.Y.Z
        if name.startswith("encoder."):
            return "enc." + name[len("encoder."):]
        # Decoder: decoder.model.decoder.X → dec.d.X (matches ONNX convention)
        if name.startswith("decoder.model.decoder."):
            return "dec.d." + name[len("decoder.model.decoder."):]
        # Decoder head: decoder.lm_head.X → dec.lm_head.X
        if name.startswith("decoder.lm_head."):
            return "dec." + name[len("decoder."):]
        # Decoder output_projection: decoder.output_projection.X → dec.lm_head.X
        if name.startswith("decoder.output_projection."):
            return "dec.lm_head." + name[len("decoder.output_projection."):]
        # ONNX-style (already has enc./dec. prefix) — keep dots
        if name.startswith("enc.") or name.startswith("dec."):
            return name
        # Fallback: replace dots with underscores (legacy)
        return name.replace(".", "_").replace("/", "_").replace(":", "_")

    # Check for explicit lm_head / output_projection vs tied embeddings.
    # math_ocr.cpp natively shares dec.d.embed_tokens.weight when dec.lm_head.weight
    # is omitted, saving ~103 MB (F16) / ~206 MB (F32) for 50k-vocab checkpoints.
    has_lm_head = any("lm_head" in k or "output_projection" in k for k in weights)
    tie_word_embeddings = bool(dec_cfg.get("tie_word_embeddings", False))

    total_params = 0
    written_tensors = 0
    for name, arr in weights.items():
        if name in skip_keys:
            continue
        gguf_name = map_tensor_name(name)
        # Keep 1D tensors (LayerNorm gamma/beta, biases) in F32 even under --fp16.
        if args.fp16 and arr.ndim == 1:
            data = arr.astype(np.float32)
            t_dtype = gguf.GGMLQuantizationType.F32
        else:
            data = arr.astype(dtype_np)
            t_dtype = dtype_gguf
        total_params += data.size
        written_tensors += 1
        writer.add_tensor(gguf_name, data, raw_dtype=t_dtype)

    if not has_lm_head and preferred_embed_key:
        if tie_word_embeddings:
            print(f"Using tied lm_head via dec.d.embed_tokens.weight "
                  f"{list(weights[preferred_embed_key].shape)}")
        else:
            data = weights[preferred_embed_key].astype(dtype_np)
            total_params += data.size
            written_tensors += 1
            writer.add_tensor("dec.lm_head.weight", data, raw_dtype=dtype_gguf)
            print(f"Created tied lm_head from {preferred_embed_key} {list(data.shape)}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    output_size = Path(args.output).stat().st_size / (1024 * 1024)
    print(f"\nWritten: {args.output}")
    print(f"  Tensors: {written_tensors}")
    print(f"  Parameters: {total_params:,}")
    print(f"  File size: {output_size:.1f} MB")
    print(f"  Format: {'FP16 (1D F32)' if args.fp16 else 'FP32'}")


if __name__ == "__main__":
    main()
