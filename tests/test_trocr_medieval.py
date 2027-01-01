#!/usr/bin/env python3
"""Parity and regression tests for HTR-02 (medieval TrOCR checkpoints).

Covers both target MIT medieval TrOCR model layouts:
  1. Manicule-shaped (LaMOP/TrOCR_Manicule_2026_Latin_Medieval):
     - ViT encoder (single CLS token, no dist_token, qkv_bias=False, eps=1e-12)
     - processor_config.json with nested image_processor (ViTImageProcessor RGB)
     - Asymmetric cross-attention (enc_hidden != dec_d_model)
     - TrOCR decoder (scale_embedding=False, activation_function=gelu,
       layernorm_embedding=True, tie_word_embeddings=True, no final layer_norm)
     - generation_config.json overriding top-level decoder_start_token_id
     - RoBERTa Byte-Level BPE decoding of medieval Latin UTF-8 glyphs
  2. tridis_v2-shaped (magistermilitum/tridis_v2_HTR_historical_manuscripts):
     - ViT encoder + top-level preprocessor_config.json
     - Dual embed_tokens.weight collision (active [V, D] + stale [V_old, D])
     - Explicit output_projection.{weight, bias}

Verifies:
  - Zero-PyTorch safetensors -> GGUF conversion (F32 and --fp16 with 1D F32)
  - Encoder activation parity against independent NumPy reference
  - Exact end-to-end greedy transcription of medieval UTF-8 text (zero mojibake)
  - RGB preservation (iso-luminant rubricated ink vs parchment)
  - Runtime kill-switches CRISPEMBED_TROCR_BYTE_LEVEL_BPE=0 and CRISPEMBED_TROCR_RGB=0
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
from PIL import Image
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
CONVERTER = ROOT / "models" / "convert-trocr-to-gguf.py"
TEST_BIN = ROOT / "build" / "test-ocr-recognize"


def gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = gpt2_bytes_to_unicode()


def bpe_encode_piece(text: str) -> str:
    return "".join(B2U[b] for b in text.encode("utf-8"))


def erf_gelu(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + vec_erf(x64 / math.sqrt(2.0)))).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def mha_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, n_heads: int) -> np.ndarray:
    # q: [Tq, D], k/v: [Tk, D]
    tq, d = q.shape
    tk = k.shape[0]
    hd = d // n_heads
    qh = q.reshape(tq, n_heads, hd).transpose(1, 0, 2)  # [nh, Tq, hd]
    kh = k.reshape(tk, n_heads, hd).transpose(1, 0, 2)  # [nh, Tk, hd]
    vh = v.reshape(tk, n_heads, hd).transpose(1, 0, 2)  # [nh, Tk, hd]
    scores = np.matmul(qh, kh.transpose(0, 2, 1)) / math.sqrt(hd)
    probs = softmax(scores, axis=-1)
    out = np.matmul(probs, vh)  # [nh, Tq, hd]
    return out.transpose(1, 0, 2).reshape(tq, d)


def vit_forward_np(weights: dict, rgb_chw: np.ndarray, enc_cfg: dict) -> np.ndarray:
    H = enc_cfg["hidden_size"]
    P = enc_cfg["patch_size"]
    nh = enc_cfg["num_attention_heads"]
    eps = enc_cfg["layer_norm_eps"]
    _, img_h, img_w = rgb_chw.shape
    nph, npw = img_h // P, img_w // P

    pw = weights["encoder.embeddings.patch_embeddings.projection.weight"]  # [H, 3, P, P]
    pb = weights["encoder.embeddings.patch_embeddings.projection.bias"]
    patches = []
    for py in range(nph):
        for px in range(npw):
            patch = rgb_chw[:, py * P:(py + 1) * P, px * P:(px + 1) * P]
            patches.append(np.tensordot(pw, patch, axes=([1, 2, 3], [0, 1, 2])) + pb)
    cls = weights["encoder.embeddings.cls_token"].reshape(1, H)
    x = np.concatenate([cls, np.stack(patches, axis=0)], axis=0)
    x = x + weights["encoder.embeddings.position_embeddings"].reshape(-1, H)

    for il in range(enc_cfg["num_hidden_layers"]):
        pfx = f"encoder.encoder.layer.{il}."
        res = x
        h = layer_norm(x, weights[pfx + "layernorm_before.weight"],
                       weights[pfx + "layernorm_before.bias"], eps)
        q = h @ weights[pfx + "attention.attention.query.weight"].T
        k = h @ weights[pfx + "attention.attention.key.weight"].T
        v = h @ weights[pfx + "attention.attention.value.weight"].T
        attn = mha_np(q, k, v, nh)
        attn = attn @ weights[pfx + "attention.output.dense.weight"].T + weights[pfx + "attention.output.dense.bias"]
        x = res + attn

        res = x
        h = layer_norm(x, weights[pfx + "layernorm_after.weight"],
                       weights[pfx + "layernorm_after.bias"], eps)
        up = erf_gelu(h @ weights[pfx + "intermediate.dense.weight"].T + weights[pfx + "intermediate.dense.bias"])
        down = up @ weights[pfx + "output.dense.weight"].T + weights[pfx + "output.dense.bias"]
        x = res + down

    x = layer_norm(x, weights["encoder.layernorm.weight"], weights["encoder.layernorm.bias"], eps)
    return x.astype(np.float32)


def trocr_decode_np(weights: dict, enc_out: np.ndarray, dec_cfg: dict, start_tok: int,
                    embed_key: str, max_steps: int = 16):
    D = dec_cfg["d_model"]
    nh = dec_cfg["decoder_attention_heads"]
    nl = dec_cfg["decoder_layers"]
    eos = dec_cfg["eos_token_id"]
    pad = dec_cfg["pad_token_id"]
    eps = 1e-5

    tok_emb = weights[embed_key]
    pos_emb = weights["decoder.model.decoder.embed_positions.weight"]
    lm_w = weights.get("decoder.output_projection.weight", tok_emb)
    lm_b = weights.get("decoder.output_projection.bias", None)

    cross_k = []
    cross_v = []
    for li in range(nl):
        pfx = f"decoder.model.decoder.layers.{li}."
        cross_k.append(enc_out @ weights[pfx + "encoder_attn.k_proj.weight"].T + weights[pfx + "encoder_attn.k_proj.bias"])
        cross_v.append(enc_out @ weights[pfx + "encoder_attn.v_proj.weight"].T + weights[pfx + "encoder_attn.v_proj.bias"])

    self_k = [[] for _ in range(nl)]
    self_v = [[] for _ in range(nl)]
    tokens = [start_tok]

    for step in range(max_steps):
        tok = tokens[-1]
        x = tok_emb[tok].copy()
        if dec_cfg.get("scale_embedding", True):
            x = x * math.sqrt(D)
        x = x + pos_emb[step + 2]
        x = layer_norm(x, weights["decoder.model.decoder.layernorm_embedding.weight"],
                       weights["decoder.model.decoder.layernorm_embedding.bias"], eps)

        for li in range(nl):
            pfx = f"decoder.model.decoder.layers.{li}."
            res = x
            q = x @ weights[pfx + "self_attn.q_proj.weight"].T + weights[pfx + "self_attn.q_proj.bias"]
            k = x @ weights[pfx + "self_attn.k_proj.weight"].T + weights[pfx + "self_attn.k_proj.bias"]
            v = x @ weights[pfx + "self_attn.v_proj.weight"].T + weights[pfx + "self_attn.v_proj.bias"]
            self_k[li].append(k)
            self_v[li].append(v)
            sa = mha_np(q[None, :], np.stack(self_k[li], axis=0), np.stack(self_v[li], axis=0), nh)[0]
            sa = sa @ weights[pfx + "self_attn.out_proj.weight"].T + weights[pfx + "self_attn.out_proj.bias"]
            x = layer_norm(res + sa, weights[pfx + "self_attn_layer_norm.weight"],
                           weights[pfx + "self_attn_layer_norm.bias"], eps)

            res = x
            cq = x @ weights[pfx + "encoder_attn.q_proj.weight"].T + weights[pfx + "encoder_attn.q_proj.bias"]
            ca = mha_np(cq[None, :], cross_k[li], cross_v[li], nh)[0]
            ca = ca @ weights[pfx + "encoder_attn.out_proj.weight"].T + weights[pfx + "encoder_attn.out_proj.bias"]
            x = layer_norm(res + ca, weights[pfx + "encoder_attn_layer_norm.weight"],
                           weights[pfx + "encoder_attn_layer_norm.bias"], eps)

            res = x
            up = erf_gelu(x @ weights[pfx + "fc1.weight"].T + weights[pfx + "fc1.bias"])
            dn = up @ weights[pfx + "fc2.weight"].T + weights[pfx + "fc2.bias"]
            x = layer_norm(res + dn, weights[pfx + "final_layer_norm.weight"],
                           weights[pfx + "final_layer_norm.bias"], eps)

        logits = x @ lm_w.T
        if lm_b is not None:
            logits = logits + lm_b
        best = int(np.argmax(logits))
        if best == eos or best == pad:
            break
        tokens.append(best)
    return tokens


def build_medieval_checkpoint(
    out_dir: Path,
    *,
    seed: int,
    enc_hidden: int,
    dec_d_model: int,
    tied_head: bool,
    stale_embed_rows: int = 0,
    nested_processor_cfg: bool = True,
):
    rng = np.random.default_rng(seed)
    S, P = 32, 16
    n_patches = (S // P) * (S // P)
    n_enc_layers = 2
    n_dec_layers = 2
    enc_heads = 4
    dec_heads = 4
    enc_ff = enc_hidden * 2
    dec_ff = dec_d_model * 2
    max_pos = 32

    # Medieval Latin diplomatic phrase with combining tilde, long-s, macron, æ, ꝑ
    target_pieces = [
        "In", " p̃ncipio", " ſcriptū", " æternū", " ꝑ",
    ]
    expected_text = "".join(target_pieces)

    vocab_list = ["<s>", "<pad>", "</s>", "<unk>"]
    target_ids = []
    for piece in target_pieces:
        target_ids.append(len(vocab_list))
        vocab_list.append(bpe_encode_piece(piece))
    while len(vocab_list) < 32:
        vocab_list.append(f"tok{len(vocab_list)}")
    vocab_size = len(vocab_list)

    def randn(*shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {
        "encoder.embeddings.cls_token": randn(1, 1, enc_hidden, scale=0.1),
        "encoder.embeddings.patch_embeddings.projection.weight": randn(enc_hidden, 3, P, P, scale=0.05),
        "encoder.embeddings.patch_embeddings.projection.bias": randn(enc_hidden, scale=0.02),
        "encoder.embeddings.position_embeddings": randn(1, n_patches + 1, enc_hidden, scale=0.05),
        "encoder.layernorm.weight": np.ones(enc_hidden, dtype=np.float32),
        "encoder.layernorm.bias": np.zeros(enc_hidden, dtype=np.float32),
    }
    for il in range(n_enc_layers):
        pfx = f"encoder.encoder.layer.{il}."
        weights[pfx + "layernorm_before.weight"] = (1.0 + randn(enc_hidden, scale=0.02)).astype(np.float32)
        weights[pfx + "layernorm_before.bias"] = randn(enc_hidden, scale=0.02)
        # qkv_bias=False (no query/key/value bias)
        weights[pfx + "attention.attention.query.weight"] = randn(enc_hidden, enc_hidden)
        weights[pfx + "attention.attention.key.weight"] = randn(enc_hidden, enc_hidden)
        weights[pfx + "attention.attention.value.weight"] = randn(enc_hidden, enc_hidden)
        weights[pfx + "attention.output.dense.weight"] = randn(enc_hidden, enc_hidden)
        weights[pfx + "attention.output.dense.bias"] = randn(enc_hidden, scale=0.02)
        weights[pfx + "layernorm_after.weight"] = (1.0 + randn(enc_hidden, scale=0.02)).astype(np.float32)
        weights[pfx + "layernorm_after.bias"] = randn(enc_hidden, scale=0.02)
        weights[pfx + "intermediate.dense.weight"] = randn(enc_ff, enc_hidden)
        weights[pfx + "intermediate.dense.bias"] = randn(enc_ff, scale=0.02)
        weights[pfx + "output.dense.weight"] = randn(enc_hidden, enc_ff)
        weights[pfx + "output.dense.bias"] = randn(enc_hidden, scale=0.02)

    # Construct orthogonal unit rows in embed_tokens + pos_embed_dec so that
    # the decoder cleanly emits target_ids then eos=2 with high margin (even in FP16),
    # while still exercising every attention + FFN + cross-attention op non-trivially.
    embed_tok = randn(vocab_size, dec_d_model, scale=0.15)
    pos_emb = randn(max_pos + 2, dec_d_model, scale=0.05)

    # Assign distinct orthogonal basis directions to the target tokens & EOS
    # and steer step k's positional embedding toward target_ids[k] (and EOS after).
    seq_plan = target_ids + [2]  # 2 = </s>
    for idx, tid in enumerate(seq_plan):
        basis = np.zeros(dec_d_model, dtype=np.float32)
        basis[idx * 4:(idx + 1) * 4] = 2.0
        embed_tok[tid] = basis
        # Step `idx` reads pos_emb[idx + 2]
        pos_emb[idx + 2] = basis * 4.0

    embed_key = "decoder.embed_tokens.weight" if stale_embed_rows > 0 else "decoder.model.decoder.embed_tokens.weight"
    weights[embed_key] = embed_tok
    if stale_embed_rows > 0:
        # Stale mismatched embedding table (like tridis_v2's 50265-row relic)
        weights["decoder.model.decoder.embed_tokens.weight"] = randn(stale_embed_rows, dec_d_model, scale=0.02)

    weights["decoder.model.decoder.embed_positions.weight"] = pos_emb
    weights["decoder.model.decoder.layernorm_embedding.weight"] = np.ones(dec_d_model, dtype=np.float32)
    weights["decoder.model.decoder.layernorm_embedding.bias"] = np.zeros(dec_d_model, dtype=np.float32)

    for li in range(n_dec_layers):
        pfx = f"decoder.model.decoder.layers.{li}."
        # Keep residual dominant so pos/token basis direction survives cleanly, while
        # non-zero attention/cross-attn/FFN weights still actively contribute.
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                     "encoder_attn.q_proj", "encoder_attn.out_proj"):
            weights[pfx + name + ".weight"] = randn(dec_d_model, dec_d_model, scale=0.04)
            weights[pfx + name + ".bias"] = randn(dec_d_model, scale=0.01)
        for name in ("encoder_attn.k_proj", "encoder_attn.v_proj"):
            weights[pfx + name + ".weight"] = randn(dec_d_model, enc_hidden, scale=0.04)
            weights[pfx + name + ".bias"] = randn(dec_d_model, scale=0.01)
        weights[pfx + "self_attn_layer_norm.weight"] = np.ones(dec_d_model, dtype=np.float32)
        weights[pfx + "self_attn_layer_norm.bias"] = np.zeros(dec_d_model, dtype=np.float32)
        weights[pfx + "encoder_attn_layer_norm.weight"] = np.ones(dec_d_model, dtype=np.float32)
        weights[pfx + "encoder_attn_layer_norm.bias"] = np.zeros(dec_d_model, dtype=np.float32)
        weights[pfx + "fc1.weight"] = randn(dec_ff, dec_d_model, scale=0.04)
        weights[pfx + "fc1.bias"] = randn(dec_ff, scale=0.01)
        weights[pfx + "fc2.weight"] = randn(dec_d_model, dec_ff, scale=0.04)
        weights[pfx + "fc2.bias"] = randn(dec_d_model, scale=0.01)
        weights[pfx + "final_layer_norm.weight"] = np.ones(dec_d_model, dtype=np.float32)
        weights[pfx + "final_layer_norm.bias"] = np.zeros(dec_d_model, dtype=np.float32)

    if not tied_head:
        weights["decoder.output_projection.weight"] = embed_tok.copy()
        lm_b = np.zeros(vocab_size, dtype=np.float32)
        lm_b[1] = -2.0  # penalize pad
        weights["decoder.output_projection.bias"] = lm_b

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out_dir / "model.safetensors"))

    enc_cfg = {
        "model_type": "vit",
        "num_hidden_layers": n_enc_layers,
        "num_attention_heads": enc_heads,
        "hidden_size": enc_hidden,
        "intermediate_size": enc_ff,
        "image_size": S,
        "patch_size": P,
        "num_channels": 3,
        "qkv_bias": False,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
    }
    dec_cfg = {
        "model_type": "trocr",
        "decoder_layers": n_dec_layers,
        "decoder_attention_heads": dec_heads,
        "d_model": dec_d_model,
        "decoder_ffn_dim": dec_ff,
        "cross_attention_hidden_size": enc_hidden,
        "vocab_size": vocab_size,
        "max_position_embeddings": max_pos,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
        "scale_embedding": False,
        "activation_function": "gelu",
        "layernorm_embedding": True,
        "tie_word_embeddings": True,
    }
    # Match real Manicule & tridis_v2 when top_start_token is set (0 overrides
    # base decoder/generation_config 2); when None, fall back to decoder (2).
    config = {
        "architectures": ["VisionEncoderDecoderModel"],
        "model_type": "vision-encoder-decoder",
        "eos_token_id": 2,
        "pad_token_id": 1,
        "encoder": enc_cfg,
        "decoder": dec_cfg,
    }
    if stale_embed_rows == 0:
        config["decoder_start_token_id"] = 0
    expected_start_tok = 0 if stale_embed_rows == 0 else 2
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
    }, indent=2))

    proc_inner = {
        "image_processor_type": "ViTImageProcessor",
        "do_resize": True,
        "size": {"height": S, "width": S},
        "resample": 2,
        "do_rescale": True,
        "do_normalize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    if nested_processor_cfg:
        (out_dir / "processor_config.json").write_text(json.dumps({
            "processor_class": "TrOCRProcessor",
            "image_processor": proc_inner,
        }, indent=2))
    else:
        (out_dir / "preprocessor_config.json").write_text(json.dumps(proc_inner, indent=2))

    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": {tok: i for i, tok in enumerate(vocab_list)},
            "merges": [],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True},
        "added_tokens": [
            {"id": 0, "content": "<s>", "special": True},
            {"id": 1, "content": "<pad>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
            {"id": 3, "content": "<unk>", "special": True},
        ],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2))

    return weights, enc_cfg, dec_cfg, embed_key, expected_text, target_ids, expected_start_tok


def run_test_case(name: str, tmp: Path, **kwargs):
    print(f"\n=== Case: {name} ===")
    ckpt_dir = tmp / name
    weights, enc_cfg, dec_cfg, embed_key, expected_text, target_ids, expected_start_tok = (
        build_medieval_checkpoint(ckpt_dir, **kwargs)
    )

    # Create a 32x32 RGB test image (exact encoder size -> identity resize)
    S = enc_cfg["image_size"]
    rng = np.random.default_rng(1234)
    img_arr = rng.integers(30, 230, size=(S, S, 3), dtype=np.uint8)
    img_path = tmp / f"{name}.png"
    Image.fromarray(img_arr, mode="RGB").save(img_path)

    # Reference NumPy forward pass on exact normalized RGB
    rgb_chw = (img_arr.astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    ref_enc = vit_forward_np(weights, rgb_chw, enc_cfg)
    ref_tokens = trocr_decode_np(weights, ref_enc, dec_cfg, start_tok=expected_start_tok, embed_key=embed_key)
    assert ref_tokens[1:] == target_ids, f"Ref decode mismatch: {ref_tokens[1:]} != {target_ids}"

    for fp16 in (False, True):
        tag = "f16" if fp16 else "f32"
        gguf_path = tmp / f"{name}-{tag}.gguf"
        cmd = [
            sys.executable, str(CONVERTER),
            "--model-dir", str(ckpt_dir),
            "--output", str(gguf_path),
            "--license", "MIT",
            "--source", f"synthetic/{name}",
        ]
        if fp16:
            cmd.append("--fp16")
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)

        # Verify GGUF metadata & tensor layout
        reader = gguf.GGUFReader(str(gguf_path))
        kv = {k: v.contents() for k, v in reader.fields.items()}
        assert kv["decoder.scale_embedding"] is False, f"scale_embedding wrong: {kv.get('decoder.scale_embedding')}"
        assert kv["decoder.activation_function"] == "gelu"
        assert kv["decoder.decoder_start_token_id"] == expected_start_tok
        assert kv["trocr.byte_level_bpe"] is True
        assert kv["tokenizer.ggml.model"] == "gpt2"
        assert kv["encoder.rgb_input"] is True
        # preprocessor_config.json in the synthetic case ships resample: 2
        # (Pillow bilinear), the value the medieval-data cards use.
        assert kv["encoder.resample"] == 2, f"resample wrong: {kv.get('encoder.resample')}"
        assert abs(kv["encoder.layer_norm_eps"] - 1e-12) < 1e-15
        assert abs(kv["decoder.layer_norm_eps"] - 1e-5) < 1e-9
        assert kv["general.license"] == "MIT"

        tensor_map = {t.name: t for t in reader.tensors}
        assert "dec.d.embed_tokens.weight" in tensor_map
        # gguf stores ne in reverse (column-major): ne[1] == vocab_size
        assert tensor_map["dec.d.embed_tokens.weight"].shape[1] == dec_cfg["vocab_size"], (
            f"embed_tokens wrong shape: {tensor_map['dec.d.embed_tokens.weight'].shape}"
        )
        if kwargs["tied_head"]:
            assert "dec.lm_head.weight" not in tensor_map, "Tied lm_head should not be duplicated"
        else:
            assert "dec.lm_head.weight" in tensor_map
            assert "dec.lm_head.bias" in tensor_map

        if fp16:
            # Verify 1D tensors stayed F32 while 2D weights became F16
            assert tensor_map["enc.layernorm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
            assert tensor_map["dec.d.embed_tokens.weight"].tensor_type == gguf.GGMLQuantizationType.F16

        # Run native C++ binary & dump encoder activations
        enc_dump = tmp / f"{name}-{tag}-enc.bin"
        env = os.environ.copy()
        env["MATH_OCR_FORCE_CPU"] = "1"
        env["MATH_OCR_DUMP_ENC"] = str(enc_dump)
        run = subprocess.run([str(TEST_BIN), str(gguf_path), str(img_path)],
                             capture_output=True, text=True, env=env, check=True)
        assert "bpe=1 rgb=1" in run.stderr, f"Expected bpe=1 rgb=1 in stderr:\n{run.stderr}"

        cpp_enc = np.fromfile(str(enc_dump), dtype=np.float32).reshape(ref_enc.shape)
        cos = float(np.dot(cpp_enc.ravel(), ref_enc.ravel()) /
                    (np.linalg.norm(cpp_enc) * np.linalg.norm(ref_enc) + 1e-12))
        max_abs = float(np.max(np.abs(cpp_enc - ref_enc)))
        print(f"  [{tag}] enc parity: cos={cos:.7f}, max_abs={max_abs:.2e}")
        if not fp16:
            assert cos >= 0.99999, f"F32 encoder cos too low: {cos}"
            assert max_abs < 1e-4, f"F32 encoder max_abs too high: {max_abs}"
        else:
            assert cos >= 0.999, f"F16 encoder cos too low: {cos}"

        # Extract recognized UTF-8 text from stdout
        expected_line = f'  "{expected_text}"'
        assert expected_line in run.stdout, (
            f"[{tag}] Expected UTF-8 text {expected_line!r} not in stdout:\n{run.stdout}"
        )
        print(f"  [{tag}] decoded UTF-8 EXACT: {expected_text!r}")

    # Verify kill-switches on the F32 GGUF
    gguf_f32 = tmp / f"{name}-f32.gguf"
    env_nobpe = os.environ.copy()
    env_nobpe["MATH_OCR_FORCE_CPU"] = "1"
    env_nobpe["CRISPEMBED_TROCR_BYTE_LEVEL_BPE"] = "0"
    run_nobpe = subprocess.run([str(TEST_BIN), str(gguf_f32), str(img_path)],
                               capture_output=True, text=True, env=env_nobpe, check=True)
    assert "bpe=0 rgb=1" in run_nobpe.stderr
    assert f'  "{expected_text}"' not in run_nobpe.stdout, (
        "CRISPEMBED_TROCR_BYTE_LEVEL_BPE=0 should disable byte-level UTF-8 decoding"
    )
    print("  [kill-switch] CRISPEMBED_TROCR_BYTE_LEVEL_BPE=0 verified")

    # Verify RGB preservation vs CRISPEMBED_TROCR_RGB=0 using an iso-luminant
    # rubricated-ink image (R=255,G=0,B=0 vs R=0,G=130,B=0 have ~same luma ~76,
    # whereas RGB channels differ massively).
    iso = np.zeros((S, S, 3), dtype=np.uint8)
    iso[:, :S // 2] = [255, 0, 0]   # luma = 76.245
    iso[:, S // 2:] = [0, 130, 0]   # luma = 76.310
    iso_path = tmp / f"{name}-iso.png"
    Image.fromarray(iso, mode="RGB").save(iso_path)

    enc_rgb = tmp / f"{name}-iso-rgb.bin"
    enc_gray = tmp / f"{name}-iso-gray.bin"
    env_rgb = os.environ.copy()
    env_rgb["MATH_OCR_FORCE_CPU"] = "1"
    env_rgb["MATH_OCR_DUMP_ENC"] = str(enc_rgb)
    subprocess.run([str(TEST_BIN), str(gguf_f32), str(iso_path)],
                   capture_output=True, text=True, env=env_rgb, check=True)

    env_gray = os.environ.copy()
    env_gray["MATH_OCR_FORCE_CPU"] = "1"
    env_gray["CRISPEMBED_TROCR_RGB"] = "0"
    env_gray["MATH_OCR_DUMP_ENC"] = str(enc_gray)
    r_gray = subprocess.run([str(TEST_BIN), str(gguf_f32), str(iso_path)],
                            capture_output=True, text=True, env=env_gray, check=True)
    assert "bpe=1 rgb=0" in r_gray.stderr
    a_rgb = np.fromfile(str(enc_rgb), dtype=np.float32)
    a_gray = np.fromfile(str(enc_gray), dtype=np.float32)
    diff = float(np.max(np.abs(a_rgb - a_gray)))
    assert diff > 0.05, f"Expected RGB path to distinguish iso-luminant red/green (diff={diff})"
    print(f"  [RGB preservation] iso-luminant max_abs(rgb - gray) = {diff:.4f} (PASS)")




class MedievalTrocrLane(unittest.TestCase):
    """Offline wiring/evidence checks for the HTR-11 medieval-data TrOCR lane."""

    MODELS = ("base", "print", "textualis")

    def test_converter_resample_metadata(self):
        conv = (ROOT / "models" / "convert-trocr-to-gguf.py").read_text()
        for key in ('if "resample" in proc_cfg and proc_cfg["resample"] is not None:',
                    'writer.add_uint32("encoder.resample", int(proc_cfg["resample"]))',
                    'pick_special_id("decoder_start_token_id", 2)',
                    'pick_special_id("eos_token_id", 2)',
                    'pick_special_id("pad_token_id", 1)',
                    'writer.add_bool("encoder.rgb_input", True)',
                    'writer.add_bool("trocr.byte_level_bpe", True)',
                    'writer.add_string("tokenizer.ggml.model", "gpt2")'):
            self.assertIn(key, conv)

    def test_runtime_contract(self):
        runtime = (ROOT / "src" / "math_ocr.cpp").read_text()
        for key in ("image_preproc::resize_bilinear_pil_u8_hwc",
                    'core_gguf::kv_u32(gctx, "encoder.resample", 3)',
                    "sanitize_utf8(out)",
                    "math_ocr_diff(math_ocr_context * ctx, const char * ref_path)",
                    '"step%zu_logits"', '"step%zu_dec%d"',
                    "diff_capture = core_env::value(\"MATH_OCR_DIFF_REF\") != nullptr"):
            self.assertIn(key, runtime)
        header = (ROOT / "src" / "math_ocr.h").read_text()
        self.assertIn("int math_ocr_diff(math_ocr_context * ctx, const char * ref_path);", header)
        pre_h = (ROOT / "src" / "image_preprocess.h").read_text()
        pre_c = (ROOT / "src" / "image_preprocess.cpp").read_text()
        self.assertIn("void resize_bilinear_pil_u8_hwc(", pre_h)
        self.assertIn("pil_bilinear_filter", pre_c)
        self.assertIn("resize_pil_u8_hwc(", pre_c)
        resize_test = (ROOT / "tests" / "test_pil_resize.cpp").read_text()
        for key in ("kBilinear5x5", "kBilinear7x4", "kBilinear16x16", "check_bilinear",
                    "resize_bilinear_pil_u8_hwc"):
            self.assertIn(key, resize_test)

    def test_diff_harness_and_tools(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("add_executable(test-trocr-diff tests/test_trocr_diff.cpp)", cmake)
        driver = (ROOT / "tests" / "test_trocr_diff.cpp").read_text()
        for key in ("setenv(\"MATH_OCR_DIFF_REF\"", "math_ocr_recognize_raw", "math_ocr_diff(ctx, argv[2])",
                    "core_util::clean_exit"):
            self.assertIn(key, driver)
        dumper = (ROOT / "tools" / "dump_trocr_medieval_reference.py").read_text()
        for key in ("VisionEncoderDecoderModel", "TrOCRProcessor", "register_forward_hook",
                    "enc_layer_{i}", "step{s}_logits", "step{s}_dec{i}", "cross_k_{i}", "trocr.decoded",
                    "trocr.tokens", "--output-dir", "model.generate"):
            self.assertIn(key, dumper)
        sweep = (ROOT / "tools" / "sweep_trocr_medieval_quant.py").read_text()
        for key in ("test-trocr-diff", "stage_fail_stages", "tensor_types", "--local-cache"):
            self.assertIn(key, sweep)
        bench = (ROOT / "tools" / "bench_trocr_medieval_panel.py").read_text()
        for key in ("NFKC", "levenshtein", "cer_norm_micro", "Recognized text", "errors=\"replace\""):
            self.assertIn(key, bench)

    def test_results_and_evidence_files(self):
        base_dir = ROOT / "tests" / "results" / "trocr-medieval" / "20270101"
        for model in self.MODELS:
            for dt in ("f32", "f16"):
                text = (base_dir / f"stage-parity-{model}-{dt}.txt").read_text()
                self.assertNotIn(" FAIL", text)
                self.assertIn("input_image", text)
                self.assertIn("cos_min=1.0000000", text)
                self.assertIn("decoded_vs_ref", text)
                self.assertIn("tokens_vs_ref", text)
                self.assertRegex(text, r"logits_argmax\s+mismatches=0/\d+ PASS")
            manifest = json.loads((base_dir / f"cer-panel-manifest-{model}.json").read_text())
            self.assertEqual(manifest["dataset"], "CATMuS/medieval")
            self.assertEqual(manifest["dataset_revision"], "e11965909ba89dea89476f665fc4d8541b0bf7a1")
            self.assertEqual(manifest["dataset_license"], "cc-by-4.0")
            self.assertEqual(manifest["split"], "test")
            self.assertEqual(len(manifest["rows"]), 60)
            panel = json.loads((base_dir / f"cer-panel-{model}-f16.json").read_text())
            self.assertEqual(panel["lines"], 60)
            a = panel["aggregate"]
            self.assertGreater(a["cer_norm_micro"], 0.05)
            self.assertLess(a["cer_norm_micro"], 0.25)
            self.assertTrue(0 < a["exact_norm"] < 60)
            sweep = json.loads((base_dir / f"quant-sweep-{model}.json").read_text())
            self.assertIn("q8_0", sweep["recipes"])
            self.assertEqual(sweep["recipes"]["f16"]["summary"]["lines_exact"], 3)
            self.assertEqual(sweep["recipes"]["f16"]["summary"]["argmax_mismatches"], 0)
            self.assertIn("recommendation", sweep)
        fixture = json.loads((ROOT / "tests" / "data" / "trocr-medieval" / "fixture.json").read_text())
        for model in self.MODELS:
            row = fixture["fixtures"][model]
            self.assertEqual(row["dataset"], "CATMuS/medieval")
            self.assertEqual(row["dataset_license"], "cc-by-4.0")
            self.assertTrue((ROOT / "tests" / "data" / "trocr-medieval" / row["image_file"]).exists())
        doc = (ROOT / "docs" / "trocr-medieval.md").read_text()
        for key in ("crispembed-diff", "crispembed-quantize", "quant-sweep.json", "argmax", "0.0835",
                    "0.1810", "0.1320", "resample", "CATMuS/medieval", "CC-BY-4.0"):
            self.assertIn(key, doc)


    def test_publication_records_and_registry(self):
        base_dir = ROOT / "tests" / "results" / "trocr-medieval" / "20270101"
        combined = json.loads((base_dir / "publish.json").read_text())
        mm = re.sub(r'"\s*\n\s*"', '', (ROOT / "examples" / "cli" / "model_mgr.cpp").read_text())
        hashes = (ROOT / "examples" / "cli" / "model_hashes.h").read_text()
        for model in self.MODELS:
            rec = json.loads((base_dir / f"publish-{model}.json").read_text())
            self.assertEqual(rec["destination"], f"cstr/trocr-medieval-{model}-GGUF")
            self.assertEqual(rec["upstream"], f"medieval-data/trocr-medieval-{model}")
            self.assertEqual(rec["upstream_license"], "mit")
            self.assertEqual(rec["base_model"], "microsoft/trocr-base-handwritten")
            self.assertEqual(rec["training_dataset"]["license"], "cc-by-4.0")
            self.assertRegex(rec["hub_revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(rec["private_during_upload"])
            self.assertEqual(rec["visibility_after_checks"], "public")
            self.assertTrue(rec["q8_0_reproducible_from_f16"])
            self.assertIn(f"trocr-medieval-{model}", combined["repositories"])
            for tag in ("f16", "q8_0"):
                f = rec["files"][tag]
                self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
                url = f"https://huggingface.co/{rec['destination']}/resolve/{rec['hub_revision']}/{f['filename']}"
                self.assertIn(f'{{ "{url}",\n      "{f["sha256"]}" }}', hashes)
                self.assertIn(url, mm)
            for alias in (f"trocr-medieval-{model}", f"trocr-medieval-{model}-f16", f"trocr-medieval-{model}-q8_0"):
                self.assertIn(f'{{ "{alias}",', mm)
            self.assertTrue((ROOT / "tests" / "data" / "trocr-medieval" / f"{model}-panel000.png").exists())
        doc = (ROOT / "docs" / "trocr-medieval.md").read_text()
        for model in self.MODELS:
            self.assertIn(f"cstr/trocr-medieval-{model}-GGUF", doc)
        readme = (ROOT / "README.md").read_text()
        self.assertIn("**TrOCR medieval**", readme)
        plan = (ROOT / "PLAN.md").read_text()
        self.assertIn("HTR-11 |", plan)
        self.assertIn("HTR-07 | Blocked, licence gate", plan)
        history = (ROOT / "HISTORY.md").read_text()
        self.assertIn("medieval-data TrOCR medieval-script recognizers", history)

def main():
    if not TEST_BIN.exists():
        print(f"ERROR: {TEST_BIN} not found; build target test-ocr-recognize first", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="trocr_medieval_") as td:
        tmp = Path(td)
        run_test_case(
            "manicule_shape",
            tmp,
            seed=42,
            enc_hidden=48,
            dec_d_model=64,  # asymmetric cross-attention (like 768 -> 1024)
            tied_head=True,
            stale_embed_rows=0,
            nested_processor_cfg=True,
        )
        run_test_case(
            "tridis_v2_shape",
            tmp,
            seed=99,
            enc_hidden=64,
            dec_d_model=64,
            tied_head=False,
            stale_embed_rows=100,  # stale table collision (like 50265 vs 8000)
            nested_processor_cfg=False,
        )

    print("\nALL HTR-02 MEDIEVAL TrOCR PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
