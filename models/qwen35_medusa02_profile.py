"""ENC-PSL/Medusa0.2Line-4B (CC-BY-4.0) Qwen3.5-4B line-level medieval HTR profile.

Zero-PyTorch schema validation and streaming BF16/F16/F32 safetensors reader for
converting ENC-PSL/Medusa0.2Line-4B into CrispEmbed's qwen35_ocr format 7 GGUF.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:  # Metadata checks run without numpy; only the tensor reader needs it.
    import numpy as np

MODEL = "ENC-PSL/Medusa0.2Line-4B"
REVISION = "2e891246c709976eb8fd90274932d1f08debcb15"
PROFILE = "medusa02-4b"
FORMAT_VERSION = 7
LICENSE = "CC-BY-4.0"

DEFAULT_PROMPT = (
    "Transcribe the handwritten text in this line image.\n"
    "Output ONLY the transcription."
)

# Official processor_config.json uses shortest_edge=65536; README recommends
# max_pixels=401408 for line crops (runtime fits oversized lines to the 1024-patch bound).
IMAGE_MIN_PIXELS = 65536
IMAGE_MAX_PIXELS = 401408
PRIMARY_EOS_ID = 248046
GENERATION_EOS_ID = 248044
STOP_TOKEN_IDS = [248044, 248046]
TENSOR_COUNT = 723

MISSING_FILES = ["preprocessor_config.json"]
METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)

EXPECTED_PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def expected_profile() -> dict:
    return {
        "name": PROFILE,
        "format_version": FORMAT_VERSION,
        "source_model": MODEL,
        "source_revision": REVISION,
        "license": LICENSE,
        "prompt_order": "text-first",
        "default_prompt": DEFAULT_PROMPT,
        "generation": {
            "eos_token_id": GENERATION_EOS_ID,
            "pad_token_id": GENERATION_EOS_ID,
            "use_cache": True,
        },
        "primary_eos": PRIMARY_EOS_ID,
        "stop_ids": list(STOP_TOKEN_IDS),
        "missing_source_files": list(MISSING_FILES),
        "image_min_pixels": IMAGE_MIN_PIXELS,
        "image_max_pixels": IMAGE_MAX_PIXELS,
        "native_patch_limit": 1024,
        "native_context_limit": 4096,
    }


def load_profile(model_dir, source_model: str, source_revision: str) -> dict:
    if source_model != MODEL or source_revision != REVISION:
        raise ValueError(
            f"Medusa0.2Line-4B export requires {MODEL}@{REVISION}"
        )
    root = Path(model_dir)
    for name in METADATA_FILES:
        if not (root / name).is_file():
            raise ValueError(f"Missing required Medusa0.2Line-4B metadata file: {name}")
    return expected_profile()


def validate_config(config: dict, profile: dict | None = None) -> tuple[dict, dict]:
    if profile is not None:
        if (
            profile.get("name") != PROFILE
            or profile.get("format_version") != FORMAT_VERSION
            or profile.get("source_model") != MODEL
            or profile.get("source_revision") != REVISION
        ):
            raise ValueError("Medusa0.2Line-4B profile identity differs")
    return validate_dense(config, small=False)


def validate_dense(config: dict, *, small: bool):
    if config.get("model_type") != "qwen3_5":
        raise ValueError("Dense Qwen3.5 expects model_type == 'qwen3_5'")
    text = config.get("text_config") or {}
    vision = config.get("vision_config") or {}
    if not bool(config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))):
        raise ValueError("Dense Qwen3.5 expects tie_word_embeddings == true")
    expected_text = {
        "hidden_size": 2560,
        "intermediate_size": 9216,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 248320,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    if small:
        expected_text.update(hidden_size=2048, intermediate_size=6144, num_hidden_layers=24,
                             num_attention_heads=8, num_key_value_heads=2, linear_num_value_heads=16)
    for key, val in expected_text.items():
        if text.get(key) != val:
            raise ValueError(f"Dense Qwen3.5 text_config.{key} mismatch: {text.get(key)!r} != {val!r}")
    if text.get("hidden_act") != "silu" or not text.get("attn_output_gate", False):
        raise ValueError("Dense Qwen3.5 expects SiLU MLP and gated full attention")
    if abs(float(text.get("rms_norm_eps", 0.0)) - 1e-6) > 1e-12:
        raise ValueError("Dense Qwen3.5 expects rms_norm_eps == 1e-6")
    expected_layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(expected_text["num_hidden_layers"])
    ]
    if text.get("layer_types") != expected_layer_types:
        raise ValueError("Dense Qwen3.5 layer_types schedule differs")
    rope = text.get("rope_parameters") or {}
    if (
        not rope.get("mrope_interleaved", False)
        or rope.get("mrope_section") != [11, 11, 10]
        or abs(float(rope.get("partial_rotary_factor", 0.0)) - 0.25) > 1e-9
        or abs(float(rope.get("rope_theta", 0.0)) - 10000000.0) > 1e-3
    ):
        raise ValueError("Dense Qwen3.5 rope_parameters differ")
    expected_vision = {
        "depth": 24,
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_heads": 16,
        "out_hidden_size": expected_text["hidden_size"],
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 2304,
        "in_channels": 3,
    }
    for key, val in expected_vision.items():
        if vision.get(key) != val:
            raise ValueError(f"Dense Qwen3.5 vision_config.{key} mismatch: {vision.get(key)!r} != {val!r}")
    if vision.get("hidden_act") != "gelu_pytorch_tanh":
        raise ValueError("Dense Qwen3.5 expects vision hidden_act == 'gelu_pytorch_tanh'")
    return text, vision


def expected_tensor_schema(config: dict) -> dict[str, list[int]]:
    """Derive the exact 723-tensor Qwen3.5-4B checkpoint schema from config.json."""
    return dense_schema(*validate_config(config))


def dense_schema(text, vision):

    h = text["hidden_size"]
    ffn = text["intermediate_size"]
    vocab = text["vocab_size"]
    qh = text["num_attention_heads"]
    kh = text["num_key_value_heads"]
    hd = text["head_dim"]
    lkh = text["linear_num_key_heads"]
    lvh = text["linear_num_value_heads"]
    lkd = text["linear_key_head_dim"]
    lvd = text["linear_value_head_dim"]
    conv_k = text["linear_conv_kernel_dim"]
    lin_ch = 2 * lkh * lkd + lvh * lvd
    lin_v = lvh * lvd

    schema: dict[str, list[int]] = {
        "model.language_model.embed_tokens.weight": [vocab, h],
        "model.language_model.norm.weight": [h],
    }
    for i, kind in enumerate(text["layer_types"]):
        p = f"model.language_model.layers.{i}."
        schema[p + "input_layernorm.weight"] = [h]
        schema[p + "post_attention_layernorm.weight"] = [h]
        schema[p + "mlp.gate_proj.weight"] = [ffn, h]
        schema[p + "mlp.up_proj.weight"] = [ffn, h]
        schema[p + "mlp.down_proj.weight"] = [h, ffn]
        if kind == "full_attention":
            schema[p + "self_attn.q_proj.weight"] = [2 * qh * hd, h]
            schema[p + "self_attn.k_proj.weight"] = [kh * hd, h]
            schema[p + "self_attn.v_proj.weight"] = [kh * hd, h]
            schema[p + "self_attn.o_proj.weight"] = [h, qh * hd]
            schema[p + "self_attn.q_norm.weight"] = [hd]
            schema[p + "self_attn.k_norm.weight"] = [hd]
        else:
            schema[p + "linear_attn.in_proj_qkv.weight"] = [lin_ch, h]
            schema[p + "linear_attn.in_proj_z.weight"] = [lin_v, h]
            schema[p + "linear_attn.in_proj_a.weight"] = [lvh, h]
            schema[p + "linear_attn.in_proj_b.weight"] = [lvh, h]
            schema[p + "linear_attn.out_proj.weight"] = [h, lin_v]
            schema[p + "linear_attn.conv1d.weight"] = [lin_ch, 1, conv_k]
            schema[p + "linear_attn.A_log"] = [lvh]
            schema[p + "linear_attn.dt_bias"] = [lvh]
            schema[p + "linear_attn.norm.weight"] = [lvd]

    vh = vision["hidden_size"]
    vffn = vision["intermediate_size"]
    vout = vision["out_hidden_size"]
    merge = vision["spatial_merge_size"]
    merged = vh * merge * merge
    schema["model.visual.patch_embed.proj.weight"] = [
        vh,
        vision["in_channels"],
        vision["temporal_patch_size"],
        vision["patch_size"],
        vision["patch_size"],
    ]
    schema["model.visual.patch_embed.proj.bias"] = [vh]
    schema["model.visual.pos_embed.weight"] = [vision["num_position_embeddings"], vh]
    schema["model.visual.merger.norm.weight"] = [vh]
    schema["model.visual.merger.norm.bias"] = [vh]
    schema["model.visual.merger.linear_fc1.weight"] = [merged, merged]
    schema["model.visual.merger.linear_fc1.bias"] = [merged]
    schema["model.visual.merger.linear_fc2.weight"] = [vout, merged]
    schema["model.visual.merger.linear_fc2.bias"] = [vout]
    for i in range(vision["depth"]):
        p = f"model.visual.blocks.{i}."
        schema[p + "norm1.weight"] = [vh]
        schema[p + "norm1.bias"] = [vh]
        schema[p + "norm2.weight"] = [vh]
        schema[p + "norm2.bias"] = [vh]
        schema[p + "attn.qkv.weight"] = [3 * vh, vh]
        schema[p + "attn.qkv.bias"] = [3 * vh]
        schema[p + "attn.proj.weight"] = [vh, vh]
        schema[p + "attn.proj.bias"] = [vh]
        schema[p + "mlp.linear_fc1.weight"] = [vffn, vh]
        schema[p + "mlp.linear_fc1.bias"] = [vffn]
        schema[p + "mlp.linear_fc2.weight"] = [vh, vffn]
        schema[p + "mlp.linear_fc2.bias"] = [vh]

    count = 617 if h == 2048 else TENSOR_COUNT
    if len(schema) != count:
        raise ValueError(f"Expected {count} tensors, got {len(schema)}")
    return schema


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Read a safetensors header without PyTorch."""
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr, 8 + hdr_len


def iter_safetensors_f32(path: Path) -> Iterator[tuple[str, str, list[int], np.ndarray]]:
    """Stream tensors from a safetensors file as contiguous float32 numpy arrays (supports BF16/F16/F32)."""
    import numpy as np

    hdr, data_start = read_safetensors_header(path)
    with path.open("rb") as f:
        for name in sorted(hdr.keys()):
            info = hdr[name]
            dtype_str = info["dtype"]
            shape = list(info["shape"])
            start, end = info["data_offsets"]
            nbytes = end - start
            f.seek(data_start + start)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"Truncated safetensors payload for {name}")
            numel = math.prod(shape) if shape else 1
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2", count=numel)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2", count=numel).astype(np.float32).reshape(shape)
            elif dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4", count=numel).copy().reshape(shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
            yield name, dtype_str, shape, arr
