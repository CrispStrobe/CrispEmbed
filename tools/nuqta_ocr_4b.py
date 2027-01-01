#!/usr/bin/env python3
"""Check the frozen original Nuqta 4B layout without allocating its weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from nuqta_ocr_dump import check, digest, profile

REVISION = "fc8aea831e4280bbe6bd34418ad7d4bcd321e516"
FILES = {
    "config.json": "6d8620721770f1d278df98de6c944977f281cabe1d06b9d398da848b980038f2",
    "generation_config.json": "62f6ad912b18879a5436ba962d02a83d574bc8d7c32e61918e05a029e2315086",
    "model.safetensors.index.json": "56e0e421b4fd4bd4e992f4447ccace08ad077cf91f26411cfb62febab1d8424c",
    "processor_config.json": "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    "tokenizer.json": "6f32ce20dc35f57a7f9ad1eac03525bd7d30f9df8cea6507e958279cc3657706",
    "tokenizer_config.json": "09564f0b57b433b55d536630be3044b4183dbe04d0cbc7b1e9b1154db3671b0b",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}
# File size and upstream LFS digest, followed by the pinned header size
# and digest. A header includes the little-endian eight-byte length.
WEIGHTS = {
    "model.safetensors": (9508562096, "486c438b0f9c5d27d16e4a26cef91d158f22a2b7047a54d33eb068a7f2c0f38c",
                          92336, "4a7950aefd99aa075d4a5c73b9ebaa785710ab11008ca5fc3c0d05d5214cfd7c"),
    "mtp.safetensors": (241200736, "e5fc485d419f2c554169c1fc441f57a1a45a50673bdb4e41d3dd0261b21abe7c",
                        1632, "44fbaa957b36cc996e20061151f857a798840f3f31e8e05162fd51e44036fc80"),
}


def inventory(raw, size, names):
    if len(raw) < 8 or int.from_bytes(raw[:8], "little") != len(raw) - 8:
        raise ValueError("Invalid header size")
    tensors = json.loads(raw[8:])
    tensors.pop("__metadata__", None)
    if not tensors or set(tensors) != names:
        raise ValueError("Index and header disagree")
    end = 0
    for tensor in sorted(tensors.values(), key=lambda t: t["data_offsets"][0]):
        shape = tensor["shape"]
        if (tensor["dtype"] != "BF16" or not shape or any(type(d) is not int or d < 1 for d in shape)
                or tensor["data_offsets"] != [end, end + math.prod(shape) * 2]):
            raise ValueError("Invalid BF16 tensor layout")
        end = tensor["data_offsets"][1]
    if end + len(raw) != size:
        raise ValueError("Wrong payload size")
    return {k: v["shape"] for k, v in tensors.items()}


def headers(root, headers_only):
    check(root, FILES)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if set(index.values()) != set(WEIGHTS):
        raise ValueError("Unrecognized checkpoint shard")
    result = {}
    for name, (size, expected, length, pin) in WEIGHTS.items():
        path = root / (name + ".header" if headers_only else name)
        if path.stat().st_size != (length if headers_only else size):
            raise ValueError(f"Wrong size for {name}")
        with path.open("rb") as stream:
            raw = stream.read(length)
        if hashlib.sha256(raw).hexdigest() != pin or (not headers_only and digest(path) != expected):
            raise ValueError(f"Pin mismatch for {name}")
        result[name] = inventory(raw, size, {k for k, v in index.items() if v == name})
    return result


def rendered_prompt(root):
    from transformers import AutoProcessor
    check(root, FILES)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": profile.PROMPT}]}]
    return processor.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)


def inspect(root, headers_only=False):
    import torch
    import transformers
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    layout = headers(root, headers_only)
    main, mtp = layout["model.safetensors"], layout["mtp.safetensors"]
    cfg = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(cfg)
    if main != {k: list(v.shape) for k, v in model.named_parameters()}:
        raise ValueError("Main checkpoint differs from Transformers schema")
    text = cfg.text_config
    mask = "".join({"linear_attention": "1", "full_attention": "0"}[k] for k in text.layer_types)
    if (mask != "1110111011101110011101110111011100" or not text.tie_word_embeddings
            or len(mtp) != 15 or not all(k.startswith("mtp.") for k in mtp)):
        raise ValueError("Wrong decoder schedule or prediction head")
    return dict(model=profile.LARGE_MODEL.removesuffix("-GGUF"), revision=REVISION, files=FILES,
                payloads_verified=not headers_only, weights={k: dict(size=v[0], expected_sha256=v[1],
                    header_bytes=v[2], header_sha256=v[3], tensors=len(layout[k])) for k, v in WEIGHTS.items()},
                torch=torch.__version__, transformers=transformers.__version__, recurrent_mask=mask,
                full_attention_layers=[i for i, v in enumerate(mask) if v == "0"],
                vision_depth=cfg.vision_config.depth, hidden_size=text.hidden_size,
                linear_key_heads=text.linear_num_key_heads, linear_value_heads=text.linear_num_value_heads,
                main_parameters=sum(math.prod(s) for s in main.values()), rendered_prompt=rendered_prompt(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--headers-only", action="store_true", help="use *.safetensors.header files, skip payloads")
    args = parser.parse_args()
    print(json.dumps(inspect(args.model, args.headers_only), indent=2, ensure_ascii=False))
