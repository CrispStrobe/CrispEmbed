#!/usr/bin/env python3
"""Convert the pinned 0.8B main checkpoint to a test-only GGUF without tokenizer or MTP."""
import argparse
import json
from pathlib import Path
import runpy
import tempfile

from nuqta_ocr_dump import SOURCE, check, profile


def convert(root, output, dtype):
    import gguf
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    if dtype not in ("f32", "f16") or output.exists():
        raise ValueError("Choose f32 or f16 and a new output file")
    check(root, SOURCE)
    cfg = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(cfg)
    schema = {k: tuple(v.shape) for k, v in model.named_parameters()}
    if not cfg.text_config.tie_word_embeddings or len(schema) != 495:
        raise ValueError("Unexpected tied-weight schema")
    mapper = Path(__file__).resolve().parents[1] / "models" / "convert-qwen35-ocr-to-gguf.py"
    tensor_name = runpy.run_path(str(mapper))["tensor_name"]
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "probe.gguf"
        writer = gguf.GGUFWriter(str(pending), "nuqta_ocr_probe")
        writer.add_string("nuqta.source_revision", profile.SOURCE_REVISION)
        writer.add_string("nuqta.source_sha256", SOURCE["model.safetensors"])
        writer.add_string("nuqta.recurrent", "".join(
            "1" if t == "linear_attention" else "0" for t in cfg.text_config.layer_types))
        inventory = {}
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
            if set(schema) != set(weights.keys()):
                raise ValueError("Model and checkpoint tensor names disagree")
            for key, shape in sorted(schema.items()):
                tensor = weights.get_tensor(key)
                if tuple(tensor.shape) != shape:
                    raise ValueError(key)
                name = tensor_name(key)
                if name == "v.patch_embed.proj.weight":
                    tensor = tensor.flatten(1)
                half = dtype == "f16" and tensor.ndim == 2 and "norm" not in name
                array = (tensor.half() if half else tensor.float()).contiguous().numpy()
                if not np.isfinite(array).all() or name in inventory:
                    raise ValueError(name)
                inventory[name] = [list(array.shape), str(array.dtype)]
                writer.add_tensor(name, array)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        output.hardlink_to(pending)
    print(json.dumps(inventory, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dtype", choices=("f32", "f16"))
    args = parser.parse_args()
    convert(args.model, args.output, args.dtype)
