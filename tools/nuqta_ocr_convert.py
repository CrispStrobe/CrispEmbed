#!/usr/bin/env python3
"""Convert the pinned Nuqta 0.8B or 4B main checkpoint to a test-only GGUF without tokenizer or MTP."""
import argparse
import json
import math
from pathlib import Path
import runpy
import tempfile

from nuqta_ocr_dump import SOURCE, check, profile


def convert(root, output, dtype, *, large=False):
    import gguf
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    if dtype not in ("f32", "f16") or output.exists():
        raise ValueError("Choose f32 or f16 and a new output file")
    if large:
        from nuqta_ocr_4b import REVISION, WEIGHTS, headers
        layout = headers(root, headers_only=False)
        mtp = layout["mtp.safetensors"]
        if len(mtp) != 15 or not all(k.startswith("mtp.") for k in mtp):
            raise ValueError("Unexpected 4B prediction head")
        revision, source_hash = REVISION, WEIGHTS["model.safetensors"][1]
    else:
        check(root, SOURCE)
        revision, source_hash = profile.SOURCE_REVISION, SOURCE["model.safetensors"]
    cfg = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = Qwen3_5ForConditionalGeneration(cfg)
    schema = {k: tuple(v.shape) for k, v in model.named_parameters()}
    if not cfg.text_config.tie_word_embeddings or len(schema) != (745 if large else 495):
        raise ValueError("Unexpected tied-weight schema")
    if large and layout["model.safetensors"] != {k: list(shape) for k, shape in schema.items()}:
        raise ValueError("Unexpected 4B main tensor layout")
    mapper = Path(__file__).resolve().parents[1] / "models" / "convert-qwen35-ocr-to-gguf.py"
    tensor_name = runpy.run_path(str(mapper))["tensor_name"]
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "probe.gguf"
        writer = gguf.GGUFWriter(str(pending), "nuqta_ocr_probe")
        writer.add_string("nuqta.source_revision", revision)
        writer.add_string("nuqta.source_sha256", source_hash)
        writer.add_string("nuqta.recurrent", "".join(
            "1" if t == "linear_attention" else "0" for t in cfg.text_config.layer_types))
        inventory = {}
        plan = []
        for key, shape in sorted(schema.items()):
            name = tensor_name(key)
            if name in inventory:
                raise ValueError(name)
            target = (shape[0], math.prod(shape[1:])) if name == "v.patch_embed.proj.weight" else shape
            half = dtype == "f16" and len(target) == 2 and "norm" not in name
            storage = np.dtype(np.float16 if half else np.float32)
            inventory[name] = [list(target), str(storage)]
            plan.append((key, name, target, half))
            if large:
                # Direct streaming avoids both retaining all converted arrays and
                # a second, up to 19 GB spool file on the CPU worker.
                writer.add_tensor_info(name, target, storage, math.prod(target) * storage.itemsize)
        try:
            with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
                if set(schema) != set(weights.keys()):
                    raise ValueError("Model and checkpoint tensor names disagree")
                if large:
                    writer.write_header_to_file()
                    writer.write_kv_data_to_file()
                    writer.write_ti_data_to_file()
                for key, name, target, half in plan:
                    tensor = weights.get_tensor(key)
                    if tuple(tensor.shape) != schema[key]:
                        raise ValueError(key)
                    tensor = tensor.reshape(target)
                    array = (tensor.half() if half else tensor.float()).contiguous().numpy()
                    if not np.isfinite(array).all():
                        raise ValueError(name)
                    if large:
                        writer.write_tensor_data(array)
                    else:
                        writer.add_tensor(name, array)
                    del array, tensor
            if not large:
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
        finally:
            writer.close()
        output.hardlink_to(pending)
    print(json.dumps(inventory, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("dtype", choices=("f32", "f16"))
    parser.add_argument("--4b", dest="large", action="store_true", help="verify both 4B shards and export the main model")
    args = parser.parse_args()
    convert(args.model, args.output, args.dtype, large=args.large)
