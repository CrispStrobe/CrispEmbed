#!/usr/bin/env python3
"""Capture the last Nuqta 4B vision block against a verified original prefill."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from nuqta_ocr_4b import FILES, REVISION, WEIGHTS
from nuqta_ocr_dump import check, digest, original_profile
from nuqta_ocr_operators import PREFIX, block_capture

WIDTHS = {"norm1": 1024, "qkv": 3072, "pooled": 1024, "attention": 1024,
          "norm2": 1024, "up": 4096, "activation": 4096, "down": 1024}


def source_arrays(case):
    import gguf
    import numpy as np

    receipt = json.loads((case / "capture.json").read_text())
    source, revision, pins, _ = original_profile(True)
    if (receipt["source"], receipt["revision"], receipt["source_hashes"]) != (source, revision, pins):
        raise ValueError("Unexpected original checkpoint")
    path = case / "official-delta.gguf"
    original_hash = receipt["artifacts"][path.name]
    check(case, {path.name: original_hash})
    manifest = json.loads((case / "taps.json").read_text())
    if (manifest["version"], manifest["layout"]) != (1, "numpy C"):
        raise ValueError("Unexpected tap manifest")
    tensors = {t.name: t.data for t in gguf.GGUFReader(path).tensors}
    names = ["input.pixel_values", "input.image_grid_thw"]
    fields = ("layer.22", "layer.23", "rotary_cos", "rotary_sin", "merger")
    names.extend(phase + ".vision." + field for phase in ("prefill", "backend_off") for field in fields)
    arrays = {}
    for name in names:
        spec = manifest["tensors"][name]
        arr = tensors[name].astype(spec["dtype"], copy=True)
        if (list(arr.shape) != spec["shape"] or not np.isfinite(arr).all() or
                spec["sha256"] != hashlib.sha256(arr.tobytes(order="C")).hexdigest()):
            raise ValueError(name)
        arrays[name] = arr
    return arrays, original_hash


def capture(case, output, visual):
    import gguf
    import numpy as np
    import torch

    original, original_hash = source_arrays(case)
    grid = original["input.image_grid_thw"]
    if grid.shape != (1, 3) or grid[0, 0] != 1 or np.any(grid < 1) or not 1 <= int(grid.prod()) <= 1024:
        raise ValueError("Unexpected patch grid")
    n = int(grid.prod())
    pixels = original["input.pixel_values"]
    if pixels.shape != (n, 1536):
        raise ValueError("Unexpected patch shape")
    arrays = dict(original)
    block = visual.blocks[23]
    forward = type(block).forward

    for phase in ("prefill", "backend_off"):
        taps = {}

        def run_block(hidden_states, *args, **kwargs):
            for name, value in zip(("rotary_cos", "rotary_sin"), kwargs["position_embeddings"], strict=True):
                np.testing.assert_array_equal(value.detach().cpu().numpy(), original[f"{phase}.vision.{name}"],
                                              err_msg=f"{phase}.vision.{name}")
            return block_capture(taps, forward, block, hidden_states, *args, index=23, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            stack.enter_context(torch.backends.mkldnn.flags(enabled=phase == "prefill"))
            stack.enter_context(patch.object(block, "forward", run_block))
            result = visual(torch.from_numpy(pixels), grid_thw=torch.from_numpy(grid))
        np.testing.assert_array_equal(result.pooler_output.cpu().numpy(), original[f"{phase}.vision.merger"],
                                      err_msg=phase + ".vision.merger")
        for field in ("layer.22", "layer.23"):
            np.testing.assert_array_equal(taps[PREFIX + field], original[f"{phase}.vision.{field}"], err_msg=field)
        probe = PREFIX + "probe.23."
        for op, width in WIDTHS.items():
            value = taps[probe + op]
            if value.shape != (n, width) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(op)
            arrays[phase + ".vision.probe.23." + op] = value
        residual = taps[PREFIX + "layer.22"] + taps[probe + "attention"]
        np.testing.assert_array_equal(residual + taps[probe + "down"], taps[PREFIX + "layer.23"], err_msg=phase)

    if output.exists():
        raise FileExistsError(output)
    writer = gguf.GGUFWriter(str(output), "nuqta_ocr_vision23")
    try:
        for name, value in arrays.items():
            writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    reader = gguf.GGUFReader(output)
    if len(reader.tensors) != len(arrays) or {t.name for t in reader.tensors} != set(arrays):
        raise ValueError("Vision capture inventory")
    manifest = {}
    for tensor in reader.tensors:
        value = tensor.data
        np.testing.assert_array_equal(value, arrays[tensor.name], err_msg=tensor.name)
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(tensor.name)
        manifest[tensor.name] = dict(shape=list(value.shape), sha256=hashlib.sha256(value.tobytes(order="C")).hexdigest())
    receipt = dict(version=1, revision=REVISION, torch=torch.__version__, patches=n, original_sha256=original_hash,
                   sha256=digest(output), tensors=len(arrays), bitwise_anchors_per_backend=5)
    output.with_suffix(".json").write_text(json.dumps(dict(receipt, layout="numpy C", dtype="float32",
                                                          taps=manifest), indent=2) + "\n")
    print(json.dumps(receipt))


def main():
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    args = parser.parse_args()
    if transformers.__version__ != "5.5.4":
        raise ValueError("Vision reference requires transformers==5.5.4")
    check(args.model, {"config.json": FILES["config.json"], "model.safetensors": WEIGHTS["model.safetensors"][1]})
    torch.set_num_threads(4)
    cfg = Qwen3_5Config.from_pretrained(args.model, local_files_only=True).vision_config
    cfg._attn_implementation = "eager"
    visual = Qwen3_5VisionModel(cfg).eval()
    prefix = "model.visual."
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as weights:
        visual.load_state_dict({k.removeprefix(prefix): weights.get_tensor(k)
                                for k in weights.keys() if k.startswith(prefix)}, strict=True)
    for case in args.cases:
        capture(case, case / "vision23.gguf", visual)


if __name__ == "__main__":
    main()
