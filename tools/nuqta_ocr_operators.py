#!/usr/bin/env python3
"""Add a compact, verified reference for Nuqta vision block 0 and recurrent layer 1."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from nuqta_ocr_dump import digest
from nuqta_ocr_history import capture
from nuqta_ocr_verify import verify

VISION = {"norm1": 768, "qkv": 2304, "pooled": 768, "attention": 768,
          "norm2": 768, "up": 3072, "activation": 3072, "down": 768}
PREFIX = "prefill.vision."
PROBE = PREFIX + "probe.0."
MATRIX = "l.layers.1.linear_attn.in_proj_qkv.weight"


def block_capture(taps, forward, block, hidden_states, *args, index=0, **kwargs):
    if taps:
        return forward(block, hidden_states, *args, **kwargs)

    def save(name, value):
        if name in taps:
            raise ValueError(f"Duplicate block tap {name}")
        taps[name] = value.detach().float().cpu().numpy().copy()

    probe = PREFIX + f"probe.{index}."
    save(PREFIX + (f"layer.{index - 1}" if index else "embedded"), hidden_states)
    with ExitStack() as stack:
        def tap(module, field):
            def record(_module, _args, output):
                save(probe + field, output)
            stack.callback(module.register_forward_hook(record).remove)

        tap(block.norm1, "norm1")
        tap(block.attn.qkv, "qkv")
        tap(block.attn, "attention")
        tap(block.norm2, "norm2")
        tap(block.mlp.linear_fc1, "up")
        tap(block.mlp.act_fn, "activation")
        tap(block.mlp.linear_fc2, "down")
        handle = block.attn.proj.register_forward_pre_hook(lambda module, inputs: save(probe + "pooled", inputs[0]))
        stack.callback(handle.remove)
        result = forward(block, hidden_states, *args, **kwargs)
    save(PREFIX + f"layer.{index}", result)
    return result


def collect(taps, source):
    import numpy as np
    if set(taps) != {PREFIX + "embedded", PREFIX + "layer.0", *(PROBE + op for op in VISION)}:
        raise ValueError("Wrong vision inventory")
    for field in ("embedded", "layer.0"):
        np.testing.assert_array_equal(taps[PREFIX + field], source[PREFIX + field])
    grid = source["input.image_grid_thw"]
    if grid.shape != (1, 3) or grid[0, 0] != 1 or np.any(grid <= 0):
        raise ValueError("Expected one static image")
    n = int(grid.prod())
    if not 1 <= n <= 1024:
        raise ValueError("Wrong patch count")
    for op, width in VISION.items():
        a = taps[PROBE + op]
        if a.shape != (n, width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {op}")
    residual = taps[PREFIX + "embedded"] + taps[PROBE + "attention"]
    np.testing.assert_array_equal(residual + taps[PROBE + "down"], taps[PREFIX + "layer.0"])
    result = dict(taps)
    result["input.image_grid_thw"] = grid.astype(np.float32)
    for field in ("rotary_cos", "rotary_sin"):
        result[PREFIX + field] = source[PREFIX + field]
    for phase in ("prefill", "cached"):
        for stem, fields in [("linear.1", ("input", "qkv", "z", "a", "b", "output")),
                             ("cache.1", ("conv_states", "recurrent_states"))]:
            for field in fields:
                name = f"{phase}.{stem}.{field}"
                result[name] = source[name]
    return result


def bake(directory, taps):
    import gguf
    import numpy as np
    verify(directory)
    with np.load(directory / "reference.npz") as source:
        arrays = collect(taps, source)
    path = directory / "operators.gguf"
    writer = gguf.GGUFWriter(str(path), "nuqta_ocr_operators")
    for name, value in arrays.items():
        writer.add_tensor(name, np.ascontiguousarray(value))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) != len(arrays) or {t.name for t in reader.tensors} != set(arrays):
        raise ValueError("Wrong operator tensor inventory")
    hashes = {}
    for tensor in reader.tensors:
        a = tensor.data
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(tensor.name)
        np.testing.assert_array_equal(a, arrays[tensor.name])
        hashes[tensor.name] = hashlib.sha256(a.tobytes()).hexdigest()
    receipt = dict(version=1, dtype="float32", layout="numpy C", sha256=digest(path),
                   taps_sha256=digest(directory / "taps.json"), tensors=hashes)
    (directory / "operators.json").write_text(json.dumps(receipt, indent=2) + "\n")


def compare_weights(base, candidate, expected):
    import gguf
    import numpy as np

    def tensors(path):
        reader = gguf.GGUFReader(path)
        mapped = {t.name: t for t in reader.tensors}
        if len(mapped) != 495 or len(reader.tensors) != 495:
            raise ValueError("Wrong weight inventory")
        return mapped

    a, b = tensors(base), tensors(candidate)
    if set(a) != set(b) or a[MATRIX].tensor_type.name != "Q4_K" or b[MATRIX].tensor_type.name != expected:
        raise ValueError("Wrong matrix override")
    for name, src in a.items():
        other = b[name]
        if not np.array_equal(src.shape, other.shape) or (name != MATRIX and (
                src.tensor_type != other.tensor_type or not np.array_equal(src.data.view(np.uint8),
                                                                           other.data.view(np.uint8)))):
            raise ValueError(f"Unexpected change in {name}")
    return dict(base=digest(base), candidate=digest(candidate), matrix=MATRIX, storage=expected,
                shape=b[MATRIX].shape.tolist(), bytes=b[MATRIX].data.nbytes, size=candidate.stat().st_size,
                growth=candidate.stat().st_size - base.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    inputs = modes.add_parser("capture")
    for name in ("model", "upstream", "image", "output"):
        inputs.add_argument(name, type=Path)
    inputs.add_argument("--limit", type=int, default=64)
    weights = modes.add_parser("weights")
    weights.add_argument("base", type=Path)
    weights.add_argument("candidate", type=Path)
    weights.add_argument("storage", choices=["Q8_0", "F16"])
    args = parser.parse_args()
    if args.action == "weights":
        print(json.dumps(compare_weights(args.base, args.candidate, args.storage), indent=2))
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionBlock
        taps = {}
        forward = Qwen3_5VisionBlock.forward

        def observe(self, *a, **kw):
            return block_capture(taps, forward, self, *a, **kw)

        with patch.object(Qwen3_5VisionBlock, "forward", observe):
            capture(args.model, args.upstream, args.image, args.output, args.limit)
        bake(args.output, taps)
