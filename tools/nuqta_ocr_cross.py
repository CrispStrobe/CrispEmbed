#!/usr/bin/env python3
"""Record layer 1 inputs and both output caches during scored F32 generation."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import digest
from nuqta_ocr_history import SHAPE, capture, key
from nuqta_ocr_verify import verify

CONV = (1, 6144, 4)


def inventory(tokens, steps):
    if type(tokens) != int or type(steps) != int or not 1 <= tokens <= 4096 or not 2 <= steps <= 256:
        raise ValueError("Invalid cross replay dimensions")
    result = {}
    for step in range(steps):
        prefix = f"cross.{step}."
        result[prefix + "input"] = (1, 1 if step else tokens, 1024)
        result[prefix + "conv"] = CONV
        result[prefix + "state"] = SHAPE
    return result


def validate(arrays, source, history, tokens, steps):
    import numpy as np
    shapes = inventory(tokens, steps)
    if set(arrays) != set(shapes):
        raise ValueError("Missing or unexpected cross replay taps")
    hashes = {}
    for name, shape in shapes.items():
        a = arrays[name]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Bad cross replay tensor {name}")
        hashes[name] = hashlib.sha256(a.tobytes()).hexdigest()
    for i in range(steps):
        if hashes[f"cross.{i}.state"] != history[key(i, 1)]:
            raise ValueError(f"History state mismatch at {i}")
    for i, phase in enumerate(("prefill", "cached")):
        for field, stage in (("input", "linear.1.input"), ("conv", "cache.1.conv_states"),
                             ("state", "cache.1.recurrent_states")):
            np.testing.assert_array_equal(arrays[f"cross.{i}.{field}"], source[f"{phase}.{stage}"])
    return hashes


def collect(model, upstream, image, out, limit):
    import gguf
    import numpy as np
    arrays = {}

    def install(network, stack):
        projection = network.model.language_model.layers[1].linear_attn.in_proj_qkv
        step = 0

        def before(module, args):
            name = f"cross.{step}.input"
            if name in arrays or step >= 256:
                raise ValueError("Duplicate or excess layer input")
            arrays[name] = args[0].detach().cpu().numpy().copy(order="C")

        def after(module, args, output):
            nonlocal step
            layer = output.past_key_values.layers[1]
            for field in ("conv", "recurrent"):
                name = "conv" if field == "conv" else "state"
                value = getattr(layer, field + "_states")
                arrays[f"cross.{step}.{name}"] = value.detach().cpu().numpy().copy(order="C")
            step += 1

        stack.callback(projection.register_forward_pre_hook(before).remove)
        stack.callback(network.register_forward_hook(after).remove)

    capture(model, upstream, image, out, limit, boundaries=install)
    verify(out)
    receipt = json.loads((out / "capture.json").read_text())
    history = json.loads((out / "history.json").read_text())
    steps = len(receipt["f32"]["ids"])
    with np.load(out / "reference.npz") as source:
        hashes = validate(arrays, source, history["tensors"], receipt["prompt_tokens"], steps)
    path = out / "cross.gguf"
    writer = gguf.GGUFWriter(str(path), "nuqta_ocr_cross")
    writer.add_string("nuqta.history_sha256", history["sha256"])
    for name, data in arrays.items():
        writer.add_string("nuqta.sha256." + name, hashes[name])
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) != len(arrays) or {t.name for t in reader.tensors} != set(arrays):
        raise ValueError("Cross GGUF inventory")
    for tensor in reader.tensors:
        if tensor.data.dtype != np.float32:
            raise ValueError(tensor.name)
        np.testing.assert_array_equal(tensor.data, arrays[tensor.name])
    result = dict(version=1, history=history["sha256"], sha256=digest(path), tensors=hashes)
    (out / "cross.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(arrays)} layer 1 boundaries over {steps} decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream", "image", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    collect(args.model, args.upstream, args.image, args.output, args.limit)
