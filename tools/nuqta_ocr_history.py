#!/usr/bin/env python3
"""Watch the original scored F32 generation, with cache snapshots before each token decision."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import nuqta_ocr_dump as dump

LAYERS = (0, 1, 23)
SHAPE = (1, 16, 128, 128)


def key(step, layer):
    return f"history.{step}.cache.{layer}.recurrent_states"


def record(output, states):
    import numpy as np
    cache = output.past_key_values
    step = len(states) // len(LAYERS)
    if cache is None or len(cache.layers) != 26 or step >= 256:
        raise ValueError("Unexpected generation cache")
    for layer in LAYERS:
        # Transformers mutates cache storage in place on subsequent forwards.
        state = cache.layers[layer].recurrent_states.detach().cpu().numpy().copy(order="C")
        if state.dtype != np.float32 or state.shape != SHAPE or not np.isfinite(state).all():
            raise ValueError("Invalid recurrent state")
        states[key(step, layer)] = state


def verify_anchors(states, ids, source):
    import numpy as np
    dump.validate_ids(ids, len(ids))
    if len(ids) < 2 or set(states) != {key(i, layer) for i in range(len(ids)) for layer in LAYERS}:
        raise ValueError("Incomplete history")
    np.testing.assert_array_equal(source["generated.ids"], [ids])
    for step, phase in enumerate(("prefill", "cached")):
        for layer in LAYERS:
            np.testing.assert_array_equal(states[key(step, layer)], source[f"{phase}.cache.{layer}.recurrent_states"])


def capture(model, upstream, image, out, limit, *, boundaries=None):
    import numpy as np
    import torch
    from transformers import Qwen3_5ForConditionalGeneration as Model

    states = {}
    generate = Model.generate

    def observe(self, *args, **kwargs):
        # Exclude calibration runs and the author's BF16 backend.
        if self.dtype != torch.float32 or not kwargs.get("output_scores"):
            return generate(self, *args, **kwargs)
        if states or not kwargs.get("use_cache") or not kwargs.get("return_dict_in_generate"):
            raise ValueError("Unexpected scored generation")
        from contextlib import ExitStack
        with ExitStack() as stack:
            stack.callback(self.register_forward_hook(lambda module, inputs, output: record(output, states)).remove)
            if boundaries is not None:
                boundaries(self, stack)
            return generate(self, *args, **kwargs)

    with patch.object(Model, "generate", observe):
        dump.capture(model, upstream, image, out, limit=limit)
    receipt = json.loads((out / "capture.json").read_text())
    ids = receipt["f32"]["ids"]
    with np.load(out / "reference.npz") as source:
        verify_anchors(states, ids, source)
    write_history(out, receipt["artifacts"]["official-delta.gguf"], states, len(ids))


def write_history(out, reference, states, steps):
    import gguf
    import numpy as np
    path = out / "history.gguf"
    writer = gguf.GGUFWriter(str(path), "nuqta_ocr_history")
    writer.add_string("nuqta.reference_sha256", reference)
    for name, state in states.items():
        writer.add_string("nuqta.sha256." + name, hashlib.sha256(state.tobytes()).hexdigest())
        writer.add_tensor(name, state)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) != len(states) or {t.name for t in reader.tensors} != set(states):
        raise ValueError("Wrong history tensor inventory")
    hashes = {}
    for tensor in reader.tensors:
        data = tensor.data
        if data.dtype != np.float32 or data.shape != SHAPE or not np.array_equal(data, states[tensor.name]):
            raise ValueError(f"History readback failed at {tensor.name}")
        hashes[tensor.name] = hashlib.sha256(data.tobytes()).hexdigest()
    result = dict(version=1, reference=reference, sha256=dump.digest(path), steps=steps,
                  layers=LAYERS, shape=SHAPE, dtype="float32", layout="numpy C", tensors=hashes)
    (out / "history.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(hashes)} recurrent states through EOS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream", "image", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    capture(args.model, args.upstream, args.image, args.output, args.limit)
