#!/usr/bin/env python3
"""Build a test-only Nuqta 4B recurrence reference after nuqta_ocr_verify.py --4b."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_4b import WEIGHTS, REVISION
from nuqta_ocr_dump import check, digest, original_profile

MASK = "1110111011101110011101110111011100"
LAYERS = tuple(i for i, flag in enumerate(MASK) if flag == "1")
PARAMS = {"conv_weights": "conv1d.weight", "a_log": "A_log", "dt_bias": "dt_bias", "norm_weights": "norm.weight"}


def stages(layer):
    for phase in ("prefill", "cached", "full_prefix"):
        for name in ("qkv", "z", "a", "b", "norm"):
            yield f"{phase}.linear.{layer}.{name}"
        if phase != "full_prefix":
            for name in ("conv_states", "recurrent_states"):
                yield f"{phase}.cache.{layer}.{name}"


def build(model, directory):
    import gguf
    import numpy as np
    from safetensors import safe_open

    receipt = json.loads((directory / "capture.json").read_text())
    manifest = json.loads((directory / "taps.json").read_text())
    if (receipt["revision"] != REVISION or receipt["source_hashes"] != original_profile(True)[2]
            or manifest["version"] != 1 or manifest["layout"] != "numpy C"):
        raise ValueError("Wrong Nuqta reference")
    check(directory, {"reference.npz": receipt["artifacts"]["reference.npz"]})
    check(model, {"model.safetensors": WEIGHTS["model.safetensors"][1]})
    arrays = {}
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as weights, \
            np.load(directory / "reference.npz") as source:
        for i in LAYERS:
            for field, suffix in PARAMS.items():
                key = f"model.language_model.layers.{i}.linear_attn.{suffix}"
                a = weights.get_tensor(key).float().numpy()
                if i == 0:
                    np.testing.assert_array_equal(a, source["linear." + field])
                arrays[f"weights.{i}.{field}"] = a
            for key in stages(i):
                a = source[key]
                if a.dtype != np.float32 or hashlib.sha256(a.tobytes()).hexdigest() != manifest["tensors"][key]["sha256"]:
                    raise ValueError(f"Unverified original {key}")
                arrays[key] = a
    path = directory / "grouped.gguf"
    writer = gguf.GGUFWriter(str(path), "nuqta_ocr_grouped")
    writer.add_string("nuqta.revision", REVISION)
    writer.add_string("nuqta.recurrent", MASK)
    writer.add_string("nuqta.reference", receipt["artifacts"]["reference.npz"])
    for key, a in arrays.items():
        writer.add_tensor(key, np.ascontiguousarray(a))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) != len(arrays) or {t.name for t in reader.tensors} != set(arrays):
        raise ValueError("Wrong grouped inventory")
    hashes = {}
    for tensor in reader.tensors:
        a = tensor.data
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(tensor.name)
        np.testing.assert_array_equal(a, arrays[tensor.name])
        hashes[tensor.name] = hashlib.sha256(a.tobytes()).hexdigest()
    result = dict(version=1, reference=receipt["artifacts"]["reference.npz"], sha256=digest(path),
                  layers=LAYERS, tensors=hashes, dtype="float32", layout="numpy C")
    (directory / "grouped.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(hashes)} taps for {len(LAYERS)} recurrent layers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    build(args.model, args.directory)
