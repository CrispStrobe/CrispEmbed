#!/usr/bin/env python3
"""Verify grouped recurrence dumps and compare original and carried-cache replays."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import digest, original_profile
from nuqta_ocr_grouped import LAYERS, PARAMS, stages
from nuqta_ocr_operator_report import read_log, verify_rows


def shapes(tokens):
    if type(tokens) is not int or not 1 <= tokens <= 1024:
        raise ValueError("Invalid grouped sequence length")
    result = {}
    for i in LAYERS:
        for phase, n in (("prefill", tokens), ("cached", 1), ("full_prefix", tokens + 1)):
            result[f"{phase}.linear.{i}.norm"] = (n * 32, 128)
            if phase != "full_prefix":
                result[f"{phase}.cache.{i}.conv_states"] = (1, 8192, 4)
                result[f"{phase}.cache.{i}.recurrent_states"] = (1, 32, 128, 128)
    return result


def compare(directory):
    import gguf
    import numpy as np
    capture = json.loads((directory / "capture.json").read_text())
    manifest = json.loads((directory / "grouped.json").read_text())
    original = json.loads((directory / "taps.json").read_text())["tensors"]
    path = directory / "grouped.gguf"
    _, revision, pins, _ = original_profile(True)
    if (capture["revision"] != revision or capture["source_hashes"] != pins or manifest["version"] != 1
            or manifest["reference"] != capture["artifacts"]["reference.npz"] or digest(path) != manifest["sha256"]
            or manifest["layers"] != list(LAYERS) or manifest["layout"] != "numpy C" or manifest["dtype"] != "float32"):
        raise ValueError("Wrong grouped reference")
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t.data for t in reader.tensors}
    expected = {key for i in LAYERS for key in stages(i)} | {f"weights.{i}.{w}" for i in LAYERS for w in PARAMS}
    if len(reader.tensors) != len(expected) or set(tensors) != expected or set(manifest["tensors"]) != expected:
        raise ValueError("Wrong grouped tap inventory")
    for key, a in tensors.items():
        sha = hashlib.sha256(a.tobytes()).hexdigest()
        if (a.dtype != np.float32 or not np.isfinite(a).all() or manifest["tensors"][key] != sha
                or (not key.startswith("weights.") and original[key]["sha256"] != sha)):
            raise ValueError(f"Bad grouped tap {key}")
    inventory = shapes(capture["prompt_tokens"])
    results = {}
    read_log(directory / "disabled.diff", {}, summary_name="GROUPED", summary_fields=["mode=--expect-disabled"])
    for mode in ("original", "carry"):
        log = directory / (mode + ".diff")
        rows = read_log(log, inventory, summary_name="GROUPED", summary_fields=["mode=--" + mode])
        results[mode] = verify_rows(directory / mode, tensors, inventory, rows)
    for name in inventory:
        if not name.startswith("cached.") and results["original"][name] != results["carry"][name]:
            raise ValueError(f"Fresh prefix changed between trials at {name}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.directory), indent=2))
