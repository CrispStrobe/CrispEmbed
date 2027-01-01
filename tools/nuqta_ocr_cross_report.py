#!/usr/bin/env python3
"""Read back each layer 1 intervention against its own original decision state."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

from nuqta_ocr_cross import inventory
from nuqta_ocr_dump import digest
from nuqta_ocr_history import key
from nuqta_ocr_history_report import report as verify_history
from nuqta_ocr_operator_report import read_log, verify_rows

# Letter order: normalized input, incoming convolution, incoming recurrence.
CODES = tuple("".join(c) for c in product("on", repeat=3))


def targets(tokens, steps):
    """Match the C++ traversal. Prefill has no incoming caches."""
    result = {}
    for name in inventory(tokens, steps):
        if name.endswith(".state"):
            prefix = name.removesuffix("state")
            for code in (("ooo", "noo") if prefix == "cross.0." else CODES):
                result[prefix + code] = name
        else:
            result[name] = name
    return result


def summarize(results, steps):
    totals = {}
    for field in ("input", "conv", *CODES):
        items = [results[f"cross.{step}.{field}"] for step in range(1, steps)]
        totals[field] = dict(steps=len(items), rows=sum(r["rows"] for r in items),
                             negative=sum(r["negative"] for r in items),
                             negative_steps=sum(r["negative"] > 0 for r in items),
                             max_negative_energy=max(r["negative_ref_energy_fraction"] for r in items),
                             min_row=min(r["min_cos"] for r in items),
                             min_global=min(r["global_cos"] for r in items),
                             max_abs=max(r["max_abs"] for r in items),
                             max_rms=max(r["rms"] for r in items),
                             failures=sum(not r["passed"] for r in items))
    return totals


def report(directory, model, log, raw, precision):
    import gguf
    import numpy as np

    baseline = verify_history(directory, model, log, raw, precision)
    manifest = json.loads((directory / "cross.json").read_text())
    history = json.loads((directory / "history.json").read_text())
    capture = json.loads((directory / "capture.json").read_text())
    taps = json.loads((directory / "taps.json").read_text())["tensors"]
    steps = len(capture["f32"]["ids"])
    tokens = capture["prompt_tokens"]
    expected = inventory(tokens, steps)
    path = directory / "cross.gguf"
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t.data for t in reader.tensors}
    if (manifest["version"] != 1 or manifest["history"] != baseline["history_sha256"]
            or digest(path) != manifest["sha256"] or len(tensors) != len(reader.tensors)
            or set(tensors) != set(expected) or set(manifest["tensors"]) != set(expected)):
        raise ValueError("Wrong layer 1 reference")
    for name, shape in expected.items():
        a = tensors[name]
        if (a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                or hashlib.sha256(a.tobytes()).hexdigest() != manifest["tensors"][name]):
            raise ValueError(f"Bad original boundary {name}")
    for i in range(steps):
        if manifest["tensors"][f"cross.{i}.state"] != history["tensors"][key(i, 1)]:
            raise ValueError(f"Wrong recurrent history at {i}")
    for i, phase in enumerate(("prefill", "cached")):
        for field, stage in (("input", "linear.1.input"), ("conv", "cache.1.conv_states"),
                             ("state", "cache.1.recurrent_states")):
            if manifest["tensors"][f"cross.{i}.{field}"] != taps[f"{phase}.{stage}"]["sha256"]:
                raise ValueError("Wrong original anchor")
    mapping = targets(tokens, steps)
    shapes = {name: expected[target] for name, target in mapping.items()}
    rows = read_log(log, shapes, label="CROSS", summary_name="CROSSED")
    refs = {name: tensors[target] for name, target in mapping.items()}
    results = verify_rows(raw, refs, shapes, rows)
    for i in range(steps):
        native = f"cross.{i}." + ("nnn" if i else "noo")
        if results[native]["sha256"] != digest(raw / (key(i, 1) + ".f32")):
            raise ValueError(f"Replay differs from real decoder at {i}")
    return dict(reference=manifest["sha256"], baseline=baseline, comparisons=len(results),
                failures=sum(not r["passed"] for r in results.values()),
                continuation=summarize(results, steps), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "model", "log", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("precision", choices=("f32", "q4_k"))
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.model, args.log, args.raw, args.precision),
                     indent=2, ensure_ascii=False, allow_nan=False))
