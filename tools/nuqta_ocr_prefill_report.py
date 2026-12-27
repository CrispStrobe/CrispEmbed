#!/usr/bin/env python3
"""Verify the Nuqta 0.8B prefill interventions against original taps and native raw arrays."""
import argparse
import json
from pathlib import Path

from nuqta_ocr_dump import digest
from nuqta_ocr_isolate import raw_tensor
from nuqta_ocr_operator_report import read_log, verify_rows
from nuqta_ocr_prefill import CONV, EMBEDS, FIELDS, FRONT, INPUT, LAYER, MIXED, PREFIX, STATE, sha

TRIALS = ("native", "text", "image", "embeds", "attention", "mlp", "layer0", "input", "text1", "image1", "tail1")


def targets():
    result = {k: k for k in FRONT}
    for mode in TRIALS:
        prefix = "trace." + mode + "."
        if mode in ("native", "text", "image", "embeds"):
            result[prefix + "attention"] = MIXED
        if mode in ("native", "text", "image", "embeds", "attention", "mlp"):
            result[prefix + "layer0"] = LAYER
        if mode == "native":
            for k in ("qkv", "a", "b"):
                result[prefix + k] = PREFIX + k
        for field, stage in (("input", INPUT), ("conv", CONV), ("state", STATE)):
            result[prefix + field] = stage
    return result


def segments(ids):
    import numpy as np
    if (ids.ndim != 2 or ids.shape[0] != 1 or not 4 <= ids.size <= 4096
            or not np.isin(ids, (0, 1)).all() or ids.sum() == 0 or ids[0, -4:].any()):
        raise ValueError("Expected image positions followed by at least four text positions")
    image = ids[0].astype(bool)
    return dict(image=image, text=~image, tail=np.arange(len(image)) >= len(image) - 4)


def check_restorations(original, native, trials, masks):
    import numpy as np
    for name in ("text", "image", "tail"):
        expected = native.copy()
        expected[0, masks[name]] = original[0, masks[name]]
        np.testing.assert_array_equal(expected, trials[name + "1"])
    np.testing.assert_array_equal(original, trials["input"])


def report(directory, anchors, raw, log):
    import gguf
    import numpy as np
    manifest = json.loads((directory / "prefill.json").read_text())
    path = directory / "prefill.gguf"
    if (manifest["version"] != 1 or digest(path) != manifest["sha256"]
            or digest(anchors / "capture.json") != manifest["capture"]
            or digest(anchors / "taps.json") != manifest["taps"] or set(manifest["tensors"]) != set(FIELDS)):
        raise ValueError("Wrong prefill reference or anchors")
    specs = json.loads((anchors / "taps.json").read_text())["tensors"]
    reader = gguf.GGUFReader(path)
    ref = {t.name: t.data for t in reader.tensors}
    if set(ref) != set(FIELDS) or len(reader.tensors) != len(FIELDS):
        raise ValueError("Wrong prefill inventory")
    for name, a in ref.items():
        spec = specs[name]
        if (a.dtype != np.float32 or not np.isfinite(a).all() or list(a.shape) != spec["shape"]
                or sha(a) != manifest["tensors"][name] or sha(a.astype(spec["dtype"])) != spec["sha256"]):
            raise ValueError(f"Unverified reference {name}")
    masks = segments(ref["input.mm_token_type_ids"])
    np.testing.assert_array_equal(masks["image"], ref["input.input_ids"][0] == 248056)
    refs = {name: ref[k] for name, k in targets().items()}
    shapes = {name: a.shape for name, a in refs.items()}
    rows = read_log(log, shapes, label="TRACE", summary_name="TRACED")
    results = verify_rows(raw, refs, shapes, rows)

    def read(name):
        return raw_tensor(raw, name, shapes[name])

    inputs = {mode: read("trace." + mode + ".input") for mode in TRIALS}
    check_restorations(ref[INPUT], inputs["native"], inputs, masks)
    np.testing.assert_array_equal(read(EMBEDS)[0, masks["image"]], read("prefill.vision.merger"))
    # Conv stores the last four untransformed QKV rows, channel first.
    np.testing.assert_array_equal(read("trace.native.conv"), read("trace.native.qkv")[:, -4:].transpose(0, 2, 1))
    by_position = {}
    for name in (EMBEDS, "trace.native.attention", "trace.native.layer0", "trace.native.input", "trace.native.qkv"):
        delta = np.abs(read(name) - refs[name])[0].astype(np.float64)
        by_position[name] = {k: dict(rows=int(mask.sum()), rms=float(np.sqrt(np.mean(delta[mask] ** 2))),
                                     max_abs=float(delta[mask].max())) for k, mask in masks.items()}
    return dict(reference=manifest["sha256"], log=digest(log), comparisons=len(results),
                failures=sum(not r["passed"] for r in results.values()), results=results, by_position=by_position)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "anchors", "raw", "log"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.anchors, args.raw, args.log), indent=2, allow_nan=False))
