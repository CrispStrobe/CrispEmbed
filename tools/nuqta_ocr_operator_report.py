#!/usr/bin/env python3
"""Verify an isolated operator run against its reference, manifest and raw F32 dumps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from nuqta_ocr_dump import SOURCE, UPSTREAM, digest, profile
from nuqta_ocr_history_report import f32
from nuqta_ocr_isolate import cache_rows, check_stats, raw_tensor
from nuqta_ocr_operators import PREFIX, PROBE, VISION


def expected_shapes(tokens, grid, vision):
    if (not isinstance(tokens, int) or not 1 <= tokens <= 4096 or len(grid) != 1
            or len(grid[0]) != 3 or grid[0][0] != 1 or min(grid[0]) <= 0
            or not all(isinstance(v, int) for v in grid[0]) or math.prod(grid[0]) > 1024):
        raise ValueError("Invalid operator profile")
    n = math.prod(grid[0])
    result = {}
    if vision:
        result.update({PROBE + op: (n, width) for op, width in VISION.items()})
        result[PREFIX + "layer.0"] = (n, 768)
    for phase, length in [("prefill", tokens), ("cached", 1)]:
        for field, width in (("qkv", 6144), ("z", 2048), ("a", 16), ("b", 16), ("output", 1024)):
            result[f"{phase}.linear.1.{field}"] = (1, length, width)
        result[f"{phase}.cache.1.conv_states"] = (1, 6144, 4)
        result[f"{phase}.cache.1.recurrent_states"] = (1, 16, 128, 128)
    return result


def read_log(log, shapes, *, label="DIFF", summary_name="OPERATORS", summary_fields=()):
    rows, summary = {}, None
    for line in log.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == summary_name:
            if summary is not None:
                raise ValueError("Repeated operator summary")
            summary = p[1:]
        if p[0] != label:
            continue
        _, name, *fields = p
        if (name in rows or name not in shapes or summary is not None or len(fields) != 10
                or not all(math.isfinite(float(x)) for x in fields)
                or int(fields[0]) != math.prod(shapes[name]) or min(map(float, fields[6:8])) <= 0
                or fields[9] not in ("0", "1")
                or (f32(fields[1]) >= f32(0.99999) and f32(fields[3]) <= f32(0.002)) != bool(int(fields[9]))):
            raise ValueError(f"Bad operator record {name}")
        rows[name] = fields
    failures = sum(row[9] == "0" for row in rows.values())
    if list(rows) != list(shapes) or summary != [*summary_fields, f"comparisons={len(rows)}", f"strict_failures={failures}"]:
        raise ValueError("Wrong operator coverage")
    return rows


def verify_rows(raw, tensors, shapes, rows):
    import numpy as np
    results = {}
    for name, shape in shapes.items():
        ref = tensors[name]
        data = raw_tensor(raw, name, shape)
        fields = rows[name]
        if ref.shape != shape or not check_stats(data, ref, fields):
            raise ValueError(f"Wrong native statistics {name}")
        # A contiguous last-axis vector is one row in the probe, including
        # convolution taps. Preserve the head axis on the recurrent state.
        view = shape if len(shape) == 4 else (1, 1, -1, shape[-1])
        stats = cache_rows(data.reshape(view), ref.reshape(view))
        if not np.allclose([stats["min_cos"], stats["global_cos"]], list(map(float, fields[1:3])),
                           rtol=1e-7, atol=1e-8):
            raise ValueError(f"Wrong cosine {name}")
        results[name] = dict(stats, sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                             max_abs=float(fields[3]), mean_abs=float(fields[4]), rms=float(fields[5]),
                             native_norm=float(fields[6]), ref_norm=float(fields[7]), peak_row=int(fields[8]),
                             passed=fields[9] == "1")
    return results


def report(directory, log, raw, vision):
    import gguf
    import numpy as np
    capture = json.loads((directory / "capture.json").read_text())
    manifest = json.loads((directory / "operators.json").read_text())
    source = directory / "taps.json"
    taps = json.loads(source.read_text())["tensors"]
    path = directory / "operators.gguf"
    official = directory / "reference.json"
    if (capture["source_hashes"] != SOURCE or capture["upstream_hashes"] != UPSTREAM
            or capture["revision"] != profile.SOURCE_REVISION or capture["upstream"] != profile.PREPROCESS_REVISION
            or digest(official) != capture["artifacts"]["reference.json"]
            or json.loads(official.read_text())["generated_ids"] != [capture["f32"]["ids"]]
            or manifest["version"] != 1 or manifest["layout"] != "numpy C" or manifest["dtype"] != "float32"
            or manifest["taps_sha256"] != digest(source) or manifest["sha256"] != digest(path)):
        raise ValueError("Unverified operator reference")
    shapes = expected_shapes(capture["prompt_tokens"], capture["grid"], vision)
    inventory = expected_shapes(capture["prompt_tokens"], capture["grid"], True)
    n = math.prod(capture["grid"][0])
    inventory.update({"input.image_grid_thw": (1, 3), PREFIX + "embedded": (n, 768),
                      PREFIX + "rotary_cos": (n, 64), PREFIX + "rotary_sin": (n, 64),
                      "prefill.linear.1.input": (1, capture["prompt_tokens"], 1024),
                      "cached.linear.1.input": (1, 1, 1024)})
    rows = read_log(log, shapes)
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t.data for t in reader.tensors}
    if len(reader.tensors) != 29 or set(tensors) != set(inventory) or set(tensors) != set(manifest["tensors"]):
        raise ValueError("Bad operator inventory")
    for name, a in tensors.items():
        sha = hashlib.sha256(a.tobytes()).hexdigest()
        if (a.shape != inventory[name] or a.dtype != np.float32 or not np.isfinite(a).all()
                or sha != manifest["tensors"][name] or (not name.startswith(PROBE)
                and name != "input.image_grid_thw" and sha != taps[name]["sha256"])):
            raise ValueError(f"Unverified tap {name}")
    np.testing.assert_array_equal(tensors["input.image_grid_thw"], capture["grid"])
    results = verify_rows(raw, tensors, shapes, rows)
    return dict(reference=manifest["sha256"], log_sha256=digest(log), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "log", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--linear", action="store_true", help="expect just the recurrent-layer checks")
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.log, args.raw, not args.linear), indent=2))
