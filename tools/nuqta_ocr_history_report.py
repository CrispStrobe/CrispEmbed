#!/usr/bin/env python3
"""Check every Nuqta history tensor against the matching log and summarize prefill and continuation separately."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from nuqta_ocr_dump import SOURCE, UPSTREAM, check, digest, profile
from nuqta_ocr_history import LAYERS, SHAPE, key
from nuqta_ocr_isolate import cache_rows, check_stats, raw_tensor
from nuqta_ocr_report import THRESHOLDS, summarize


def f32(value):
    # The probe emits nine significant digits for a round trip to binary32.
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def read_states(log, steps):
    records, totals = {}, None
    for line in log.read_text(encoding="utf-8").split("\n"):
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "STATE":
            _, name, *stats = fields
            if (name in records or len(stats) != 10 or int(stats[0]) != math.prod(SHAPE)
                    or not all(math.isfinite(float(x)) for x in stats)
                    or stats[-1] not in ("0", "1") or min(map(float, stats[6:8])) <= 0):
                raise ValueError(f"Bad or duplicate state {name}")
            strict = f32(stats[1]) >= f32(0.99999) and f32(stats[3]) <= f32(0.002)
            if int(stats[-1]) != strict or not 0 <= int(stats[8]) < math.prod(SHAPE[:-1]):
                raise ValueError(f"Inconsistent state verdict or peak row at {name}")
            records[name] = stats
        if fields[0] == "HISTORY":
            if totals is not None:
                raise ValueError("Duplicate history summary")
            totals = fields[1:]
    failures = sum(row[-1] == "0" for row in records.values())
    if (not 2 <= steps <= 256 or list(records) != [key(i, layer) for i in range(steps) for layer in LAYERS]
            or totals != [f"steps={steps}", f"comparisons={len(records)}", f"strict_failures={failures}"]):
        raise ValueError("Incomplete or inconsistent history")
    return records


def aggregate(rows):
    if len(rows) < 2 or [r["step"] for r in rows] != list(range(len(rows))):
        raise ValueError("Invalid history order")
    cached = rows[1:]
    worst = min(cached, key=lambda row: row["global_cos"])
    return dict(prefill=rows[0], first=cached[0], last=cached[-1], worst_global=worst,
                worst_row=min(cached, key=lambda row: row["min_cos"]),
                negative_rows=sum(r["negative"] for r in cached),
                negative_steps=sum(r["negative"] > 0 for r in cached),
                max_negative_ref_energy_fraction=max(r["negative_ref_energy_fraction"] for r in cached),
                rows=sum(r["rows"] for r in cached), steps=len(cached))


def report(directory, model, log, raw, precision):
    import gguf
    import numpy as np
    import tokenizers

    capture = json.loads((directory / "capture.json").read_text())
    manifest = json.loads((directory / "history.json").read_text())
    ids = capture["f32"]["ids"]
    if (manifest["version"] != 1 or manifest["reference"] != capture["artifacts"]["official-delta.gguf"]
            or manifest["steps"] != len(ids) or manifest["layers"] != list(LAYERS)
            or manifest["shape"] != list(SHAPE) or manifest["dtype"] != "float32"
            or manifest["layout"] != "numpy C" or capture["source_hashes"] != SOURCE
            or capture["upstream_hashes"] != UPSTREAM or capture["revision"] != profile.SOURCE_REVISION
            or capture["upstream"] != profile.PREPROCESS_REVISION
            or capture["versions"]["tokenizers"] != tokenizers.__version__):
        raise ValueError("Wrong history profile or reference")
    check(directory, {"history.gguf": manifest["sha256"]})
    check(model, {"tokenizer.json": SOURCE["tokenizer.json"]})
    tokenizer = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    run = summarize(log, ids, precision)
    if run["native"] != dict(prompt_tokens=capture["prompt_tokens"],
                             decoded=tokenizer.decode(run["different_ids"] or ids)):
        raise ValueError("Native prompt or decoded text mismatch")
    stats = read_states(log, len(ids))
    reader = gguf.GGUFReader(directory / "history.gguf")
    tensors = {tensor.name: tensor.data for tensor in reader.tensors}
    if len(tensors) != len(reader.tensors) or set(tensors) != set(stats) or set(stats) != set(manifest["tensors"]):
        raise ValueError("Wrong history inventory")
    layers, hashes = {}, {}
    for layer in LAYERS:
        rows = []
        for i in range(len(ids)):
            name = key(i, layer)
            original = tensors[name]
            if (original.shape != SHAPE or original.dtype != np.float32
                    or hashlib.sha256(original.tobytes()).hexdigest() != manifest["tensors"][name]):
                raise ValueError(f"Unverified original at {name}")
            values = raw_tensor(raw, name, SHAPE)
            if i < 2:
                phase = "prefill" if i == 0 else "cached"
                np.testing.assert_array_equal(values, raw_tensor(raw, f"{phase}.cache.{layer}.recurrent_states", SHAPE))
            row = cache_rows(values, original)
            fields = stats[name]
            if (not check_stats(values, original, fields)
                    or not np.allclose([row["min_cos"], row["global_cos"]], list(map(float, fields[1:3])),
                                       rtol=1e-7, atol=1e-8)):
                raise ValueError(f"State disagrees with native log at {name}")
            hashes[name] = hashlib.sha256(values.tobytes()).hexdigest()
            rows.append(dict(row, step=i, max_abs=float(fields[3]), rms=float(fields[5])))
        layers[layer] = aggregate(rows)
    return dict(layers=layers, history_sha256=manifest["sha256"], log_sha256=digest(log),
                native_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                comparisons=run["comparisons"], history_comparisons=len(stats),
                strict=run["strict_failures"], calibrated=run["calibrated_failures"],
                history_strict=sum(row[-1] == "0" for row in stats.values()),
                min_score_cos=run["worst_score"]["global_cos"], worst_score_step=run["decision"]["index"],
                greedy_ids_equal=run["greedy_ids_equal"], first_difference=run["first_difference"],
                text=run["native"]["decoded"], stop=run["stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "model", "log", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("precision", choices=THRESHOLDS)
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.model, args.log, args.raw, args.precision),
                     indent=2, ensure_ascii=False))
