#!/usr/bin/env python3
"""Condense a verified 4B grouped report and its logs without loading tensor payloads."""
import argparse
import json
import math
from pathlib import Path

from nuqta_ocr_dump import digest, original_profile
from nuqta_ocr_grouped import LAYERS, MASK
from nuqta_ocr_grouped_report import shapes
from nuqta_ocr_operator_report import read_log


def groups(data, rows):
    if set(data) != set(rows):
        raise ValueError("Incomplete grouped results")
    buckets = {}
    for key, fields in rows.items():
        result = data[key]
        if (result["passed"] is not bool(int(fields[-1])) or result["max_abs"] != float(fields[3])
                or not math.isclose(result["min_cos"], float(fields[1]), rel_tol=1e-7, abs_tol=1e-8)
                or not math.isclose(result["global_cos"], float(fields[2]), rel_tol=1e-7, abs_tol=1e-8)):
            raise ValueError(f"Native log disagrees with report at {key}")
        phase, _, _, field = key.split(".")
        buckets.setdefault(f"{phase}.{field}", {})[key] = result
    summary = {}
    for group, values in buckets.items():
        if len(values) != len(LAYERS):
            raise ValueError(f"Incomplete layers for {group}")
        high = max(values, key=lambda k: values[k]["max_abs"])
        low = min(values, key=lambda k: values[k]["min_cos"])
        summary[group] = dict(negative=sum(v["negative"] for v in values.values()),
                              max_tap=high, peak=values[high], min_tap=low, minimum_row=values[low]["min_cos"],
                              minimum_global=min(v["global_cos"] for v in values.values()))
    return summary


def summarize(directory, binary_sha):
    def read(name):
        return json.loads((directory / name).read_text())

    profile = read("profile.json")
    capture = read("capture.json")
    manifest = read("grouped.json")
    results = read("grouped-report.json")
    model, revision, pins, _ = original_profile(True)
    full = [i for i, flag in enumerate(MASK) if flag == "0"]
    if (capture["source"] != model or capture["revision"] != revision or capture["source_hashes"] != pins
            or profile["model"] != model or profile["revision"] != revision or profile["payloads_verified"] is not True
            or profile["recurrent_mask"] != MASK or profile["full_attention_layers"] != full
            or manifest["layers"] != list(LAYERS) or manifest["reference"] != capture["artifacts"]["reference.npz"]
            or set(results) != {"original", "carry"}):
        raise ValueError("Incompatible grouped reference or profile")
    files = {**profile["files"], **{k: v["expected_sha256"] for k, v in profile["weights"].items()}}
    if files != pins:
        raise ValueError("Incompatible profile files")
    dims = shapes(capture["prompt_tokens"])
    read_log(directory / "disabled.diff", {}, summary_name="GROUPED", summary_fields=["mode=--expect-disabled"])
    modes = {}
    for mode in ("original", "carry"):
        log = directory / (mode + ".diff")
        rows = read_log(log, dims, summary_name="GROUPED", summary_fields=["mode=--" + mode])
        data = results[mode]
        modes[mode] = dict(log_sha256=digest(log), comparisons=len(rows),
                           failures=[k for k in rows if rows[k][-1] == "0"], groups=groups(data, rows))
    for key in dims:
        if not key.startswith("cached.") and results["original"][key] != results["carry"][key]:
            raise ValueError(f"Fresh prefix changed at {key}")
    return dict(weights=profile["weights"], recurrent=MASK, full=full, layers=list(LAYERS),
                prompt_tokens=capture["prompt_tokens"], capture=digest(directory / "capture.json"),
                taps=digest(directory / "taps.json"), manifest=digest(directory / "grouped.json"),
                grouped=manifest["sha256"], binary=binary_sha, full_report=digest(directory / "grouped-report.json"),
                modes=modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, digest(args.probe)), indent=2, allow_nan=False))
