"""Reduce OvisOCR3 decoder controls without retaining the source pages or transcripts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from ovis_norm import REV

IDS = "00d136548b4f8a8c6e23292881de1d8c8db9685ae460e30b708e11896ef97779"
COLUMNS = ("input", "first_layer", "precise_rms", "stage", "status", "cos_min", "cos_global",
           "max_abs", "mean_abs", "strict_absolute_pass", "calibrated", "self_max_abs", "max_ratio")
STAGE = re.compile(r"^(?:PROBE (\d+) ([01]) ([01]) )?(PASS|FAIL) prefill\.decoder\.(layer\.\d+|norm): "
                   r"cos_min=(\S+) cos_global=(\S+) max_abs=(\S+) mean_abs=(\S+) norms=\S+/\S+$")
BUDGET = re.compile(r"^BUDGET prefill\.decoder\.(layer\.\d+|norm): strict_absolute_pass=([01]) "
                    r"calibrated=([01]) self_max_abs=(\S+) max_ratio=(\S+)$")


def parse(log):
    lines = log.splitlines()
    rows = []
    observed = set()
    for i, line in enumerate(lines):
        match = STAGE.fullmatch(line)
        if not match:
            if line.startswith("PROBE "):
                raise ValueError("Malformed probe")
            continue
        first, precise, python, status, stage, *metrics = match.groups()
        control = BUDGET.fullmatch(lines[i + 1]) if i + 1 < len(lines) else None
        if not control or control[1] != stage:
            raise ValueError(f"Missing budget for {stage}")
        strict, calibrated, variation, ratio = control.groups()[1:]
        if not all(math.isfinite(float(x)) for x in [*metrics, variation, ratio]):
            raise ValueError(f"Nonfinite comparison at {stage}")
        if (stage == "norm") != (calibrated == "1"):
            raise ValueError(f"Unexpected calibration at {stage}")
        key = (int(first or 0), int(precise or 0), int(python or 0), stage)
        if key in observed:
            raise ValueError(f"Duplicate measurement {key}")
        observed.add(key)
        rows.append(("python" if key[2] else "native", *key[:2], stage, status,
                     *metrics, strict, calibrated, variation, ratio))
    cases = [(start, 0, 1) for start in (0, 4, 8, 12, 16, 20, 22, 23)]
    cases.extend([(0, 1, 1), (0, 1, 0), (0, 0, 0)])
    expected = {(start, precise, python, stage) for start, precise, python in cases
                for stage in [*(f"layer.{i}" for i in range(start, 24)), "norm"]}
    if observed != expected:
        raise ValueError(f"Missing or unexpected comparisons: {observed ^ expected}")
    return rows


def verify(page, norm, log):
    ids = page["output"]["token_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if digest != IDS or not page["exact_ids"] or not page["prompt_equal"] or not norm["exact_ids"]:
        raise ValueError("Completion or prompt drift")
    inputs = page["inputs"]
    if set(inputs) != {"input_ids", "image_grid_thw", "pixel_values", "mm_token_type_ids"} or any(
            x["max_abs"] != 0 for x in inputs.values()):
        raise ValueError("Processor drift")
    if norm["commit"] != REV or norm["prefill_sha256"] != page["prefill_sha256"] or not norm["source_replay_exact"]:
        raise ValueError("Source mismatch")
    baseline = re.findall(r"^(PASS|FAIL) prefill\.", log, re.M)
    passed = baseline.count("PASS") == 40
    if len(baseline) != 40 or passed != page["prefill_pass"] or passed != norm["prefill_pass"] or (
            norm["original_rc"] != int(not passed)):
        raise ValueError("Inconsistent baseline stage result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    log = (args.folder / "paper.log").read_text()
    page = json.loads((args.folder / "page-report.json").read_bytes())["paper"]
    norm = json.loads((args.folder / "norm-report.json").read_bytes())
    verify(page, norm, log)
    records = parse(log)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(records)
