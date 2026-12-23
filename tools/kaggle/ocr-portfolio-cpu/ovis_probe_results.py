"""Reduce OvisOCR3 prefill controls without retaining the source pages or transcripts."""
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


VISION_STAGE = re.compile(
    r"^(?:VISION_PROBE (\w+) )?(PASS|FAIL) prefill\.((?:vision|decoder)\.[\w.]+): "
    r"cos_min=(\S+) cos_global=(\S+) max_abs=(\S+) mean_abs=(\S+) norms=\S+/\S+$")
VISION_BUDGET = re.compile(
    r"^BUDGET prefill\.((?:vision|decoder)\.[\w.]+): strict_absolute_pass=([01]) "
    r"calibrated=([01]) self_max_abs=(\S+) max_ratio=(\S+)$")


FIELDS = ("norm1", "qkv", "pooled", "attention", "residual", "norm2", "up", "activation", "down")
REPLACEMENTS = tuple(field for field in FIELDS if field != "residual")


def parse_vision(log, *, block=False):
    counts = re.findall(r"^ROW_CHECK (\d+) (\d+) (\d+) (\S+) (\d+) (\S+)$", log, re.M)
    if len(counts) != 1 or counts[0][:2] != ("3657", "126"):
        raise ValueError("Unexpected paper row split")
    image, text, n_image, max_image, n_text, max_text = counts[0]
    groups = {}
    for kind, size, n, peak in (("image", image, n_image, max_image), ("text", text, n_text, max_text)):
        peak, n, size = float(peak), int(n), int(size)
        if not math.isfinite(peak) or peak < 0 or n > size * 1024 or (n == 0) != (peak == 0):
            raise ValueError("Invalid input row measurements")
        groups[kind] = dict(rows=size, different=n, max_abs=peak)
    decoder = {"decoder.inputs_embeds", "decoder.norm", *(f"decoder.layer.{i}" for i in range(24))}
    if block:
        probes = {f"vision.probe.11.{field}" for field in FIELDS}
        expected = {(tag, stage) for tag in ("block11", "isolated", *REPLACEMENTS)
                    for stage in decoder | probes | {"vision.layer.11", "vision.merger"}}
        expected.update(("native", stage) for stage in decoder)
    else:
        expected = {(tag, stage) for tag in ("visual", "text", "native") for stage in decoder}
    for start in (0,) if block else (0, 6, 11, 12):
        vision = {"vision.merger", *(f"vision.layer.{i}" for i in range(start, 12))}
        if not block:
            expected.update((f"block{start}", stage) for stage in decoder | vision)
        if start == 0:
            expected.update(("native", stage) for stage in vision | {"vision.embedded"})
    records = {}
    lines = log.splitlines()
    for i, line in enumerate(lines):
        match = VISION_STAGE.fullmatch(line)
        if not match:
            if line.startswith("VISION_PROBE "):
                raise ValueError("Malformed vision probe")
            continue
        tag, status, stage, *metrics = match.groups()
        key = (tag or "native", stage)
        if key in records or key not in expected:
            raise ValueError(f"Duplicate or unexpected result {key}")
        budget = VISION_BUDGET.fullmatch(lines[i+1]) if i+1 < len(lines) else None
        if not budget or budget[1] != stage:
            raise ValueError(f"Missing budget for {stage}")
        strict, calibrated, variation, ratio = budget.groups()[1:]
        if not all(math.isfinite(float(x)) for x in [*metrics, variation, ratio]):
            raise ValueError(f"Nonfinite comparison at {stage}")
        if (stage.startswith("vision.") or stage == "decoder.norm") != (calibrated == "1"):
            raise ValueError(f"Unexpected calibration at {stage}")
        records[key] = (*key, status, *metrics, strict, calibrated, variation, ratio)
    if set(records) != expected:
        raise ValueError(f"Missing vision controls: {expected - records.keys()}")
    peaks = {"native": max(float(max_image), float(max_text))}
    if block:
        if float(records["isolated", "vision.layer.11"][5]) != 0:
            raise ValueError("Reference residual and MLP output did not reconstruct block 11")
        for tag in REPLACEMENTS:
            for field in FIELDS[:FIELDS.index(tag) + 1]:
                stage = "vision.probe.11." + field
                if records[tag, stage][2:] != records["block11", stage][2:]:
                    raise ValueError(f"{tag} changed a measurement before injection at {field}")
    else:
        peaks.update(visual=float(max_text), text=float(max_image))
    for tag, peak in peaks.items():
        if not math.isclose(float(records[tag, "decoder.inputs_embeds"][5]), peak, rel_tol=1e-6):
            raise ValueError(f"Row substitution mismatch for {tag}")
    return list(records.values()), groups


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vision", action="store_true")
    mode.add_argument("--block", action="store_true")
    parser.add_argument("folder", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    log = (args.folder / "paper.log").read_text()
    page = json.loads((args.folder / "page-report.json").read_bytes())["paper"]
    norm = json.loads((args.folder / "norm-report.json").read_bytes())
    verify(page, norm, log)
    columns = COLUMNS
    if args.vision or args.block:
        records, groups = parse_vision(log, block=args.block)
        columns = ("replacement", *COLUMNS[3:])
        args.csv.with_suffix(".json").write_bytes((json.dumps(dict(rows=groups, norm=norm), indent=1) + "\n").encode())
    else:
        records = parse(log)
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(records)
