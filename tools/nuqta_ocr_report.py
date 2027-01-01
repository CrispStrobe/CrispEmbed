#!/usr/bin/env python3
"""Summarize complete test-nuqta-ocr-diff logs, keeping strict and logit gates separate."""
import argparse
import json
import math
from pathlib import Path

from nuqta_ocr_dump import digest, validate_ids

THRESHOLDS = {"f32": 0.99, "f16": 0.98, "q8_0": 0.97, "q4_k": 0.94}


def summarize(log, expected, precision, *, large=False):
    rows, steps, records = {}, [], {}
    native = {}
    for line in log.read_text(encoding="utf-8").split("\n"):
        parts = line.split()
        if not parts:
            continue
        kind, *fields = parts
        if kind == "FRONTEND":
            if ("prompt_tokens" in native or len(fields) != 3 or fields[:2] != ["rgb=exact", "prompt=exact"]
                    or not fields[2].startswith("tokens=")):
                raise ValueError("Invalid native input comparison")
            native["prompt_tokens"] = int(fields[2].removeprefix("tokens="))
        elif kind == "NATIVE_TEXT":
            if "decoded" in native:
                raise ValueError("Duplicate native text")
            native["decoded"] = json.loads(line.removeprefix("NATIVE_TEXT "))
            if not isinstance(native["decoded"], str) or not native["decoded"]:
                raise ValueError("Missing native text")
        elif kind == "DIFF":
            name, count, *rest = fields
            numbers = list(map(float, rest))
            if (name in rows or len(numbers) != 9 or not all(map(math.isfinite, numbers))
                    or int(count) <= 0 or min(numbers[5:7]) <= 0 or numbers[-1] not in (0, 1)):
                raise ValueError(f"Bad or duplicate comparison: {name}")
            keys = ("min_cos", "global_cos", "max_abs", "mean_abs", "rms", "native_norm", "ref_norm")
            rows[name] = dict(zip(keys, numbers), name=name, elements=int(count),
                              max_abs_row=int(rest[-2]), strict=bool(numbers[-1]))
        elif kind == "STEP":
            index, ref, second, gap, actual, alternate, margin = fields
            if (int(index) != len(steps) or not math.isfinite(float(gap)) or not math.isfinite(float(margin))
                    or min(float(gap), float(margin)) < 0):
                raise ValueError("Invalid decision order or margin")
            steps.append(dict(index=int(index), reference=[int(ref), int(second)], original_margin=float(gap),
                              native=[int(actual), int(alternate)], native_margin=float(margin)))
        elif kind in ("GREEDY", "COMPLETE", "METRICS"):
            if kind in records:
                raise ValueError(f"Duplicate {kind}")
            records[kind] = list(map(int, fields)) if kind == "GREEDY" else dict(f.split("=") for f in fields)
    if set(records) != {"GREEDY", "COMPLETE", "METRICS"}:
        raise ValueError("Incomplete native run")
    ids, summary, metrics = (records[k] for k in ("GREEDY", "COMPLETE", "METRICS"))
    validate_ids(expected, len(steps))
    validate_ids(ids, len(ids))
    n = len(expected)
    if (expected != [s["reference"][0] for s in steps] or int(summary["steps"]) != n or summary["eos"] != "1"
            or len(rows) != (302 if large else 234) + 2 * n or len(rows) != int(metrics["comparisons"])):
        raise ValueError("Wrong reference IDs or coverage")
    prompt = rows.get("input.mm_token_type_ids", {}).get("elements")
    if not prompt or any(rows.get(f"generated.{i}.decoder.position_ids", {}).get("elements")
                         != (4 if i else prompt * 4) for i in range(n)):
        raise ValueError("Incomplete position history")
    if native and (set(native) != {"prompt_tokens", "decoded"}
                   or native["prompt_tokens"] != prompt):
        raise ValueError("Incomplete native frontend evidence")
    scores = [rows[f"generated.scores.{i}"] for i in range(n)]
    if any(row["elements"] != 248320 for row in scores):
        raise ValueError("Incomplete vocabulary")
    first = next((s for s in steps if s["native"][0] != s["reference"][0]), None)
    split = first["index"] if first else -1
    if (split != int(summary["first_diff"]) or (first is None and ids != expected)
            or (first and ids[:split+1] != expected[:split] + [first["native"][0]])):
        raise ValueError("Inconsistent greedy prefix")
    worst = min(range(n), key=lambda i: scores[i]["global_cos"])
    minimum = scores[worst]["global_cos"]
    failures = [r for r in rows.values() if not r["strict"]]
    if (len(failures) != int(summary["strict_failures"]) or minimum != float(summary["min_cos"])
            or not 0 <= int(metrics["calibrated_failures"]) <= len(failures)):
        raise ValueError("Inconsistent comparison totals")
    internal = [r for k, r in rows.items() if not k.startswith("generated.scores.") and not k.endswith(".logits")]
    return dict(native=native, lowest_intermediate_row=min(internal, key=lambda r: r["min_cos"]),
                lowest_intermediate_global=min(internal, key=lambda r: r["global_cos"]),
                log_sha256=digest(log), comparisons=len(rows), strict_failures=len(failures),
                calibrated_failures=int(metrics["calibrated_failures"]), first_failure=failures[0] if failures else None,
                largest_error=max(rows.values(), key=lambda row: row["max_abs"]), steps=n,
                worst_score=scores[worst], decision=steps[worst], first_difference=first,
                max_score_abs=max(r["max_abs"] for r in scores), greedy_ids_equal=ids == expected,
                different_ids=ids if ids != expected else None, stop=ids[-1], threshold=THRESHOLDS[precision],
                logit_gate_this_case=minimum > THRESHOLDS[precision],
                seconds=float(metrics["seconds"]), peak_kib=int(metrics["peak_kib"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("precision", choices=THRESHOLDS)
    parser.add_argument("--4b", dest="large", action="store_true", help="check the 34-layer decoder inventory")
    args = parser.parse_args()
    expected = json.loads(args.capture.read_text())["f32"]["ids"]
    print(json.dumps(summarize(args.log, expected, args.precision, large=args.large), indent=2))
