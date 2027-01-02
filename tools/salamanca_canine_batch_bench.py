#!/usr/bin/env python3
"""Compare Salamanca CANINE graph batches on a portable Linux CPU worker."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

THRESHOLD = 0.0016470615519210696
BATCH_LOGIT_BUDGET = 2e-4


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(
    binary,
    weight,
    pairs,
    batch=None,
    reference=None,
    cosine=None,
    absolute=None,
    *,
    compact=False,
    dump=None,
):
    cmd = [binary.resolve(), weight, pairs, "--threads", "2"]
    if batch is not None:
        cmd.extend(["--batch-size", str(batch)])
    if compact:
        cmd.append("--compact-padding")
    if reference is not None:
        cmd.extend(
            [
                "--reference",
                reference,
                "--final-cosine",
                str(cosine),
                "--max-logit-error",
                str(absolute),
            ]
        )
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        started = time.monotonic()
        env = (
            os.environ | {"CRISPEMBED_DIFF_DUMP_DIR": str(dump)}
            if dump is not None
            else None
        )
        with subprocess.Popen(cmd, stdout=output, stderr=errors, env=env) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - started
        output.seek(0)
        lines = output.read().decode().splitlines()
        errors.seek(0)
        log = errors.read().decode(errors="replace")
        if process.returncode:
            raise RuntimeError(f"CANINE process returned {process.returncode}\n{log}")
    rows = {}
    for line in lines:
        label, logit, score, joined = line.split("\t")
        result = (float(logit), float(score), bool(int(joined)))
        if label in rows or not all(math.isfinite(value) for value in result[:2]):
            raise ValueError(f"Duplicate or nonfinite result for {label}")
        rows[label] = result
    expected = [line.split("\t", 1)[0] for line in pairs.read_text().splitlines()]
    if not expected or list(rows) != expected:
        raise ValueError("CANINE changed the number or order of rows")
    speed = re.search(r"CANINE pairs=(\d+) threads=2 seconds=([0-9.]+)", log)
    if not speed or int(speed[1]) != len(rows):
        raise ValueError("CANINE timing receipt is incomplete")
    measures = {
        "graph_seconds": float(speed[2]),
        "end_to_end_seconds": elapsed,
        "max_rss_kib": usage.ru_maxrss,
    }
    if reference is not None:
        parity = re.search(
            r"CANINE parity stages=(\d+) minimum_stage_cosine=(\S+) final_cosine=(\S+) "
            r"maximum_logit_error=(\S+) sign_mismatches=(\d+) decision_mismatches=(\d+) PASS",
            log,
        )
        if not parity or int(parity[1]) != 18:
            raise ValueError("Missing complete crispembed-diff report")
        measures["source_parity"] = {
            "stages": int(parity[1]),
            "worst_stage_cosine": float(parity[2]),
            "final_cosine": float(parity[3]),
            "max_logit_error": float(parity[4]),
            "sign_mismatches": int(parity[5]),
            "decision_mismatches": int(parity[6]),
        }
    return rows, measures


def agreement(baseline, candidate, allow_reordering=False):
    if baseline.keys() != candidate.keys() or (
        not allow_reordering and list(baseline) != list(candidate)
    ):
        raise ValueError("Expected identical row IDs")
    peak = max(abs(baseline[label][0] - candidate[label][0]) for label in baseline)
    changes = [label for label in baseline if baseline[label][2] != candidate[label][2]]
    nearest = min(baseline, key=lambda label: abs(baseline[label][1] - THRESHOLD))
    if changes or peak > BATCH_LOGIT_BUDGET:
        raise ValueError(
            f"Maximum logit difference {peak} and decision disagreements {changes}"
        )
    return {
        "pairs": len(baseline),
        "logits_exact_in_tsv": sum(
            baseline[label][0] == candidate[label][0] for label in baseline
        ),
        "max_logit_difference": peak,
        "matched_decisions": len(baseline) - len(changes),
        "nearest_pair_id": nearest,
        "nearest_baseline_threshold_margin": baseline[nearest][1] - THRESHOLD,
        "nearest_candidate_threshold_margin": candidate[nearest][1] - THRESHOLD,
    }


def assess_precision(args, weight, cosine, absolute):
    baseline, measures = run(
        args.baseline,
        weight,
        args.pairs,
        reference=args.reference,
        cosine=cosine,
        absolute=absolute,
    )
    batches = {}
    for count in (1, 2, 4):
        rows, trial = run(
            args.candidate, weight, args.pairs, count, args.reference, cosine, absolute
        )
        batches[str(count)] = {
            "against_baseline": agreement(baseline, rows),
            "source_parity": trial["source_parity"],
        }
    return {"baseline": measures["source_parity"], "batches": batches}, baseline


def assess_order(args, directory, weight, baseline):
    source = args.pairs.read_text().splitlines()
    indices = [4, 17, 1, 49, 23, 0, 51]
    selected = [source[index] for index in indices]
    expected = {
        line.split("\t", 1)[0]: baseline[line.split("\t", 1)[0]] for line in selected
    }
    results = {}
    pairs = directory / "permuted.tsv"
    pairs.write_text("\n".join(selected) + "\n")
    for batch in (2, 4):
        rows, _ = run(args.candidate, weight, pairs, batch)
        results[str(batch)] = agreement(expected, rows)
    # A size-four request follows three diverse frames and then runs a different
    # tail shape. Another ordering exercises attention-mask and row isolation.
    pairs.write_text("\n".join(reversed(selected)) + "\n")
    rows, _ = run(args.candidate, weight, pairs, 4)
    results["4-reversed"] = agreement(expected, rows, allow_reordering=True)
    return results


def assess_speed(args, directory, weight, expected):
    arms = {
        "baseline": (args.baseline, None),
        "1": (args.candidate, 1),
        "2": (args.candidate, 2),
        "4": (args.candidate, 4),
    }
    quick = directory / "warm.tsv"
    lines = args.pairs.read_text().splitlines()[:4]
    quick.write_text("\n".join(lines) + "\n")
    runs = {arm: [] for arm in arms}
    for binary, batch in arms.values():
        run(binary, weight, quick, batch)
    keys = list(arms)
    for start in range(3):
        for arm in keys[start:] + keys[:start]:
            binary, batch = arms[arm]
            rows, measures = run(binary, weight, args.pairs, batch)
            agreement(expected, rows)
            print(f"timing {arm} round {start + 1} {measures}", flush=True)
            runs[arm].append(measures)
    return {
        arm: {
            "runs": rows,
            "median": {
                key: statistics.median(row[key] for row in rows) for key in rows[0]
            },
        }
        for arm, rows in runs.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "pairs", "reference", "f16", "q8", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = {
        "native_threads": 2,
        "batch_logit_absolute_budget": BATCH_LOGIT_BUDGET,
        "pairs_tsv_sha256": digest(args.pairs),
        "source_reference_sha256": digest(args.reference),
        "weights": {weight.name: digest(weight) for weight in (args.f16, args.q8)},
        "precision": {},
    }
    for label, weight, cosine, absolute in (
        ("f16", args.f16, 0.98, 0.02),
        ("q8_0", args.q8, 0.97, 1),
    ):
        report["precision"][label], expected = assess_precision(
            args, weight, cosine, absolute
        )
        print(f"passed {label} reference and batch parity", flush=True)
    with tempfile.TemporaryDirectory() as work:
        report["tail_and_order_controls"] = assess_order(
            args, Path(work), args.q8, expected
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["q8_0_timing"] = assess_speed(args, Path(work), args.q8, expected)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
