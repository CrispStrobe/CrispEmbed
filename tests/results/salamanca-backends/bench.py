"""Measure CANINE CPU backends and reuse of a loaded ByT5 model."""

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

THRESHOLD = 0.0016470615519210696
ROOT = Path.cwd()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args, payload=None):
    """Measure one fresh process with a warmed filesystem cache."""
    with (
        tempfile.TemporaryFile() as output,
        tempfile.TemporaryFile() as error,
        tempfile.TemporaryFile() as input_file,
    ):
        if payload is not None:
            input_file.write(payload)
            input_file.seek(0)
        started = time.monotonic()
        with subprocess.Popen(
            args, stdin=input_file, stdout=output, stderr=error
        ) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - started
        output.seek(0)
        error.seek(0)
        stderr = error.read().decode(errors="replace")
        if process.returncode:
            raise RuntimeError(f"Command exited {process.returncode}\n{stderr}")
        return (
            output.read(),
            stderr,
            {"seconds": elapsed, "max_rss_kib": usage.ru_maxrss},
        )


def read_logits(data, labels):
    results = []
    for line in data.decode().splitlines():
        label, logit, probability, decision = line.split("\t")
        results.append((label, float(logit), float(probability), decision == "1"))
    if [row[0] for row in results] != labels or any(
        not math.isfinite(row[1]) for row in results
    ):
        raise ValueError("Invalid classifier result inventory")
    return results


def assess(expected, observed):
    errors = [
        abs(row["logit"] - actual[1])
        for row, actual in zip(expected, observed, strict=True)
    ]
    maximum = max(range(len(errors)), key=errors.__getitem__)
    cosine_num = sum(
        row["logit"] * actual[1] for row, actual in zip(expected, observed, strict=True)
    )
    original_norm = math.sqrt(sum(row["logit"] ** 2 for row in expected))
    observed_norm = math.sqrt(sum(row[1] ** 2 for row in observed))
    nearest = min(observed, key=lambda row: abs(row[2] - THRESHOLD))
    return {
        "max_logit_error": errors[maximum],
        "max_logit_error_id": expected[maximum]["id"],
        "logit_rms": math.sqrt(sum(x * x for x in errors) / len(errors)),
        "final_logit_cosine": cosine_num / (original_norm * observed_norm),
        "decision_mismatches": [
            row["id"]
            for row, actual in zip(expected, observed, strict=True)
            if row["proposed_join"] != actual[3]
        ],
        "nearest_margin_id": nearest[0],
        "nearest_probability_margin": abs(nearest[2] - THRESHOLD),
    }


def medians(runs):
    return {name: statistics.median(row[name] for row in runs) for name in runs[0]}


def canine(arm_names=None):
    pairs = json.loads(Path("canine-native-pairs.json").read_text())
    labels = [row["id"] for row in pairs]
    expected = json.loads(Path("onnx/reference.json").read_text())
    if [row["id"] for row in expected] != labels:
        raise ValueError("Original model results mismatch frozen pairs")
    arms = {
        "ggml-f32": (Path("canine-f32.gguf"), ROOT / "crispembed-salamanca-canine"),
        "ggml-q8_0": (Path("canine.gguf"), ROOT / "crispembed-salamanca-canine"),
        "ort-f32": (Path("onnx/model.onnx"), None),
    }
    if Path("onnx/int8.onnx").is_file() and Path("evidence/onnx-int8.ok").is_file():
        arms["ort-int8"] = (Path("onnx/int8.onnx"), None)
    if arm_names is not None:
        arms = {name: arms[name] for name in arm_names}
    pairs_path = Path("canine-native-pairs.json")
    tsv = Path("canine-native-pairs.tsv")
    report = {}
    with tempfile.TemporaryDirectory() as work:
        warm = Path(work)
        warm_pairs = warm / "warm.json"
        warm_pairs.write_text(json.dumps(pairs[:4], ensure_ascii=False))
        warm_tsv = warm / "warm.tsv"
        warm_tsv.write_text("\n".join(tsv.read_text().splitlines()[:4]) + "\n")

        def command(arm, pair_path, tsv_path):
            model, binary = arms[arm]
            if binary:
                return [
                    binary,
                    model,
                    tsv_path,
                    "--threads",
                    "2",
                    "--batch-size",
                    "2",
                    "--compact-padding",
                ]
            return [sys.executable, "onnx-arm.py", model, pair_path]

        stable = {}
        for arm in arms:
            run(command(arm, warm_pairs, warm_tsv))
            model, _ = arms[arm]
            report[arm] = {
                "bytes": model.stat().st_size,
                "sha256": sha(model),
                "runs": [],
            }
        names = list(arms)
        for i in range(3):
            for arm in names[i:] + names[:i]:
                output, stderr, times = run(command(arm, pairs_path, tsv))
                scores = read_logits(output, labels)
                if arm in stable and scores != stable[arm]:
                    raise ValueError(f"{arm} changed predictions between repeats")
                if arm.startswith("ort-"):
                    times.update(json.loads(stderr.splitlines()[-1]))
                stable[arm] = scores
                report[arm]["runs"].append(times)
                print(
                    "CANINE",
                    arm,
                    f"round {i + 1}",
                    f"{times['seconds']:.3f}s",
                    flush=True,
                )
        for arm, result in report.items():
            result["median"] = medians(result["runs"])
            result["parity"] = assess(expected, stable[arm])
        if (
            report["ort-f32"]["parity"]["decision_mismatches"]
            or report["ort-f32"]["parity"]["max_logit_error"] > 2e-4
        ):
            raise ValueError("Float32 ORT arm failed its conversion gate")
    return {"pairs": len(pairs), "panel_sha256": sha(pairs_path), "arms": report}


def byt5():
    cases_path = Path(
        "repo/docs/validation/byt5-salamanca/graph-development-inputs.json"
    )
    cases = json.loads(cases_path.read_text())
    order = [1, 4, 0, 1]
    weight = Path("byt5.gguf")
    cli = ROOT / "crispembed-byt5"
    probe = ROOT / "byt5-lifetime"
    rounds = {"fresh": [], "retained": []}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        inputs = []
        for i in order:
            path = root / f"case-{i:03}.txt"
            path.write_bytes(cases[i].encode())
            inputs.append(path)
        # Warm the mapped weight pages and verify the one-window entry points.
        warm = root / "warm"
        warm.mkdir()
        original, _, _ = run([cli, weight, inputs[0]])
        run([probe, weight, warm, inputs[0]])
        if original != (warm / "0.txt").read_bytes():
            raise ValueError("Warm CLI and lifetime probe disagree")

        for i in range(3):
            outputs = {}
            for arm in ("fresh", "retained") if i % 2 == 0 else ("retained", "fresh"):
                started = time.monotonic()
                if arm == "fresh":
                    outcomes = [run([cli, weight, path]) for path in inputs]
                    outputs[arm] = [row[0] for row in outcomes]
                    result = {
                        "seconds": time.monotonic() - started,
                        "windows_seconds": [row[2]["seconds"] for row in outcomes],
                    }
                else:
                    destination = root / f"retained-{i}"
                    destination.mkdir()
                    raw, _, measured = run([probe, weight, destination, *inputs])
                    init, *times = [
                        json.loads(line)
                        for line in raw.decode().splitlines()
                        if line.startswith("{")
                    ]
                    if len(times) != len(inputs):
                        raise ValueError("Incomplete ByT5 probe timing")
                    outputs[arm] = [
                        (destination / f"{n}.txt").read_bytes()
                        for n in range(len(inputs))
                    ]
                    result = {"seconds": measured["seconds"], **init, "windows": times}
                rounds[arm].append(result)
                print(
                    "ByT5",
                    arm,
                    f"round {i + 1}",
                    f"{result['seconds']:.3f}s",
                    flush=True,
                )
            if (
                outputs["fresh"] != outputs["retained"]
                or outputs["retained"][0] != outputs["retained"][-1]
            ):
                raise ValueError("ByT5 model reuse changed decoded bytes")
    return {
        "input_indices": order,
        "input_bytes": [len(cases[i].encode()) for i in order],
        "input_sha256": sha(cases_path),
        "gguf_sha256": sha(weight),
        "decoded_checks_exact": 3 * len(order),
        "rounds": rounds,
        "median_seconds": {
            arm: statistics.median(row["seconds"] for row in rows)
            for arm, rows in rounds.items()
        },
    }


def main():
    report = {"threads": 2, "native_build": "portable CPU", "CANINE": canine()}
    output = Path("evidence/benchmark.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    report["ByT5"] = byt5()
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
