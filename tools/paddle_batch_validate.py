#!/usr/bin/env python3
"""Check test-paddle-batch-live captures against the hosted 1.8 oracle.

python tools/paddle_batch_validate.py --cpu cpu.json [--gpu gpu.json] [--output report.json]

Both captures must match the pinned F16 model, fixtures, prompts, token budgets,
text and exact sampled IDs. Every measured operation class of every shared
graph in the GPU capture must run on hardware. No speed claim is made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import ocr_document_eval as ev
    from .fetch_paddle_batch_model import SHA256
else:
    import ocr_document_eval as ev
    from fetch_paddle_batch_model import SHA256

require = ev.require
REFERENCE = Path(__file__).resolve().parents[1] / "tests/results/paddleocr-vl/1.8/hosted-parity.json"
TOLERANCE = 0.002
SOFTWARE = ("llvmpipe", "lavapipe", "swiftshader", "softpipe", "swrast", "software rasterizer",
            "microsoft basic render driver")
PHASES = {"vision": ("projection", "attention"), "prefill": ("projection", "attention", "kv"),
          "decode": ("projection", "attention", "kv")}
FOX = "df883f8e73c1c5b57b468b69a698e7d20cb963781312d9eef6501d7ea5e40a2d"
FORMULA = "b1a03be4ce810451f8ed799239dc512c687a40c963bd7b06a2fbcbabd0d7b456"
CANCELLED = "10ce884a06395993931ed8c1a51eb8081273bfe7e856fc7e70123de6052bef6e"
INPUTS = {"fox": (FOX, 800, 200, "OCR:", 17),
          "formula": (FORMULA, 409, 145, "Formula Recognition:", 64),
          "limit": (FOX, 800, 200, "OCR:", 1)}
# Prefill produces the first token. Step one decodes both fox images.
# After cancellation, the 17-token survivor and 23-token formula share 15 more steps.
COUNTERS = dict(peak_width=2, peak_prefill_width=2, shared_steps=16, decode_steps=23,
                decoded_tokens=39, eos=2, capped=1, cancelled=2)


def count(obj, key):
    value = obj.get(key)
    require(type(value) is int and value >= 0, "missing or invalid counter: " + key)
    return value


def validate_placement(capture, *, gpu=False, require_packed=False):
    """Also used by the document gate, whose single or heterogeneous crops may never pack."""
    if "placement" not in capture and not gpu and not require_packed:
        return None  # Older CPU document captures.
    placement = capture.get("placement")
    require(isinstance(placement, dict), "missing placement")
    backend, device = capture.get("backend"), capture.get("device_description")
    require(all(isinstance(s, str) and s.strip() for s in (backend, device)), "missing device identity")
    cpu = backend.strip().lower() == "cpu"
    if gpu:
        require(not cpu and backend.strip().lower() != "unknown" and device.strip().lower() != "unknown"
                and not any(s in device.lower() for s in SOFTWARE),
                "expected GPU hardware")
    for phase, kinds in PHASES.items():
        total = count(placement, f"shared_{phase}_steps")
        if phase == "decode":
            require(total == count(capture, "shared_steps") and (total > 0 or not gpu),
                    "missing or inconsistent shared decode")
        elif phase == "prefill":
            require((total > 0) == (count(capture, "peak_prefill_width") >= 2)
                    and (total > 0 or not require_packed), "missing or inconsistent packed prefill")
        for kind in kinds:
            key = f"gpu_{phase}_{kind}_steps"
            value = count(placement, key)
            require(value <= total and (not cpu or value == 0), "invalid placement: " + key)
            if gpu:
                require(value == total, "partial GPU placement: " + key)
    # A packed vision group can succeed before a prefill allocation retries at width one.
    require(placement["shared_vision_steps"] >= placement["shared_prefill_steps"]
            and placement["gpu_decode_projection_steps"] == count(capture, "gpu_projection_steps"),
            "inconsistent placement totals")
    return placement


def reference():
    oracle = {c["id"]: (c["reference_ids"], c["reference_text"]) for c in ev.load(REFERENCE)["cases"]
              if c["id"] in ("fox", "formula")}
    oracle["limit"] = (oracle["fox"][0][:1], "The")
    return oracle


def validate(capture, *, gpu=False):
    require(capture["schema"] == "crispembed.paddle_batch.v1" and capture["model_sha256"] == SHA256,
            "wrong schema or model SHA-256")
    require(capture["cancelled_rgb_sha256"] == CANCELLED, "wrong cancelled image")
    require(1 <= count(capture, "threads") <= 256, "invalid thread count")
    for key, expected in COUNTERS.items():
        require(count(capture, key) == expected, "unexpected count: " + key)
    placement = validate_placement(capture, gpu=gpu, require_packed=True)
    require(placement["shared_vision_steps"] == placement["shared_prefill_steps"] == 1,
            "expected one packed vision and prefill pair")
    require(gpu or capture["backend"] == "CPU", "expected CPU control")
    cases = capture["cases"]
    require(isinstance(cases, dict) and cases.keys() == INPUTS.keys(), "missing or unexpected case")
    oracle = reference()
    for name, metadata in INPUTS.items():
        case = cases[name]
        require((case["rgb_sha256"], count(case, "width"), count(case, "height"), case["prompt"],
                 count(case, "max_tokens")) == metadata,
                "unexpected input: " + name)
        expected, text = oracle[name]
        for mode in ("scalar", "continuous"):
            result = case[mode]
            where = f"{name}/{mode}"
            ids, scores = result["token_ids"], result["confidences"]
            require(isinstance(ids, list) and len(ids) == len(expected), "token count differs: " + where)
            for i, (actual, gold) in enumerate(zip(ids, expected)):
                require(type(actual) is int and actual == gold,
                        f"{where} token {i}: expected {gold}, got {actual}")
            require(result["text"] == text and type(result["terminal_token"]) is int
                    and result["terminal_token"] == (-1 if name == "limit" else 2),
                    "text or terminal token differs: " + where)
            require(isinstance(scores, list) and len(scores) == len(ids)
                    and all(ev.finite(v) and 0 <= v <= 1 for v in scores), "invalid confidence: " + where)
    parity = metrics(cases, "scalar", cases, "continuous")
    require(ev.finite(capture["confidence_max_abs"])
            and abs(capture["confidence_max_abs"] - parity["confidence_max_abs"]) <= 1e-8,
            "reported confidence error differs")
    return dict(capture_sha256=ev.digest(capture), backend=capture["backend"], threads=capture["threads"],
                device_description=capture["device_description"], placement=placement,
                scalar_vs_continuous=parity, **COUNTERS)


def metrics(left, a, right, b):
    # validate() already checked every ID and decoded string against the same oracle.
    errors = [(abs(x - y), name, i) for name in INPUTS for i, (x, y) in enumerate(
        zip(left[name][a]["confidences"], right[name][b]["confidences"]))]
    worst, name, index = max(errors)
    require(worst <= TOLERANCE, f"{a} vs {b}: {name} token {index} confidence error {worst:g} > {TOLERANCE}")
    return dict(exact_ids_and_text=True, tokens=len(errors), confidence_max_abs=worst,
                confidence_mean_abs=sum(e[0] for e in errors) / len(errors))


def compare(cpu, gpu=None):
    report = dict(model_sha256=SHA256, cpu=validate(cpu), confidence_tolerance=TOLERANCE,
                  gpu_verified=False)
    if gpu is not None:
        report["gpu"] = validate(gpu, gpu=True)
        report["cpu_vs_gpu"] = {mode: metrics(cpu["cases"], mode, gpu["cases"], mode)
                                for mode in ("scalar", "continuous")}
        report["gpu_verified"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"passed": False, "gpu_verified": False}
    try:
        report.update(compare(ev.load(args.cpu), ev.load(args.gpu) if args.gpu else None))
        report["passed"] = True
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        report["error"] = str(exc)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
