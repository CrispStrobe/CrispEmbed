#!/usr/bin/env python3
"""Compare a captured LightOnOCR-2 Transformers reference with a native trace."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

GATE_COSINE = 0.97


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(reference: np.ndarray, actual: np.ndarray) -> dict:
    r = reference.astype(np.float64).reshape(-1)
    a = actual.astype(np.float64).reshape(-1)
    if r.shape != a.shape or not r.size or not np.isfinite(r).all() or not np.isfinite(a).all():
        raise ValueError("empty, mismatched or nonfinite trace")
    diff = np.abs(a - r)
    rr = float(np.dot(r, r))
    aa = float(np.dot(a, a))
    cosine = float(np.dot(r, a) / math.sqrt(rr * aa)) if rr and aa else (1.0 if np.array_equal(r, a) else 0.0)
    if not math.isfinite(cosine):
        raise ValueError("nonfinite cosine")
    return {
        "cosine": cosine,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "rms_error": float(np.sqrt(np.mean(diff * diff))),
        "reference_rms": float(np.sqrt(rr / r.size)),
        "native_rms": float(np.sqrt(aa / a.size)),
        "count": int(r.size),
        "fail_0_97": bool(cosine < GATE_COSINE),
        "strict_0_99999_0_002": bool(cosine >= 0.99999 and float(diff.max()) <= 0.002),
    }


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    meta = json.loads((args.reference / "reference.json").read_text())
    trace = json.loads((args.native / "trace.json").read_text())
    if trace.get("profile") != "lightonocr2-1b":
        raise ValueError(f"native trace is not LightOnOCR-2: {trace.get('profile')}")
    if trace.get("image_sha256") != meta.get("image_sha256"):
        raise ValueError("native/reference image hash differs")
    if sha256(args.reference / "decoded.txt") != meta["decoded_sha256"]:
        raise ValueError("reference decoded text hash differs")
    ref_ids = meta["token_ids"]
    native_ids = trace.get("generated_ids", [])
    native_argmax = trace.get("argmax_ids", [])
    native_text = (args.native / "decoded.txt").read_text(encoding="utf-8")
    ref_text = (args.reference / "decoded.txt").read_text(encoding="utf-8")

    stage_order = []
    for name in meta["arrays"]:
        if name == "generated_ids":
            continue
        stage_order.append(name)
    # Add any extra native stages not expected by the reference contract.
    for path in sorted(args.native.glob("*.f32")):
        name = path.stem
        if name not in stage_order and name != "generated_ids":
            stage_order.append(name)

    stages = {}
    errors = []
    for name in stage_order:
        desc = meta["arrays"].get(name)
        if desc is None:
            stages[name] = {"status": "unexpected-native-stage"}
            errors.append({"stage": name, "reason": "native stage absent from reference"})
            continue
        ref_path = args.reference / f"{name}.npy"
        if sha256(ref_path) != desc["sha256"]:
            errors.append({"stage": name, "reason": "reference array sha256 mismatch"})
            continue
        ref = np.load(ref_path, allow_pickle=False)
        native_path = args.native / f"{name}.f32"
        if not native_path.exists():
            stages[name] = {"status": "missing-native"}
            errors.append({"stage": name, "reason": "native stage missing"})
            continue
        actual = np.fromfile(native_path, dtype="<f4")
        if actual.size != ref.size:
            stages[name] = {
                "status": "shape-mismatch",
                "reference_shape": list(ref.shape),
                "reference_count": int(ref.size),
                "native_count": int(actual.size),
                "fail_0_97": True,
            }
            errors.append({"stage": name,
                           "reason": f"count mismatch: reference {ref.size} vs native {actual.size}"})
            continue
        if name == "prompt_ids":
            expected = ref.astype(np.int64)
            got = actual.astype(np.float32)
            exact = bool(np.array_equal(expected.astype(np.float32), got))
            stages[name] = {
                "status": "compared",
                "exact": exact,
                "reference_count": int(ref.size),
                "native_count": int(actual.size),
                "first_differences": [
                    {"index": int(i), "reference": int(expected[i]), "native": float(got[i])}
                    for i in np.flatnonzero(expected.astype(np.float32) != got)[:8]
                ],
                "fail_0_97": not exact,
            }
            continue
        try:
            row = stats(ref, actual)
            row["status"] = "compared"
            stages[name] = row
        except ValueError as exc:
            errors.append({"stage": name, "reason": str(exc)})

    failed_stages = [name for name in stage_order if stages.get(name, {}).get("fail_0_97")]
    first_failed = failed_stages[0] if failed_stages else None
    report = {
        "schema": "crispembed.lightonocr2.stage-compare.v1",
        "gate_cosine": GATE_COSINE,
        "reference": {
            "image": str(args.reference), "image_sha256": meta["image_sha256"],
            "model_revision": meta.get("model_revision"),
            "config_sha256": meta.get("config_sha256"),
            "checkpoint_sha256": meta.get("checkpoint_sha256"),
            "dtype": meta["dtype"], "device": meta["device"], "attention": meta["attention"],
            "prompt_tokens": meta.get("prompt_tokens"), "image_tokens": meta.get("image_tokens"),
            "prompt_ids_sha256": meta.get("prompt_ids_sha256"),
            "token_ids_count": len(ref_ids), "seconds": meta.get("seconds"),
        },
        "native": {
            "directory": str(args.native),
            "trace_sha256": sha256(args.native / "trace.json"),
            "decoded_sha256": sha256(args.native / "decoded.txt"),
            "max_new_tokens": trace.get("max_new_tokens"),
            "forced_ids_count": len(trace.get("forced_ids", [])),
            "seconds": trace.get("seconds"),
        },
        "decoded": {
            "ids_exact": native_ids == ref_ids,
            "argmax_matches_native_ids": native_argmax == native_ids,
            "text_exact": native_text == ref_text,
            "reference_ids_count": len(ref_ids),
            "native_ids_count": len(native_ids),
            "first_id_difference": next((i for i, (a, b) in enumerate(zip(ref_ids, native_ids)) if a != b),
                                        None if len(ref_ids) == len(native_ids) else min(len(ref_ids), len(native_ids))),
        },
        "stages": stages,
        "failed_stages": failed_stages,
        "first_failed_stage": first_failed,
        "pass_0_97": not failed_stages and not errors and native_ids == ref_ids and native_text == ref_text,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({
        "pass_0_97": report["pass_0_97"],
        "first_failed_stage": first_failed,
        "failed_stages_count": len(failed_stages),
        "errors": len(errors),
        "ids_exact": report["decoded"]["ids_exact"],
        "text_exact": report["decoded"]["text_exact"],
    }), flush=True)


if __name__ == "__main__":
    main()
