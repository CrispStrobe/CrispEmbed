#!/usr/bin/env python3
"""Compare selected original CPU taps after nuqta_ocr_verify.py, including compact NPZ subsets."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import SOURCE, UPSTREAM

KEYS = ("input.pixel_values", "prefill.vision.patch_embed", "prefill.vision.position", "prefill.vision.rotary_cos",
        "prefill.vision.layer.5", "prefill.vision.layer.10", "prefill.vision.probe.11.norm2", "prefill.vision.layer.11",
        "prefill.vision.merger", "prefill.logits", "cached.cache.0.recurrent_states")


def compare(first, second):
    import numpy as np
    manifests, pins = [], []
    for path in (first, second):
        root = path.parent
        pins.append(json.loads((root / "capture.json").read_text()))
        manifest = json.loads((root / "taps.json").read_text())
        if manifest["version"] != 1 or manifest["layout"] != "numpy C":
            raise ValueError("Unexpected tap manifest")
        manifests.append(manifest["tensors"])
    a, b = pins
    if a["source_hashes"] != SOURCE or a["upstream_hashes"] != UPSTREAM:
        raise ValueError("Unexpected reference pins")
    for key in ("source", "revision", "upstream", "source_hashes", "upstream_hashes", "versions", "threads",
                "max_new_tokens", "stops", "enable_thinking", "rendered_prompt", "image_sha256", "rgb_sha256",
                "size", "prompt_tokens", "grid"):
        if a[key] != b[key]:
            raise ValueError(f"Different control: {key}")
    differences = {}
    with np.load(first) as x, np.load(second) as y:
        for key in KEYS:
            left, right = x[key], y[key]
            for tensor, manifest in zip((left, right), manifests):
                spec = manifest[key]
                if (tensor.dtype != np.float32 or spec["dtype"] != "float32"
                        or list(tensor.shape) != spec["shape"] or not np.isfinite(tensor).all()
                        or hashlib.sha256(tensor.tobytes()).hexdigest() != spec["sha256"]):
                    raise ValueError(f"Unverified tap: {key}")
            if left.shape != right.shape:
                raise ValueError(f"Different shape: {key}")
            delta = np.abs(left - right)
            differences[key] = dict(max_abs=float(delta.max()), row=int(delta.argmax()) // delta.shape[-1])
    return dict(bf16_equal=a["bf16"] == b["bf16"], f32_equal=a["f32"] == b["f32"], differences=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))
