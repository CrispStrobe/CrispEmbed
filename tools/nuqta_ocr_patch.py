#!/usr/bin/env python3
"""Measure the 0.8B patch projection on pinned F32 inputs against a float64 control."""
import argparse
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import SOURCE, UPSTREAM, check, digest
from nuqta_ocr_isolate import raw_tensor, check_stats
from nuqta_ocr_report import summarize

PIXELS = "input.pixel_values"
PATCH = "prefill.vision.patch_embed"


def delta(value, control):
    import numpy as np
    if value.shape != control.shape or not np.isfinite(value).all() or not np.isfinite(control).all():
        raise ValueError("Invalid patch comparison")
    d = np.abs(value.astype(np.float64) - control)
    i = int(d.argmax())
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), rms=float(np.sqrt((d*d).mean())),
                row=i // d.shape[1], channel=i % d.shape[1],
                value=float(value.flat[i]), control=float(control.flat[i]))


def project(pixels, weight, bias, original, native):
    import numpy as np
    n = len(pixels)
    if (pixels.shape != (n, 1536) or not 1 <= n <= 1024 or weight.shape != (768, 3, 2, 16, 16)
            or bias.shape != (768,) or original.shape != (n, 768) or native.shape != original.shape
            or any(t.dtype != np.float32 for t in (pixels, weight, bias, original, native))):
        raise ValueError("Unexpected patch profile")
    # One input patch per row. The original Conv3d has one output position
    # per patch. Both operands use C, T, H, W order after the batch axis.
    product = pixels.astype(np.float64) @ weight.reshape(768, 1536).astype(np.float64).T
    control = product + bias
    rounded = control.astype(np.float32)
    split = product.astype(np.float32) + bias
    return dict(native_vs_original=delta(native, original), original_vs_f64=delta(original, control),
                native_vs_f64=delta(native, control), rounded_vs_original=delta(rounded, original),
                split_vs_original=delta(split, original), split_vs_rounded=delta(split, rounded),
                elements=n*768, original_matches_rounded=int((original == rounded).sum()),
                native_matches_rounded=int((native == rounded).sum()))


def measure(model, source, log, raw):
    import numpy as np
    from safetensors import safe_open
    pins = json.loads((source.parent / "capture.json").read_text())
    manifest = json.loads((source.parent / "taps.json").read_text())
    if (pins["source_hashes"] != SOURCE or pins["upstream_hashes"] != UPSTREAM
            or manifest["version"] != 1 or manifest["layout"] != "numpy C"):
        raise ValueError("Unexpected original")
    run = summarize(log, pins["f32"]["ids"], "f32")
    records = {p[1]: p[2:] for p in map(str.split, log.read_text().splitlines()) if p and p[0] == "DIFF"}
    with np.load(source) as arrays:
        pixels, original = arrays[PIXELS], arrays[PATCH]
    for name, a in [(PIXELS, pixels), (PATCH, original)]:
        spec = manifest["tensors"][name]
        if (spec["shape"] != list(a.shape) or spec["dtype"] != "float32"
                or spec["sha256"] != hashlib.sha256(a.tobytes()).hexdigest()):
            raise ValueError(f"Unverified original {name}")
    native = raw_tensor(raw, PATCH, original.shape)
    if not check_stats(pixels, pixels, records[PIXELS]) or not check_stats(native, original, records[PATCH]):
        raise ValueError("Native log mismatch")
    check(model, {"model.safetensors": SOURCE["model.safetensors"]})
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as f:
        weight, bias = (f.get_tensor("model.visual.patch_embed.proj." + suffix).float().numpy()
                        for suffix in ("weight", "bias"))
    return dict(image_sha256=pins["image_sha256"], log_sha256=run["log_sha256"],
                manifest_sha256=digest(source.parent / "taps.json"), native_sha256=digest(raw / (PATCH + ".f32")),
                numpy=np.__version__, **project(pixels, weight, bias, original, native))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "log", "raw"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.model, args.source, args.log, args.raw), indent=2))
