#!/usr/bin/env python3
"""Compare upstream kraken 7 BLLA segmentation with the native CrispEmbed runtime.

Runs the real kraken 7 model (``net.predict`` / ``_compute_segmentation_map``)
on a page image, then compares its full-resolution sigmoid probability map and
vectorized baselines against the native runtime's heatmap (nearest-upsampled
from the 1/4-resolution output, which is pointwise identical to upstream's
``F.interpolate(o, size=scal_im.shape)`` + sigmoid) and JSON output.

Requires kraken>=7 in the Python environment. Usage:
  python tools/parity_kraken_blla_page.py \
    --model ktivseg_e10.safetensors --image page.png \
    --native-json native.json --native-heatmap native_hm.bin \
    --output parity.json
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")


def read_heatmap_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    c, h, w = struct.unpack("<3i", raw[:12])
    return np.frombuffer(raw[12:], dtype="<f4").reshape(c, h, w).copy()


def polyline_points(poly, step=4.0):
    pixels = np.asarray(poly, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[0] == 0:
        return np.zeros((0, 2))
    pts = []
    for i in range(len(pixels) - 1):
        a, b = pixels[i], pixels[i + 1]
        d = float(np.hypot(*(b - a)))
        n = max(1, int(math.ceil(d / step)))
        for k in range(n):
            t = k / n
            pts.append(a + (b - a) * t)
    pts.append(pixels[-1])
    return np.asarray(pts)


def nearest_distances(points: np.ndarray, other: np.ndarray) -> np.ndarray:
    if len(points) == 0 or len(other) == 0:
        return np.zeros((0,))
    # chunked distance computation to bound memory
    out = np.empty(len(points), dtype=np.float64)
    for i in range(0, len(points), 256):
        chunk = points[i:i + 256]
        d = np.sqrt(((chunk[:, None, :] - other[None, :, :]) ** 2).sum(axis=2))
        out[i:i + 256] = d.min(axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--native-json", required=True)
    ap.add_argument("--native-heatmap", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from PIL import Image
    from kraken.models import load_models
    from kraken.configs import SegmentationInferenceConfig

    net = load_models(args.model)[0]
    net.prepare_for_inference(SegmentationInferenceConfig())
    im = Image.open(args.image)
    captured = {}
    orig = net._compute_segmentation_map

    def wrapped(image):
        res = orig(image)
        captured["res"] = res
        return res

    net._compute_segmentation_map = wrapped
    seg = net.predict(im)
    net._compute_segmentation_map = orig
    res = captured["res"]
    ref_map = res["heatmap"]
    if ref_map.ndim == 2:
        ref_map = ref_map[None]
    ref_map = ref_map.astype(np.float32)

    native_map = read_heatmap_bin(Path(args.native_heatmap))
    native = json.loads(Path(args.native_json).read_text())

    # Upstream heatmap is full model-resized resolution (1800 x Wres); native is
    # 1/4 resolution. Nearest upsample native -> upstream shape (pointwise
    # identical to sigmoid(nearest_upsample(logits))).
    ref_h, ref_w = ref_map.shape[1], ref_map.shape[2]
    c, h, w = native_map.shape
    ys = (np.arange(ref_h) * h // ref_h).clip(0, h - 1)
    xs = (np.arange(ref_w) * w // ref_w).clip(0, w - 1)
    up = native_map[:, ys][:, :, xs]

    diff = np.abs(up - ref_map)
    dot = float(np.dot(up.ravel().astype(np.float64), ref_map.ravel().astype(np.float64)))
    denom = float(np.linalg.norm(up.ravel().astype(np.float64)) * np.linalg.norm(ref_map.ravel().astype(np.float64)) + 1e-30)
    cos = dot / denom
    arg_native = up.argmax(axis=0)
    arg_ref = ref_map.argmax(axis=0)
    argmax_mismatch = int((arg_native != arg_ref).sum())
    total_pixels = int(arg_ref.size)

    def mask_iou(a, b):
        inter = int((a & b).sum())
        union = int((a | b).sum())
        return inter / union if union else 1.0

    per_class = {}
    for k, name in enumerate(["start_separator", "end_separator", "baseline", "region"]):
        per_class[name] = {
            "max_abs": float(diff[k].max()),
            "mean_abs": float(diff[k].mean()),
            "mask_iou_0.5": mask_iou(up[k] >= 0.5, ref_map[k] >= 0.5),
            "mask_iou_0.3": mask_iou(up[k] >= 0.3, ref_map[k] >= 0.3),
        }

    # Baselines: upstream vectorized BaselineLine list vs native JSON lines.
    up_baselines = []
    for line in seg.lines:
        pts = [[float(x), float(y)] for x, y in line.baseline]
        up_baselines.append(pts)
    nat_lines = native.get("lines", [])
    nat_baselines = [l.get("baseline", []) for l in nat_lines]

    up_pts = np.concatenate([polyline_points(b) for b in up_baselines], axis=0) if up_baselines else np.zeros((0, 2))
    nat_pts = np.concatenate([polyline_points(b) for b in nat_baselines], axis=0) if nat_baselines else np.zeros((0, 2))
    up_to_nat = nearest_distances(up_pts, nat_pts)
    nat_to_up = nearest_distances(nat_pts, up_pts)

    # Midpoint matching: how many upstream line midpoints sit within 25 px of a
    # native line midpoint (and the reverse).
    def midpoints(baselines):
        mids = []
        for b in baselines:
            if not b:
                continue
            a = np.asarray(b, dtype=np.float64)
            mids.append(0.5 * (a[0] + a[-1]))
        return np.asarray(mids) if mids else np.zeros((0, 2))

    up_mids, nat_mids = midpoints(up_baselines), midpoints(nat_baselines)
    if len(up_mids) and len(nat_mids):
        d_un = np.sqrt(((up_mids[:, None] - nat_mids[None, :]) ** 2).sum(2)).min(1)
        d_nu = np.sqrt(((nat_mids[:, None] - up_mids[None, :]) ** 2).sum(2)).min(1)
        mid_within_25_up = float((d_un <= 25.0).mean())
        mid_within_25_nat = float((d_nu <= 25.0).mean())
        mid_median_up = float(np.median(d_un))
    else:
        mid_within_25_up = mid_within_25_nat = mid_median_up = 0.0

    up_regions = sum(len(v) for v in seg.regions.values())
    result = {
        "upstream": "isaacmg/kraken-genizah-segmenter (kraken 7 TorchVGSLModel)",
        "image": str(args.image),
        "image_size": [im.width, im.height],
        "heatmap_shape_ref": list(ref_map.shape),
        "heatmap_shape_native": list(native_map.shape),
        "prob_map": {
            "cos_global": cos,
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "rms": float(np.sqrt((diff.astype(np.float64) ** 2).mean())),
            "class_argmax_mismatches": argmax_mismatch,
            "class_argmax_total": total_pixels,
            "class_argmax_agree": 1.0 - argmax_mismatch / max(1, total_pixels),
            "per_class": per_class,
        },
        "baselines": {
            "upstream_count": len(up_baselines),
            "native_count": len(nat_lines),
            "regions_upstream": up_regions,
            "regions_native": len(native.get("regions", [])),
            "upstream_polyline_to_native_point_px": {
                "median": float(np.median(up_to_nat)) if len(up_to_nat) else None,
                "mean": float(up_to_nat.mean()) if len(up_to_nat) else None,
                "p95": float(np.percentile(up_to_nat, 95)) if len(up_to_nat) else None,
            },
            "native_polyline_to_upstream_point_px": {
                "median": float(np.median(nat_to_up)) if len(nat_to_up) else None,
                "mean": float(nat_to_up.mean()) if len(nat_to_up) else None,
                "p95": float(np.percentile(nat_to_up, 95)) if len(nat_to_up) else None,
            },
            "midpoint_within_25px_upstream_fraction": mid_within_25_up,
            "midpoint_within_25px_native_fraction": mid_within_25_nat,
            "midpoint_median_px_upstream_to_native": mid_median_up,
            "native_columns": sorted({int(l.get("column", 0)) for l in nat_lines}),
        },
        "upstream_baselines": up_baselines,
        "native_baselines": nat_baselines,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("upstream_baselines", "native_baselines")},
                     indent=2))


if __name__ == "__main__":
    main()
