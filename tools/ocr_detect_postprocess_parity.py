#!/usr/bin/env python3
"""DB postprocess parity: native ocr_detect vs upstream PaddleOCR DBPostProcess.

Both sides read the same synthetic probability maps (text lines at several
tilts, soft edges, background noise), so this isolates box geometry and
scoring from the detector network. The reference is the pinned upstream source
(PaddleOCR dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf,
ppocr/postprocess/db_postprocess.py), imported unmodified from a checkout given
on the command line; it needs numpy, opencv, shapely, pyclipper and paddle.

Gates per map: the same number of boxes, every native box matched to a
reference box with polygon IoU >= 0.85 and corner distance <= 2.5 px. Exits
nonzero when any map fails.

usage: python tools/ocr_detect_postprocess_parity.py --paddleocr DIR \
           --dump build/ocr-detect-postprocess-dump [--workdir DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# PP-OCRv6 detector call (ppocrv6_det.cpp): thresh 0.2 (official inference.yml),
# box_thresh 0.6, unclip 1.4, no dilation, fast score.
THRESH, BOX_THRESH, UNCLIP = 0.2, 0.6, 1.4


def make_map(h: int, w: int, lines: list[tuple[float, float, float, float, float]], seed: int) -> np.ndarray:
    """lines: (cx, cy, length, thickness, angle_deg). Soft-edged bands at 0.95."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = np.clip(rng.normal(0.02, 0.01, (h, w)), 0, 0.08).astype(np.float32)
    for cx, cy, length, thick, ang in lines:
        a = math.radians(ang)
        u = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)
        v = -(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)
        du = np.clip(length / 2 - np.abs(u) + 0.5, 0, 1)
        dv = np.clip(thick / 2 - np.abs(v) + 0.5, 0, 1)
        m = np.maximum(m, 0.95 * du * dv)
    return m


CASES = {
    "flat": [(200, 40, 300, 8, 0.0), (200, 80, 260, 8, 0.0), (200, 120, 320, 8, 0.0)],
    "tilt_1.5": [(200, 40, 300, 8, 1.5), (200, 80, 300, 8, 1.5), (200, 120, 300, 8, 1.5)],
    "tilt_2.5": [(200, 40, 330, 7, 2.5), (200, 76, 330, 7, 2.5), (200, 112, 330, 7, 2.5)],
    "tilt_-3": [(200, 50, 300, 9, -3.0), (200, 100, 300, 9, -3.0)],
    "tilt_8": [(200, 60, 260, 10, 8.0), (200, 130, 260, 10, 8.0)],
    "mixed": [(120, 40, 180, 8, 4.0), (300, 60, 140, 6, -6.0), (200, 130, 300, 12, 1.0)],
    "short_words": [(60, 50, 50, 10, 2.0), (140, 50, 70, 10, 2.0), (250, 55, 110, 10, 2.0)],
}


def native_boxes(dump: str, path: Path, h: int, w: int) -> list[dict]:
    out = subprocess.run([dump, str(path), str(h), str(w), str(THRESH), str(BOX_THRESH), str(UNCLIP), "0"],
                         capture_output=True, text=True, check=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def reference_boxes(post, m: np.ndarray) -> list[np.ndarray]:
    h, w = m.shape
    res = post({"maps": m[None, None]}, np.array([[h, w, 1.0, 1.0]], dtype=np.float32))[0]
    return [np.asarray(b, dtype=np.float32) for b in res["points"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paddleocr", required=True, type=Path, help="PaddleOCR checkout (pinned dab3fe3)")
    ap.add_argument("--dump", required=True, help="ocr-detect-postprocess-dump executable")
    ap.add_argument("--workdir", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(a.paddleocr))
    from ppocr.postprocess.db_postprocess import DBPostProcess  # noqa: E402
    from shapely.geometry import Polygon  # noqa: E402

    post = DBPostProcess(thresh=THRESH, box_thresh=BOX_THRESH, max_candidates=3000, unclip_ratio=UNCLIP,
                         use_dilation=False, score_mode="fast", box_type="quad")
    work = a.workdir or Path(tempfile.mkdtemp(prefix="dbpp-parity-"))
    work.mkdir(parents=True, exist_ok=True)
    h, w = 170, 400
    failures = 0
    for i, (name, lines) in enumerate(CASES.items()):
        m = make_map(h, w, lines, seed=1000 + i)
        path = work / f"{name}.f32"
        m.astype("<f4").tofile(path)
        nat = native_boxes(a.dump, path, h, w)
        ref = reference_boxes(post, m)
        ious, dists = [], []
        for nb in nat:
            q = np.asarray(nb["quad"], dtype=np.float32)
            pn = Polygon(q)
            best, best_ref = 0.0, None
            for rb in ref:
                pr = Polygon(rb)
                iou = pn.intersection(pr).area / max(1e-6, pn.union(pr).area)
                if iou > best:
                    best, best_ref = iou, rb
            ious.append(best)
            if best_ref is not None:
                # Corner distance after matching each native corner to its nearest reference corner.
                dists.append(max(float(np.min(np.linalg.norm(best_ref - c, axis=1))) for c in q))
        ok = len(nat) == len(ref) and all(x >= 0.85 for x in ious) and all(d <= 2.5 for d in dists)
        failures += not ok
        print(f"{name:12s} native={len(nat)} ref={len(ref)} min_iou={min(ious, default=0):.4f} "
              f"max_corner_px={max(dists, default=float('nan')):.2f} "
              f"angles={[round(b['angle'], 2) for b in nat]} {'PASS' if ok else 'FAIL'}")
    print(f"{len(CASES) - failures}/{len(CASES)} maps pass")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
