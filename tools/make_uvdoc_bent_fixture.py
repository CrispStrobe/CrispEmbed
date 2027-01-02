#!/usr/bin/env python3
"""Render a bent "photographed" sheet fixture from a flat page scan.

Synthetic warp used as the UVDoc dewarping fixture: the output page is mapped
back to the source with a smooth curl (horizontal shift growing with y and a
vertical wave) so the grid bend exceeds the upstream 7.5 degree flatten
threshold.  The source page is the public-domain World Almanac 1918 page 51
scan (see tests/data/heocr-page-helpers/fixture.json).

Usage:
  python3 tools/make_uvdoc_bent_fixture.py --source flat.png --output bent.png
"""

import argparse
import math

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--curl", type=float, default=0.10)
    ap.add_argument("--wave", type=float, default=0.06)
    args = ap.parse_args()
    img = Image.open(args.source).convert("RGB")
    w, h = img.size
    cw, ch = w // args.cells, h // args.cells

    def src_at(x, y):
        u, v = x / w, y / h
        sx = u * w + args.curl * w * math.sin(2.0 * math.pi * v) * 0.5
        sy = v * h + args.wave * h * math.sin(math.pi * u) * (v - 0.5) * 2.0
        return sx, sy

    mesh = []
    for i in range(args.cells):
        for j in range(args.cells):
            x0, y0 = j * cw, i * ch
            x1, y1 = x0 + cw, y0 + ch
            quad = []
            for (qx, qy) in ((x0, y0), (x0, y1), (x1, y1), (x1, y0)):
                quad.extend(src_at(qx, qy))
            mesh.append(((x0, y0, x1, y1), quad))
    out = img.transform((w, h), Image.Transform.MESH, mesh, Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    out.save(args.output)


if __name__ == "__main__":
    main()
