#!/usr/bin/env python3
"""Compare the native line images with Kraken's extract_polygons, byte by byte.

    python tests/test_kraken_line_image.py [--binary build/test-kraken-line-image]
                                           [--page scan.png --lines lines.json]

Needs `pip install kraken==7.3` and is skipped without it. The default input is
a generated page with straight, bent, steep, rising, right-to-left and random
lines. --lines takes [{"baseline": [[x, y], ...], "boundary": [[x, y], ...]}]
or an object with such a list under "lines".
"""
import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def generated_page():
    rng = np.random.default_rng(7)
    page = np.kron(rng.integers(1, 256, (80, 110, 3), dtype=np.uint8), np.ones((10, 10, 1), np.uint8))
    page = np.clip(page.astype(int) + rng.integers(-20, 20, page.shape), 0, 255).astype(np.uint8)
    rnd, lines = random.Random(7), []

    def add(baseline, up, down):
        band = [[x, y - up] for x, y in baseline] + [[x, y + down] for x, y in reversed(baseline)]
        clip = lambda pts: [[min(max(int(x), 0), 1099), min(max(int(y), 0), 799)] for x, y in pts]
        lines.append({"baseline": clip(baseline), "boundary": clip(band)})

    add([[50, 100], [900, 100]], 40, 15)
    add([[50, 200], [900, 260]], 40, 15)
    add([[900, 300], [50, 280]], 40, 15)
    add([[500, 700], [520, 80]], 30, 30)
    add([[50 + 30 * i, 400 + 30 * math.sin(i / 4)] for i in range(30)], 35, 12)
    for _ in range(200):
        n = rnd.choice([2, 2, 3, 4, 7, 40])
        x, y, step = rnd.uniform(0, 500), rnd.uniform(60, 740), rnd.uniform(4, 900 / n)
        baseline = [[x, y]]
        for _ in range(n - 1):
            baseline.append([baseline[-1][0] + step, baseline[-1][1] + rnd.uniform(-0.4, 0.4) * step])
        add(baseline, rnd.uniform(5, 60), rnd.uniform(3, 30))
        if rnd.random() < 0.5:  # ragged outline, closed like Kraken's own
            edge = lines[-1]["boundary"]
            edge[:] = [[min(max(px + rnd.randint(-3, 3), 0), 1099), min(max(py + rnd.randint(-3, 3), 0), 799)] for px, py in edge]
            edge.append(edge[0])
    return page, lines


def kraken_lines(page, lines):
    from kraken.containers import BaselineLine, Segmentation
    from kraken.lib.segmentation import extract_polygons
    from PIL import Image

    image, out = Image.fromarray(page), []
    for k, line in enumerate(lines):
        seg = Segmentation(type="baselines", imagename="", text_direction="horizontal-lr", script_detection=False,
                           lines=[BaselineLine(id=str(k), baseline=line["baseline"], boundary=line["boundary"])],
                           regions={}, line_orders=[])
        try:
            out.append(np.array(next(extract_polygons(image, seg))[0]))
        except (ValueError, ZeroDivisionError):
            out.append(None)
    return out


def native_lines(binary, page, lines):
    channels = 1 if page.ndim == 2 else page.shape[2]
    with tempfile.TemporaryDirectory() as tmp:
        raw, txt, out = Path(tmp, "page.raw"), Path(tmp, "lines.txt"), Path(tmp, "out.bin")
        raw.write_bytes(page.tobytes())
        txt.write_text("\n".join(" ".join(map(str, [len(l["baseline"]), len(l["boundary"])]
                                              + [v for p in l["baseline"] + l["boundary"] for v in p])) for l in lines))
        run = subprocess.run([str(binary), str(raw), str(page.shape[1]), str(page.shape[0]), str(channels), str(txt), str(out)],
                             check=True, capture_output=True, text=True)
        data, pos, images = out.read_bytes(), 0, []
    for _ in lines:
        w, h = np.frombuffer(data, np.int32, 2, pos)
        pos += 8
        shape = (h, w) if channels == 1 else (h, w, channels)
        images.append(np.frombuffer(data, np.uint8, int(w) * int(h) * channels, pos).reshape(shape) if w else None)
        pos += int(w) * int(h) * channels
    assert pos == len(data)
    return images, run.stdout.strip()


def compare(binary, page, lines, name):
    ours, timing = native_lines(binary, page, lines)
    theirs = kraken_lines(page, lines)
    exact = size = refused = 0
    worst, wrong = 0, []
    for k, (a, b) in enumerate(zip(ours, theirs)):
        if b is None or not b.size:
            refused += 1
        elif a is None or a.shape != b.shape:
            size += 1
            wrong.append((k, None if a is None else a.shape, b.shape))
        elif np.array_equal(a, b):
            exact += 1
        else:
            diff = np.abs(a.astype(int) - b)
            worst = max(worst, int(diff.max()))
            wrong.append((k, int(diff.max()), int((diff > 0).sum()), a.size))
    print(f"{name}: {exact} of {len(lines) - refused} identical, {size} of another size, largest difference {worst}, "
          f"{refused} refused by Kraken; {timing}")
    for item in wrong[:8]:
        print("  ", *item)
    return not wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", type=Path, default=ROOT / "build" / "test-kraken-line-image")
    ap.add_argument("--page", type=Path)
    ap.add_argument("--lines", type=Path)
    args = ap.parse_args()
    try:
        import kraken  # noqa: F401
        from PIL import Image
    except ImportError:
        print("SKIP: kraken is not installed")
        return 0
    if args.page:
        lines = json.loads(args.lines.read_text())
        lines = lines["lines"] if isinstance(lines, dict) else lines
        Image.MAX_IMAGE_PIXELS = None
        return 0 if compare(args.binary, np.array(Image.open(args.page).convert("RGB")), lines, args.page.name) else 1
    page, lines = generated_page()
    ok = compare(args.binary, page, lines, "RGB")
    return 0 if compare(args.binary, page[:, :, 1].copy(), lines, "grey") and ok else 1


if __name__ == "__main__":
    sys.exit(main())
