"""Trace the boxes that score_undilated adds to their pixels and to their effect on the text.

  python3 fragments.py SYNTH_PAGES     write hosted/followup-fragments.json
  python3 fragments.py --summary       print the table from that file

SYNTH_PAGES is the folder with the 20 synthetic pages. Offline only: boxes and text come
from hosted/gate-capture.json. Nothing here is part of the runtime.

`cost` is the number of edits a box adds: edits of the page minus edits without that box.
`ink` counts dark pixels that belong to text. ocr_synth_corpus.py draws its specks from a
known seed, so on the noise pages a dark pixel it did not write is text. It is a fact about
the render and uses no prediction. `stroke` is the height, in detector pixels, of the
tallest connected foreground component in the box.

Candidate rule, not implemented: a box that only passes because of the gate needs
stroke >= 4. Four pixels is the stride of the detector's finest feature map. The noise
pages were already known when the rule was written, so they cannot confirm it.
"""
import json
from pathlib import Path
import random
import sys

import evaluate
import gate_import
import gate_score as gs

OUT = evaluate.HERE / "hosted"
ROOT = evaluate.HERE.parents[4]
STRIDE = 4
SEED, PER_SPECK = 20260801, 40  # ocr_synth_corpus.py: default seed, w * h // 40 specks


def tallest(mask):
    """Height of the tallest 8-connected component of a boolean image."""
    mask, best = mask.copy(), 0
    rows, cols = mask.shape
    for y, x in zip(*mask.nonzero()):
        if not mask[y, x]:
            continue
        mask[y, x] = False
        todo, low = [(y, x)], y
        while todo:
            a, b = todo.pop()
            low = max(low, a)
            for i in range(max(0, a - 1), min(rows, a + 2)):
                for j in range(max(0, b - 1), min(cols, b + 2)):
                    if mask[i, j]:
                        mask[i, j] = False
                        todo.append((i, j))
        best = max(best, low - y + 1)  # the scan is by rows, so y is the top
    return int(best)


def stroke(gray, box, scale):
    """Foreground is the smaller side of the crop's mid-range threshold."""
    x, y, w, h = box[:4]
    crop = gray[int(y):int(y + h) + 1, int(x):int(x + w) + 1]
    dark = crop < (int(crop.min()) + int(crop.max())) / 2
    return round(tallest(dark if dark.mean() <= 0.5 else ~dark) * scale, 2)


def text_ink(gray, seed):
    """Dark pixels the speck generator did not write. Fails if the seed does not fit the page."""
    h, w = gray.shape
    rng, specks = random.Random(seed), {}
    for _ in range(w * h // PER_SPECK):
        x, y = rng.randrange(w), rng.randrange(h)
        specks[y, x] = rng.choice((0, 255))
    if any(gray[k] != v for k, v in specks.items()):
        raise SystemExit("the specks do not match the page")
    ink = gray < 128
    for k in specks:
        ink[k] = False
    return ink


def trace(page, off, on, gray, ink=None):
    """Every added box with its cost, and the page's edits off, on and with the rule."""
    gold, scale = gs.norm(page["text"]), evaluate.scale_of(page["size"], 1)
    edits = lambda rows: gs.distance(gold, gs.norm(gs.assembled(rows)))
    known, full, added, keep = {tuple(r["box"][:4]) for r in off}, edits(on), [], []
    for i, r in enumerate(on):
        new = tuple(r["box"][:4]) not in known
        tall = stroke(gray, r["box"], scale) if new else None
        if not new or tall >= STRIDE:
            keep.append(r)
        if new:
            row = dict(box=[round(v, 1) for v in r["box"][:4]], det=round(r["box"][4], 4), rec=round(r["rec"], 4),
                       text=r["text"], cost=full - edits(on[:i] + on[i + 1:]), stroke=tall)
            if ink is not None:
                x, y, w, h = r["box"][:4]
                row["ink"] = int(ink[int(y):int(y + h) + 1, int(x):int(x + w) + 1].sum())
            added.append(row)
    return dict(edits=dict(off=edits(off), on=full, rule=edits(keep)), added=added)


def despeckle(gray, limit=0.25):
    """scan_cleanup_despeckle with its default limit, ported to check it on the noise pages."""
    import numpy as np
    g = gray.astype(np.float32) / 255
    at = {(i, j): g[1 + i:g.shape[0] - 1 + i, 1 + j:g.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)}
    middle, median = at[0, 0], np.median(np.stack(list(at.values())), 0)
    line = np.zeros(middle.shape, bool)
    for i, j in ((0, 1), (1, 0), (1, -1), (1, 1)):
        line |= (abs(at[i, j] - middle) < limit) & (abs(at[-i, -j] - middle) < limit)
    out = g.copy()
    out[1:-1, 1:-1] = np.where((abs(middle - median) > limit) & ~line, median, middle)
    return out


def specks_left(gray, ink):
    """Dark pixels before and after the filter, below the last text row and in text."""
    below, after = int(ink.any(1).nonzero()[0][-1]) + 1, despeckle(gray) < 0.5
    return dict(below_text=[int((gray[below:] < 128).sum()), int(after[below:].sum())],
                text=[int(ink.sum()), int((after & ink).sum())])


def passing(found, ink):
    """Candidate components with and without text ink, and how many reach the 0.5 floor."""
    fx, fy = ink.shape[1] / found["map"][0], ink.shape[0] / found["map"][1]
    out = {k: dict(count=0, default=0, gate=0, highest_gate_score=0) for k in ("text", "no_text")}
    for x, y, w, h, ring, bare in found["boxes"]:
        part = ink[int(max(0, y) * fy):int((y + h) * fy) + 1, int(max(0, x) * fx):int((x + w) * fx) + 1]
        row = out["text" if part.any() else "no_text"]
        row["count"] += 1
        row["default"] += ring >= 0.5
        row["gate"] += bare >= 0.5
        row["highest_gate_score"] = max(row["highest_gate_score"], bare)
    return out


def main(synth):
    import numpy as np
    from PIL import Image
    pages = {p["name"]: p for p in json.loads((evaluate.HERE / "gate_pages.json").read_text(encoding="utf-8"))["pages"]}
    capture = gate_import.unpack(json.loads((OUT / "gate-capture.json").read_text(encoding="utf-8")))["pages"]
    boxes = json.loads((OUT / "followup-capture.json").read_text(encoding="utf-8"))["candidates"]
    out = dict(schema="det01-fragments-v1", stride=STRIDE, pages={}, candidates={})
    for name, run in capture.items():
        page = pages[name]
        gray = np.array(Image.open(Path(synth) / page["synth"] if "synth" in page else ROOT / page["image"]).convert("L"))
        ink = text_ink(gray, SEED + int(name[6:8]) * 5 + 2) if name.endswith("_noise") else None
        if ink is not None:
            out["candidates"][name] = dict(passing(boxes[name], ink), despeckle=specks_left(gray, ink))
        out["pages"][name] = trace(page, *(run["arms"][a]["regions"] for a in ("unset", "on")), gray, ink)
    (OUT / "followup-fragments.json").write_text(gs.dump(out))


def summary(data):
    lines = ["| Pages | Added boxes | Raise edits | Of these, below the stroke limit | Lower edits | Of these, below "
             "the stroke limit | Edits off / on / with rule |", "|---|---:|---:|---:|---:|---:|---|"]
    for label, pick in (("noise", True), ("other", False)):
        rows = [p for n, p in data["pages"].items() if n.endswith("_noise") == pick]
        added = [b for p in rows for b in p["added"]]
        short = lambda bs: sum(b["stroke"] < data["stride"] for b in bs)
        worse, better = [b for b in added if b["cost"] > 0], [b for b in added if b["cost"] < 0]
        total = " / ".join(str(sum(p["edits"][k] for p in rows)) for k in ("off", "on", "rule"))
        lines.append(f"| {len(rows)} {label} | {len(added)} | {len(worse)} | {short(worse)} | {len(better)} | {short(better)} "
                     f"| {total} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if sys.argv[1] != "--summary":
        main(sys.argv[1])
    print(summary(json.loads((OUT / "followup-fragments.json").read_text(encoding="utf-8"))), end="")
