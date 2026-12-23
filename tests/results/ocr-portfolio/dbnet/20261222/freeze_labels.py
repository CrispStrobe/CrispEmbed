#!/usr/bin/env python3
"""Freeze word boxes for the DET-01 form and receipt from pixels and the T1 transcript.

Windows were read off the source images by eye. Each box is the tight ink extent
inside its window. No detector output is an input to this script.

Usage: python freeze_labels.py [--check]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
IMAGES = ROOT / "tests/regression/images/cc0"

# Receipt text rows (y0, y1), excluding the printed rules. Word boxes are
# ink runs split where consecutive ink columns are more than WORD_GAP apart. On this
# page gaps inside words reach 12 px and gaps between words start at 14 px.
RECEIPT_ROWS = [
    (22, 44), (44, 64), (64, 84), (94, 114), (114, 136), (153, 173), (173, 195), (198, 219),
    (223, 244), (248, 269), (273, 295), (298, 319), (333, 353), (353, 373), (373, 393), (393, 414),
    (433, 453), (454, 475)]
WORD_GAP = 12
# Darkest-channel limits below the flat backgrounds (form 243, receipt 240).
INK = {"form": 190, "receipt": 215}

# Form lines in transcript order: [(word, window, snap)]. snap is False where the
# button gradient or the dropdown edge would be counted as ink.
FORM_LINES = [
    [("Input", (3, 4, 19, 13), True)],
    [("Texte", (7, 18, 28, 27), True)],
    [("Number", (7, 36, 36, 45), True)],
    [("Date", (7, 57, 24, 66), True)],
    [("Password", (7, 78, 44, 87), True)],
    [("a", (7, 99, 12, 108), True), ("label", (13, 99, 31, 108), True)],
    [("ANOTHER", (49, 99, 88, 109), True), ("LABEL", (89, 99, 116, 109), True)],
    [("Yet", (121, 99, 133, 108), True), ("another", (133, 99, 156, 108), True),
     ("label", (157, 99, 173, 108), True)],
    [("combo", (3, 119, 24, 127), True), ("suggest", (24, 119, 50, 128), True)],
    [("F", (9, 131, 15, 139), True)],
    [("Finland", (9, 143, 36, 152), True)],
    [("France", (9, 157, 35, 166), True)],
    [("checkbox1", (18, 171, 55, 174), False)],
    [("checkbox2", (18, 182, 56, 191), True)],
    [("checkbox3", (18, 197, 56, 206), True)],
    [("Code/labelle", (3, 214, 40, 223), True)],
    [("code-lib", (7, 228, 36, 237), True)],
    [("code", (7, 246, 26, 255), True)],
    [("Button", (3, 280, 24, 289), True)],
    [("Rechercher", (39, 293, 78, 300), False)],
    [("Disable", (97, 293, 122, 300), False), ("button", (123, 293, 146, 300), False)],
    [("TEXTAREA", (237, 4, 272, 13), True)],
    [("Texte", (241, 18, 262, 27), True)],
    [("Radio", (237, 106, 256, 115), True)],
    [("Drag", (254, 117, 272, 128), True), ("and", (272, 117, 286, 127), True),
     ("drop", (287, 117, 304, 128), True), ("frames", (304, 117, 330, 127), True)],
    [("Fixe", (354, 117, 371, 127), True), ("frames", (371, 117, 397, 127), True)]]
# Visible glyphs the transcript omits: a prediction on them is neither a hit nor
# a false positive. The transcript also keeps the mostly hidden checkbox1.
FORM_IGNORE = [
    ("required asterisk", (45, 34, 49, 39)), ("help icon", (99, 54, 113, 68)),
    ("combo arrow", (71, 129, 81, 142)), ("occluded legend", (2, 154, 9, 163)),
    ("checkbox glyph 1", (9, 170, 18, 176)), ("checkbox glyph 2", (9, 181, 18, 191)),
    ("checkbox glyph 3", (9, 196, 18, 206)), ("help icon", (69, 224, 83, 238)),
    ("help icon", (161, 242, 175, 256)), ("radio glyph", (244, 116, 254, 126)),
    ("radio glyph", (345, 116, 355, 126))]
FORM_OCCLUDED = {"checkbox1"}


def load(name):
    raw = (IMAGES / name).read_bytes()
    rgb = np.asarray(Image.open(IMAGES / name).convert("RGB"))
    return raw, rgb


def snap(rgb, window, limit=INK["form"]):
    """Tight half-open extent of pixels whose darkest channel is below limit."""
    x0, y0, x1, y1 = window
    ink = rgb[y0:y1, x0:x1].min(axis=2) < limit
    ys, xs = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if not len(xs):
        raise ValueError(f"no ink in {window}")
    return [int(x0 + xs[0]), int(y0 + ys[0]), int(x0 + xs[-1] + 1), int(y0 + ys[-1] + 1)]


def receipt_words(rgb, row, expected):
    y0, y1 = row
    ink = rgb.min(axis=2) < INK["receipt"]
    if ink[y0 - 1:y0 + 1].any(1).all() or ink[y1 - 1:y1 + 1].any(1).all():
        raise ValueError(f"{row}: row window cuts through ink")
    cols = np.flatnonzero(ink[y0:y1].any(0))
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > WORD_GAP) + 1)
    if len(runs) != len(expected):
        raise ValueError(f"{row}: {len(runs)} ink runs for {expected}")
    return [snap(rgb, (int(r[0]), y0, int(r[-1]) + 1, y1), INK["receipt"]) for r in runs]


def page(name, lines, ignore, transcript, raw, rgb):
    joined = "\n".join(" ".join(w["text"] for w in line) for line in lines)
    if joined != transcript:
        raise ValueError(f"{name}: labels differ from ground_truth.json")
    words, order = [], 0
    for n, line in enumerate(lines):
        for word in line:
            words.append({"id": order, "line": n, **word})
            order += 1
    return {"image": f"tests/regression/images/cc0/{name}", "sha256": hashlib.sha256(raw).hexdigest(),
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "size": [rgb.shape[1], rgb.shape[0]],
            "words": words, "ignore": [{"what": what, "box": list(box)} for what, box in ignore]}


def build():
    truth_raw = (IMAGES / "ground_truth.json").read_bytes()
    truth = {r["file"]: r["text"] for r in json.loads(truth_raw)["records"]}
    raw, rgb = load("simple_form.png")
    form = page("simple_form.png", [
        [{"text": t, "box": snap(rgb, w) if s else list(w), "occluded": t in FORM_OCCLUDED} for t, w, s in line]
        for line in FORM_LINES], FORM_IGNORE, truth["simple_form.png"], raw, rgb)
    raw, rgb = load("commons_example_receipt.png")
    texts = [line.split() for line in truth["commons_example_receipt.png"].split("\n")]
    if len(texts) != len(RECEIPT_ROWS):
        raise ValueError("receipt rows do not match the transcript")
    receipt = page("commons_example_receipt.png", [
        [{"text": t, "box": b, "occluded": False} for t, b in zip(words, receipt_words(rgb, row, words))]
        for row, words in zip(RECEIPT_ROWS, texts)], [], truth["commons_example_receipt.png"], raw, rgb)
    return {"schema": "det01-word-boxes-v1", "box": "x0,y0,x1,y1 half-open source pixels, tight ink",
            "order": "ground_truth.json: rows, with the form's left column before its right column",
            "transcript_sha256": hashlib.sha256(truth_raw).hexdigest(),
            "pages": {"simple_form": form, "commons_example_receipt": receipt}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare with the committed labels")
    args = ap.parse_args()
    text = json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    out = HERE / "labels.json"
    if args.check:
        raise SystemExit(0 if out.read_text() == text else "labels.json differs from the frozen spec")
    out.write_text(text)


if __name__ == "__main__":
    main()
