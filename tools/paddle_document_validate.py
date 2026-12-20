#!/usr/bin/env python3
"""Check native document captures. No network, inference, or production dependencies.

python tools/paddle_document_validate.py --page batch.json --serial one-slot.json \
  --expect-label table --require-shared --output report.json

Use --gold-json with a repository page transcription for an additional 3% CER
gate. Raw OCR strings are joined with newlines in block order. The score does
not infer any missing table or formula annotations from model output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import ocr_document_eval as ev
    from .paddle_batch_validate import validate_placement
else:
    import ocr_document_eval as ev
    from paddle_batch_validate import validate_placement

LABELS = ("abstract algorithm aside_text chart content display_formula doc_title figure_title footer "
          "footer_image footnote formula_number header header_image image inline_formula number "
          "paragraph_title reference reference_content seal table text vertical_text vision_footnote").split()
PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:",
           "chart": "Chart Recognition:", "seal": "Seal Recognition:", "image": ""}
SOURCE = "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61"
require = ev.require


def vector(values, size):
    return isinstance(values, list) and len(values) == size and all(map(ev.finite, values))


def routes(label):
    if label in ("image", "header_image", "footer_image"):
        return ("image",)
    if label in ("chart", "seal"):
        return ("image", label)
    if label in ("display_formula", "inline_formula"):
        return ("formula",)
    return ("table",) if label == "table" else ("ocr",)


def project(m, x, y):
    z = m[6] * x + m[7] * y + m[8]
    require(ev.finite(z) and z > 1e-10, "point outside valid transform")
    return ((m[0] * x + m[1] * y + m[2]) / z, (m[3] * x + m[4] * y + m[5]) / z)


def check_correction(page):
    """Independently check the claimed page transform on the four image boundaries."""
    method = page["crop_method"]
    turns = page.get("clockwise_quarter_turns", 0)
    require(type(turns) is int and 0 <= turns < 4, "invalid quarter turn")
    if method == "clipped_projective_quad":
        require("page_homography" not in page and "page_correction" not in page, "mixed crop methods")
        return
    require(method == "paddlex_page", "unknown crop method")
    mode, matrix = page["page_correction"], page["page_homography"]
    angle, confidence, shear, kx, ky = page["warp_params"]
    w, h = page["width"], page["height"]
    q = round(angle / 90) if abs(angle) <= 180 and confidence >= 0.9 else 0
    keystone = math.degrees(math.atan(max(abs(kx)*h/(2*w), abs(ky)*w/(2*h))))
    fine = max(abs(angle - 90*q), abs(shear), keystone) >= 2
    if max(abs(kx), abs(ky)) > 1.5:
        kx = ky = 0
    if confidence < 0.9 or abs(angle) > 180 or not fine or not any((angle, shear, kx, ky)):
        require(matrix is None and turns == q % 4 and mode == ("quarter_turn" if turns else "plain"),
                "unexpected page correction")
        return
    require(mode == "homography" and turns == 0 and vector(matrix, 9), "missing page homography")
    # Work in normalized page coordinates, with the origin at the centre.
    scale = max(1.0, (abs(kx) + abs(ky)) / 1.7)
    a, t = math.radians(angle), math.tan(math.radians(shear))
    out_w, out_h = (h, w) if q % 2 else (w, h)
    for u, v in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]:
        z = 1 + (kx*u + ky*v)/scale
        y = (math.sin(a)*u + math.cos(a)*v)/z
        x = (math.cos(a)*u - math.sin(a)*v)/z + t*y
        xy = project(matrix, (u+0.5)*w, (v+0.5)*h)
        require(math.dist(xy, ((x+0.5)*out_w, (y+0.5)*out_h)) < 0.02, "warp parameters disagree with matrix")


def check_warped_frame(page, b, matrix):
    """Derive the local frame independently from the page map and raw region."""
    src = list(zip(b["quad"][::2], b["quad"][1::2]))
    dst = [project(page["page_homography"], *p) for p in src]

    def area(poly):
        return abs(sum(x*v-u*y for (x, y), (u, v) in zip(poly, poly[1:] + poly[:1])))

    def extents(poly):
        return [max(axis)-min(axis) for axis in zip(*poly)]

    a, d = area(src), area(dst)
    require(a > 0 and d > 0, "degenerate projected region")
    size = extents(dst)
    # Cap the long and short sides separately, including when orientation swaps.
    scale = math.sqrt(a/d)
    for before, after in zip(sorted(extents(src)), sorted(size)):
        require(after > 0, "collapsed crop axis")
        scale = min(scale, 4*max(1, before)/after)
    dims = [round(scale*side) for side in size]
    if min(dims) < 2:
        require(matrix is None, "small warp must use a slice")
        return
    require(vector(matrix, 9) and dims == [b["crop_width"], b["crop_height"]], "wrong warped frame")
    left, top = map(min, zip(*dst))
    for p, (x, y) in zip(src, dst):
        require(math.dist(project(matrix, *p), (scale*(x-left), scale*(y-top))) < 0.02,
                "crop transform disagrees with page")


def check_crop(page, b):
    w, h = page["width"], page["height"]
    cw, ch = b["crop_width"], b["crop_height"]
    points = b["crop_quad"]
    require(vector(points, 8) and all(type(i) is int and 0 < i <= 32768 for i in (cw, ch))
            and cw*ch <= 64000000, "invalid crop")
    if page["crop_method"] == "clipped_projective_quad":
        require("crop_matrix" not in b and all(0 <= v < (w, h)[i % 2] for i, v in enumerate(points)),
                "invalid clipped crop")
        return
    mode, matrix = page["page_correction"], b["crop_matrix"]
    if mode == "homography":
        check_warped_frame(page, b, matrix)
    if mode != "homography" or matrix is None:
        # Exact slice, including the upstream fallback for a sub-two-pixel warp.
        x0, y0, x1, y1 = [max(0, min(int(v), (w, h)[i % 2])) for i, v in enumerate(b["box"])]
        turns = page["clockwise_quarter_turns"]
        corners = [(x0, y0), (x1-1, y0), (x1-1, y1-1), (x0, y1-1)]
        corners = corners[-turns:] + corners[:-turns]
        dims = (y1-y0, x1-x0) if turns % 2 else (x1-x0, y1-y0)
        require((cw, ch) == dims and list(zip(points[::2], points[1::2])) == corners, "incorrect slice or turn")
        if not turns:
            require(matrix is None, "plain crop with transform")
            return
    require(vector(matrix, 9), "missing crop matrix")
    # Projective frames can extend beyond the page. These samples have white padding.
    for i, target in enumerate(((0, 0), (cw-1, 0), (cw-1, ch-1), (0, ch-1))):
        require(math.dist(project(matrix, *points[2*i:2*i+2]), target) < 0.02, "incorrect inverse crop corner")


def validate(page, *, expect=(), shared=False, gpu=False):
    require(page["schema"] == "crispembed.paddle_document.v1" and page["layout"] == "PP-DocLayoutV4"
            and page["recognizer"] == "PaddleOCR-VL-1.8" and page["source_safetensors_sha256"] == SOURCE,
            "wrong schema or model metadata")
    require(ev.SHA256.fullmatch(page["rgb_sha256"]), "missing RGB hash")
    require(page["complete"] is True and page["truncated_blocks"] == page["incomplete_blocks"] == 0,
            "incomplete page")
    require(page["coordinates"] == "original_page_pixels"
            and vector(page["warp_params"], 5), "missing page geometry")
    width, height = page["width"], page["height"]
    require(all(type(i) is int and 2 <= i <= 32768 for i in (width, height)), "invalid page dimensions")
    require(ev.finite(page["threshold"]) and 0 <= page["threshold"] <= 1, "invalid threshold")
    check_correction(page)
    blocks = page["blocks"]
    require(isinstance(blocks, list) and 1 <= len(blocks) <= 300, "invalid detection count")
    require(set(expect).issubset({b["label"] for b in blocks}), "missing expected label")
    ranks, pairs, calls, tables = {}, set(), [], []
    for index, b in enumerate(blocks):
        label, task, q = b["label"], b["task"], b["query"]
        require(type(q) is int and 0 <= q < 300 and (q, label) not in pairs, "invalid or duplicate query/label")
        pairs.add((q, label))
        require(b["block_id"] == index and b["rank"] == ranks.setdefault(q, len(ranks))
                and b["rank"] == len(ranks) - 1, "invalid query order")
        require(label in LABELS and b["label_id"] == LABELS.index(label) and task in routes(label)
                and b["prompt"] == PROMPTS[task], "label/prompt mismatch")
        require(b["complete"] is True and b["warnings"] == [] and ev.finite(b["score"])
                and page["threshold"] <= b["score"] <= 1, "invalid block status or score")
        quad = b["quad"]
        require(vector(quad, 8) and b["box"] == [min(quad[::2]), min(quad[1::2]), max(quad[::2]), max(quad[1::2])],
                "invalid raw quad or box")
        if task == "image":
            require(b["status"] == "layout_only" and "text" not in b, "fabricated image text")
            continue
        check_crop(page, b)
        require(b["status"] == "eos" and b["terminal_token"] == 2 and b["text"].strip(),
                "missing EOS or empty content")
        require(ev.finite(b["mean_confidence"]) and 0 <= b["mean_confidence"] <= 1, "invalid OCR confidence")
        calls.append(dict(id=str(index), status="eos", prompt=b["prompt"], max_new_tokens=page["max_tokens"],
                          generated_ids=b["token_ids"], eos_token_ids=[2], forced_eos_token_ids=[]))
        if task == "table":
            table = ev.Table().parse(b["table_html"])
            tables.append({"index": index, "rows": table["rows"], "columns": table["columns"]})
    require(len(blocks) - len(calls) == page["layout_only_blocks"], "wrong layout-only count")
    completion = ev.completion(calls)
    require(0 <= page["gpu_projection_steps"] <= page["shared_steps"] <= page["decode_steps"]
            and 0 <= page["peak_width"] <= min(len(calls), page["slots"]) and 1 <= page["slots"] <= 16,
            "inconsistent graph counters")
    if shared or gpu:
        require(page["shared_steps"] > 0 and page["peak_width"] >= 2, "no shared decoder graph")
    validate_placement(page, gpu=gpu)
    return dict(crop_method=page["crop_method"], page_correction=page.get("page_correction"),
                blocks=len(blocks), labels=[b["label"] for b in blocks], tables=tables, completion=completion,
                rgb_sha256=page["rgb_sha256"], backend=page["backend"], shared_steps=page["shared_steps"],
                gpu_projection_steps=page["gpu_projection_steps"], peak_width=page["peak_width"],
                peak_prefill_width=page.get("peak_prefill_width"))


def check_structure(page, report, expected):
    for key in ("rgb_sha256", "labels", "tables"):
        require(report[key] == expected[key], "structure differs: " + key)
    for index, text in expected["texts"].items():
        require(index.isdecimal() and int(index) < len(page["blocks"]), "invalid text annotation index")
        require(page["blocks"][int(index)]["text"] == text, "unexpected text at block " + index)


def compare(page, serial):
    validate(serial)
    require(serial["slots"] == 1 and not serial["shared_steps"] and page["slots"] > 1, "expected one-slot control")
    for key in ("rgb_sha256", "width", "height", "threshold", "warp_params", "max_tokens", "backend",
                "device_description", "crop_method", "page_correction", "page_homography", "clockwise_quarter_turns"):
        require(page.get(key) == serial.get(key), "unmatched control: " + key)
    require(len(page["blocks"]) == len(serial["blocks"]), "block count changed")
    worst = 0.0
    for i, (actual, expected) in enumerate(zip(page["blocks"], serial["blocks"])):
        a, b = dict(actual), dict(expected)
        worst = max(worst, abs(a.pop("mean_confidence", 0) - b.pop("mean_confidence", 0)))
        require(a == b, f"structure, token IDs or text changed in block {i}")
    require(worst <= 0.002, "mean confidence outside absolute tolerance")
    return {"exact_blocks_except_confidence": True, "confidence_max_abs": worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", required=True, type=Path)
    parser.add_argument("--serial", type=Path, help="Matched CLI capture with --batch-size 1")
    parser.add_argument("--require-shared", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--expect-correction", choices=["homography", "quarter_turn", "plain"])
    parser.add_argument("--expect-label", choices=LABELS, action="append", default=[])
    parser.add_argument("--structure-json", type=Path, help="Expected ordered labels, dimensions and selected texts")
    parser.add_argument("--gold-json", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"passed": False, "model_qualified": False}
    try:
        page = ev.load(args.page)
        report["page_sha256"] = ev.digest(page)
        report.update(validate(page, expect=args.expect_label, shared=args.require_shared, gpu=args.require_gpu))
        if args.expect_correction:
            require(report["page_correction"] == args.expect_correction, "wrong correction mode")
        if args.structure_json:
            structure = ev.load(args.structure_json)
            report["structure_sha256"] = ev.digest(structure)
            check_structure(page, report, structure)
            report["structure_match"] = True
        if args.serial:
            serial = ev.load(args.serial)
            report["serial_sha256"] = ev.digest(serial)
            report["one_slot_comparison"] = compare(page, serial)
        if args.gold_json:
            gold = ev.load(args.gold_json)
            require(isinstance(gold["text"], str) and gold["text"].strip(), "empty transcription")
            report["gold_sha256"] = ev.digest(gold)
            text = "\n".join(b["text"] for b in page["blocks"] if "text" in b)
            report["ordered_text"] = ev.text_errors(gold["text"], text)
            require(report["ordered_text"]["cer"] <= 0.03, "ordered text exceeds 3% CER")
        report["passed"] = True
    except (ValueError, ArithmeticError, KeyError, TypeError, AttributeError, OSError) as exc:
        report["error"] = str(exc)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
