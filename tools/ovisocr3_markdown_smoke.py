#!/usr/bin/env python3
"""Score the two authored OvisOCR3 Markdown smoke pages from raw captures."""

import argparse
import json
from pathlib import Path
import re

from ocr_document_eval import Table, aligned, box_iou, require, text_errors
from ovisocr3_document_contract import observe_output, sha, strict_json


ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "tests/fixtures/ovisocr3-markdown-authored/gold.json"
POLICY = "crispembed-ovisocr3-markdown-smoke-v1"
FIGURE = r'<img\s+src="images/bbox_(\d{1,3})_(\d{1,3})_(\d{1,3})_(\d{1,3})\.jpg"\s*/?>'
ELEMENT = re.compile(
    rf"(?P<table><table\b[^>]*>.*?</table\s*>)|(?P<figure>{FIGURE})"
    r"|(?P<formula>\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$)",
    re.DOTALL,
)
BORDER = re.compile(r"""<table\s+border\s*=\s*(?:1|"1"|'1')\s*>""", re.IGNORECASE)
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*$")
LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-+*])\s+(.+)$")


def normalized_formula(value):
    compact = "".join(value.split())
    return re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", compact)


def score(case, capture, *, presentation_only=False):
    require(capture.get("image_sha256") == case["image_sha256"]
            and capture.get("rgb_sha256") == case["rgb_sha256"], "capture image identity differs")
    observation = observe_output(capture["raw_markdown"], capture["token_ids"],
                                 capture["finish_reason"], forced_eos=capture["forced_eos"])
    markdown = observation["raw_markdown"]
    pieces, tables, formulas, figures, errors = [], [], [], [], []
    formula_text = {normalized_formula(row["latex"]): row["text"] for row in case["formulas"]}
    end = 0
    for element in ELEMENT.finditer(markdown):
        pieces.append(markdown[end:element.start()])
        end = element.end()
        if element["table"] is not None:
            try:
                fragment = element["table"]
                if presentation_only:
                    fragment = BORDER.sub("<table>", fragment, count=1)
                table = Table().parse(fragment)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            tables.append({"row_count": table["rows"], "column_count": table["columns"], "cells": table["cells"]})
            pieces.append("\n" + "\n".join(cell["text"] for cell in table["cells"]) + "\n")
        elif element["figure"] is not None:
            x0, y0, x1, y1 = map(int, re.fullmatch(FIGURE, element["figure"]).groups())
            if not (x0 < x1 and y0 < y1):
                errors.append("invalid figure box")
                continue
            figures.append([x0 * case["width"] / 1000, y0 * case["height"] / 1000,
                            x1 * case["width"] / 1000, y1 * case["height"] / 1000])
        else:
            encoded = element["formula"]
            edge = 2 if encoded.startswith(("$$", "\\")) else 1
            formula = normalized_formula(encoded[edge:-edge])
            formulas.append(formula)
            pieces.append(formula_text.get(formula, formula))
    pieces.append(markdown[end:])
    content = "".join(pieces)
    if re.search(r"</?(?:table|thead|tbody|tfoot|tr|th|td|img)\b", content, re.IGNORECASE):
        errors.append("unparsed table or image markup")
    headings, items, lines = [], [], []
    for line in content.splitlines():
        heading = HEADING.fullmatch(line)
        item = LIST_ITEM.fullmatch(line)
        if heading:
            headings.append(heading[1])
            line = heading[1]
        if item:
            items.append(item[1])
        lines.append(line)
    normalized_text = " ".join(" ".join(lines).split())
    expected_boxes = [figure["box_pixel_xyxy_half_open"] for figure in case["figures"]]
    return {
        "policy": POLICY + "-border-only" if presentation_only else POLICY,
        "case_id": case["id"],
        "generation_complete": observation["generation_complete"],
        "terminal_eos": observation["terminal_eos"],
        "parse_errors": errors,
        "content": text_errors(" ".join(case["text"].split()), normalized_text),
        "headings_exact": headings == case["headings_in_reading_order"],
        "list_items_exact": items == case["list_items"],
        "tables_exact": tables == case["tables"] and not errors,
        "formulas_exact": formulas == [normalized_formula(row["latex"]) for row in case["formulas"]],
        "figures": aligned(expected_boxes, figures, lambda a, b: {
            "expected_pixels": a, "actual_pixels": b, "iou": box_iou(a, b),
            "exact": a == [round(pixel) for pixel in b],
        }),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    gold = strict_json(GOLD.read_text(encoding="utf-8"))
    require(sha(ROOT / "docs/ovisocr3-document-protocol.json") == gold["protocol_sha256"],
            "pinned Markdown protocol differs")
    case = next((row for row in gold["cases"] if row["id"] == args.case_id), None)
    require(case is not None, "unknown case id")
    require(sha(GOLD.parent / case["image"]) == case["image_sha256"], "pinned image differs")
    print(json.dumps(score(case, strict_json(args.capture.read_text(encoding="utf-8"))),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
