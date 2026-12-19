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
from pathlib import Path

if __package__:
    from . import ocr_document_eval as ev
else:
    import ocr_document_eval as ev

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


def validate(page, *, expect=(), shared=False, gpu=False):
    require(page["schema"] == "crispembed.paddle_document.v1" and page["layout"] == "PP-DocLayoutV4"
            and page["recognizer"] == "PaddleOCR-VL-1.8" and page["source_safetensors_sha256"] == SOURCE,
            "wrong schema or model metadata")
    require(ev.SHA256.fullmatch(page["rgb_sha256"]), "missing RGB hash")
    require(page["complete"] is True and page["truncated_blocks"] == page["incomplete_blocks"] == 0,
            "incomplete page")
    require(page["coordinates"] == "original_page_pixels" and page["crop_method"] == "clipped_projective_quad"
            and vector(page["warp_params"], 5), "missing page geometry")
    width, height = page["width"], page["height"]
    require(all(type(i) is int and 2 <= i <= 32768 for i in (width, height)), "invalid page dimensions")
    require(ev.finite(page["threshold"]) and 0 <= page["threshold"] <= 1, "invalid threshold")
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
        require(vector(b["crop_quad"], 8) and all(0 <= v < (width, height)[i % 2]
                for i, v in enumerate(b["crop_quad"])) and b["crop_width"] > 0 and b["crop_height"] > 0,
                "invalid crop")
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
    if gpu:
        require(page["gpu_projection_steps"] > 0 and page["backend"].lower() not in ("cpu", "", "unknown"),
                "no verified shared GPU projection")
    return dict(blocks=len(blocks), labels=[b["label"] for b in blocks], tables=tables, completion=completion,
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
    for key in ("rgb_sha256", "width", "height", "threshold", "warp_params", "max_tokens", "backend"):
        require(page[key] == serial[key], "unmatched control: " + key)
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
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        report["error"] = str(exc)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
