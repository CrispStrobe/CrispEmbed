"""Freeze the pages, gold text and arms of the score_undilated gate comparison.

  python3 freeze_gate_pages.py SYNTH_FOLDER     write gate_pages.json

SYNTH_FOLDER holds the 20 original pages behind the scale-cap measurement and their
ground_truth.json. tests/ocr_synth_corpus.py drew them with macOS fonts, so a render on
another system gives different pages. They stay outside Git and are checked by SHA-256.
All text comes from the existing ground truth. No OCR output is read here.
"""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

from evaluate import HERE, ROOT, dump

CC0 = "tests/regression/images/cc0"
AUTHORED = "tools/full-q6-authored-quality"
MARKDOWN = "tests/fixtures/ovisocr3-markdown-authored"
# NAME:GATE:CAP, "-" leaves the variable unset. `option` sets the detect_options field instead.
FULL = ["unset:-:-", "on:1:-", "zero:0:-", "on_again:1:-", "rollback:-:-", "option:0:-", "cap1:-:1", "cap1_on:1:1"]
SHORT = ["unset:-:-", "on:1:-", "zero:0:-", "rollback:-:-"]
LARGE = ["unset:-:-", "on:1:-", "rollback:-:-"]
OMITTED = {
    "receipt_example.png": "same file as commons_example_receipt.png",
    "receipt_historical.tif, historical-receipt": "same scan as receipt_historical.png",
    "two-column-page": "same scan as commons_test_ocr_document.jpg",
    "derived/receipt_example__*": "altered copies of the labelled receipt",
    "german_official_print.jpg": "Fraktur, which the printed-text recognizer was not trained to read",
    "inventory.svg": "needs a render that is not frozen in the repository",
    "simple_table.jpg": "its cells cannot be read, so it has no gold text",
    "independent form": "no second form with gold text is in the repository; invoice_grid is the closest page",
}


def entry(path, text, kind, arms, name=None, **extra):
    with Image.open(path) as image:
        size = list(image.size)
    return dict(name=name or Path(path).stem, kind=kind, **extra, size=size,
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), arms=arms, text=text)


def main(folder):
    truth = {r["file"]: r["text"] for r in json.loads((ROOT / CC0 / "ground_truth.json").read_text())["records"]}
    repo = lambda name, text, kind, arms: entry(ROOT / name, text, kind, arms, image=name)
    pages = [repo(f"{CC0}/simple_form.png", truth["simple_form.png"], "form", FULL),
             repo(f"{CC0}/commons_example_receipt.png", truth["commons_example_receipt.png"], "receipt", FULL)]
    synth = json.loads((folder / "ground_truth.json").read_text())["records"]
    for r in sorted(synth, key=lambda r: r["name"]):
        if hashlib.sha256((folder / r["file"]).read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"{r['file']} differs from its recorded hash")
        pages.append(entry(folder / r["file"], r["text"], "synthetic", SHORT, synth=r["file"]))
    pages.append(repo(f"{CC0}/receipt_historical.png", truth["receipt_historical.png"], "receipt", SHORT))
    for case in json.loads((ROOT / AUTHORED / "fixtures.json").read_text())["cases"]:
        kind = "invoice" if case["id"] == "invoice_grid" else "document"
        pages.append(repo(f"{AUTHORED}/{case['image']}", case["gold"]["text"], kind, SHORT))
    for case in json.loads((ROOT / MARKDOWN / "gold.json").read_text())["cases"]:
        pages.append(repo(f"{MARKDOWN}/{case['image']}", case["text"], "document", SHORT))
    pages.append(repo(f"{CC0}/commons_test_ocr_document.jpg", truth["commons_test_ocr_document.jpg"], "document", LARGE))
    if len(synth) != 20 or len({p["sha256"] for p in pages}) != len(pages) or len({p["name"] for p in pages}) != len(pages):
        raise SystemExit("missing or repeated page")
    (HERE / "gate_pages.json").write_text(dump(dict(schema="det01-gate-pages-v1", omitted=OMITTED, pages=pages)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
