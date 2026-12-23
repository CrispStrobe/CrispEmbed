"""Write pages.json: every page of the experiment, its hash, licence, role and label geometry.

  python3 freeze_pages.py           write pages.json
  python3 freeze_pages.py --check   fail if it would change

Roles were set from the page images and the gold text, before any model saw a page. Table
and block boxes are copied from docs/ocr-gold-corpus-v1.json, where they come from aligning
Tesseract words with the Wikisource text, not from the models tested here.
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
ROOT = LANE.parents[4]
CORPUS = ROOT / "docs/ocr-gold-corpus-v1.json"
# In run order. `pipeline` pages get boxes, text and layout. `boxes` pages get boxes and
# layout only: Fraktur and long s, which this recognizer cannot read, and one page whose
# gold text is much longer than the visible page.
WIKISOURCE = (
    ("en-2col-eb1911-v25-5", "counterexample", "pipeline"),
    ("fr-table-tableau-france-2", "counterexample", "pipeline"),
    ("en-table-cakchiquels-13", "table", "pipeline"),
    ("fr-table-sabatier-chimie-7", "table", "pipeline"),
    ("fr-table-hauy-physique-13", "table", "pipeline"),
    ("en-2col-eb1911-v04-246", "two_column", "pipeline"),
    ("en-prose-constitution-81", "single_column", "pipeline"),
    ("en-nature-1836-12", "single_column", "pipeline"),
    ("en-report-amtrak-23", "table", "pipeline"),
    ("en-table-climatic-26", "table", "pipeline"),
    ("en-catalogue-library-11", "table", "boxes"),
    ("de-table-rgbl-1867-403", "table", "boxes"),
    ("fr-old-tachard-siam-102", "table", "boxes"),
    ("de-2col-gartenlaube-1866-023", "two_column", "boxes"),
    ("de-2col-gartenlaube-1866-007", "two_column", "boxes"),
    ("de-2col-gartenlaube-1866-044", "two_column", "boxes"),
    ("de-2col-meyers-b13-103", "two_column", "boxes"),
    ("de-2col-amz-1823-2", "two_column", "boxes"),
)
TWO_COLUMN = ("columns", "commons_test_ocr_document")
# Long table controls run after the frozen pages, so that a timeout costs them first.
LAST = ("en-report-amtrak-23", "en-table-climatic-26")
KEYS = ("en-2col-eb1911-v25-5", "fr-table-tableau-france-2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_role(page):
    return ("two_column" if page["name"] in TWO_COLUMN else "table" if page["name"] == "structure" else
            {"document": "single_column", "synthetic": "single_column"}.get(page["kind"], page["kind"]))


def build():
    corpus = {p["id"]: p for p in json.loads(CORPUS.read_text())["pages"]}
    gate = json.loads((LANE / "gate_pages.json").read_text())["pages"]
    counts = {}
    for name, page in json.loads((LANE / "hosted/gate-capture.json").read_text())["pages"].items():
        if "on" in page["arms"]:
            counts[name] = len(page["lists"][page["arms"]["on"]["regions"]])
    pages = []
    for name, role, route in WIKISOURCE:
        page = corpus[name]
        image = page["image"]
        pages.append(dict(
            name=name, set="wikisource", role=role, route=route, sha256=image["sha256"], size=[image["width"], image["height"]],
            urls=[image["url"], *image.get("fallback_urls", [])], licence=page["image_license"]["license"],
            expected_regions=min(1000, sum(len(b["text"].split()) for b in page["blocks"])),
            tables=[b["bbox"] for b in page["blocks"] if b.get("table") and b.get("bbox")]))
    large = "commons_test_ocr_document"
    for page in sorted(gate, key=lambda p: (p["name"] == large, p["kind"] == "synthetic")):
        pages.append(dict(name=page["name"], set="frozen", role=frozen_role(page), route="pipeline", sha256=page["sha256"],
                          size=page["size"], expected_regions=counts.get(page["name"], 306), tables=None))
    return dict(
        schema="det01-layout-pages-v1", keys=list(KEYS),
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in (CORPUS, LANE / "gate_pages.json", LANE / "order/rule.py",
                                                                  LANE / "order/collect.py", HERE / "table_rule.py")},
        layout_model=dict(repo="cstr/layout-heron-GGUF", file="layout-heron-f32.gguf",
                          revision="5feaea857592aaf8da6bde611371b651010f7566", licence="apache-2.0",
                          sha256="b67d21a44de83bf63e98636b6f387b1d691577c33770d54e241d97f592bfd728",
                          label="table", threshold=0.3),
        pages=sorted(pages, key=lambda p: p["name"] in LAST))


if __name__ == "__main__":
    text = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if sys.argv[1:] == ["--check"]:
        if (HERE / "pages.json").read_text() != text:
            raise SystemExit("pages.json is stale")
    else:
        (HERE / "pages.json").write_text(text)
