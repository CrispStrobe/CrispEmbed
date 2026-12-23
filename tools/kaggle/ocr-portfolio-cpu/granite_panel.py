"""Rescore the published Granite default against the two earlier AnyRes controls."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
from statistics import mean
import unicodedata

from rapidfuzz.distance import Levenshtein

from collect import samples
from layout import digits

RESULTS = Path(__file__).resolve().parents[3] / "tests/results/ocr-portfolio"
STEM = "granite-vision-3.3-2b-"
DEFAULT = STEM + "q8_0-vis-f16"
RUNS = {
    STEM + "f16-anyres": ("949f40e6dad6cc7d9a890ae69af493d56cf78f86", "grid16 gridprint gridlayout"),
    STEM + "mixed-anyres": ("84327da74f803db1fed9dc829e44d75f7bf2845e", "gridmixprose gridmixprint gridmixlayout"),
    DEFAULT: ("8056c7412f49f807c0e7ad35bb9c78b9c40c5578", "publicprose publicprint publiclayout"),
}


def score(gold, text):
    row = dict(edits=Levenshtein.distance(gold, text), digit_edits=Levenshtein.distance(digits(gold), digits(text)),
               text_sha256=hashlib.sha256(text.encode()).hexdigest())
    row["cer"] = row["edits"] / len(gold)
    return row


def headings(text):
    # This specific census form has five labelled columns before the name field.
    header, sep, _ = text.partition("Christian name")
    if not sep:
        return []
    parts = re.split(r"\b([A-E]\.)", header)
    return list(zip(parts[1::2], parts[2::2]))


def form_diagnostics(gold, text):
    expected = headings(gold)
    if [k for k, _ in expected] != ["A.", "B.", "C.", "D.", "E."]:
        raise ValueError("Unexpected census headings")
    fields = headings(text)
    ordered = [k for k, _ in fields] == [k for k, _ in expected]
    return dict(heading_labels_in_order=ordered,
                empty_headings=[key for key, value in fields if not value.strip()] if fields else None)


def form_numbers(text):
    anchors = {"page": r"UNITED STATES\s+(\d+)\s+SCHEDULE",
               "relationship": r"\b(\d+)\s+Relationship to head",
               "disability": r"\b(\d+)\s+Whether defective in mind"}
    return {key: match[1] if (match := re.search(pattern, text, re.IGNORECASE)) else None
            for key, pattern in anchors.items()}


def compare(root, *, torch_resize=False):
    panel = json.loads((RESULTS.parent / "vlm-runtime-panel-20261220.json").read_bytes())["pages"]
    receipt = json.loads((RESULTS / "granite-published.json").read_bytes())
    summary = {}
    geometry = {}
    runs = RUNS.copy()
    if torch_resize:
        runs[DEFAULT] = ("d10d930ffe1f450f53a231050d1af0ca4e38e883", "torchprose torchprint torchlayout")
    for model, (commit, shards) in runs.items():
        rows = {}
        public = model == DEFAULT
        revision = receipt["published" if public else "revision"]
        for shard in shards.split():
            folder = root / shard
            raw = samples(folder)
            if set(raw) != {model} or len(raw[model]) != 2:
                raise ValueError(f"Unexpected data in {shard}")
            if not public and raw != json.loads((RESULTS / (shard + ".json")).read_bytes()):
                raise ValueError(f"Archived control changed in {shard}")
            for page, data in raw[model].items():
                if page in rows or page not in panel or data["code"] or data["revision"] != revision:
                    raise ValueError(f"Invalid record in {shard}: {page}")
                label = (root / "layout-gold" / Path(page).with_suffix(".txt")).read_bytes()
                gold = html.unescape(re.sub(r"<[^>]*>", "", label.decode()))
                gold = " ".join(unicodedata.normalize("NFC", gold).split())
                log = (folder / f"{model}-{page}.log").read_text(encoding="utf8")
                text, _, stderr = log.partition("\n---\n")
                row = score(gold, text)
                if not text or data["cer"] != row["cer"] or data["truth_length"] != len(gold):
                    raise ValueError(f"Transcript mismatch for {page}")
                if public:
                    expected = dict(commit=commit, sha256=panel[page],
                                    model_sha256=receipt["files"][model + ".gguf"]["sha256"],
                                    text_sha256=row["text_sha256"], digit_edits=row["digit_edits"])
                    if any(data.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Published run mismatch for {page}")
                shape = dict(image_sha256=panel[page], grid=data["grid"], packed=data["packed"], digits=len(digits(gold)),
                             gold_sha256=hashlib.sha256(label).hexdigest())
                if "form" in page:
                    shape["form_numbers"] = form_numbers(gold)
                if geometry.setdefault(page, shape) != shape:
                    raise ValueError(f"Grid mismatch for {page}")
                steps = re.search(r"decode: \d+ms \((\d+) steps", stderr)
                row.update(seconds=data["seconds"], decode_steps=int(steps[1]) if steps else None)
                if "form" in page:
                    row.update(form_diagnostics(gold, text), form_numbers=form_numbers(text))
                rows[page] = row
        if set(rows) != set(panel):
            raise ValueError(f"Incomplete panel for {model}")
        summary[model] = dict(commit=commit, revision=revision, mean_cer=mean(r["cer"] for r in rows.values()),
                              pages=rows)
    return dict(inputs=geometry, runs=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--torch", action="store_true", help="Compare native torch resize to the public Q8 baseline")
    args = parser.parse_args()
    report = compare(args.root, torch_resize=args.torch)
    if args.torch:
        baseline = json.loads((RESULTS / "granite-panel.json").read_bytes())
        if report["inputs"] != baseline["inputs"]:
            raise ValueError("Panel inputs changed")
        for model in RUNS:
            if model != DEFAULT and report["runs"][model] != baseline["runs"][model]:
                raise ValueError("Historical control changed")
        report = dict(pillow=baseline["runs"][DEFAULT], torch=report["runs"][DEFAULT])
    args.output.write_bytes((json.dumps(report, indent=1) + "\n").encode())
