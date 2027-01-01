"""Measure recognition and reading order separately on original Hebrew line scans."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from tesseract_languages_native_order import diff, verify
from tesseract_languages_order import PANEL, ROOT, logical_candidate, native_candidate
from tesseract_languages_padding import field
from tesseract_languages_scores import check_scores, probe

REVISION = "2254e2d6071d90e5e95d97ad3a57e2104e13b76b"
MANIFEST = "d289d5e17e6660d44d112c5f9ab038213352881949a905f405472aabf29352b7"


BOOKS = {
    "dolitzky": ("dolitzky-1911-pairs-train", REVISION, MANIFEST, 16),
    "ahad": ("oldprint-pairs-train", "60e1456f89fc10d75b30ab3d098fe2cec22f2fe9",
             "cb94ed41c632749e1983522c0ff42202bd3996226f30f0d3658046123f9e5838", 49),
}


def fetch(directory, name, digest, book="dolitzky"):
    repo, revision, _, _ = BOOKS[book]
    base = f"https://huggingface.co/datasets/HeOCR/{repo}/resolve/{revision}/train"
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid crop filename")
    path = directory / name
    if not path.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "3", f"{base}/{name}", "-o", path], check=True)
    verify(path, digest)
    return path


def edits(truth, text):
    row = list(range(len(text) + 1))
    for i, a in enumerate(truth, 1):
        previous, row = row, [i]
        for j, b in enumerate(text, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
    return row[-1]


def prose(raw):
    """Diagnostic only. Reverse an entirely Hebrew line with commas and periods."""
    if re.fullmatch(r"[א-ת .,]+", raw) and re.search("[א-ת]", raw):
        return raw[::-1]
    return logical_candidate(raw, "heb") or raw


def run(build, data, directory, tmp, book):
    _, revision, digest, count = BOOKS[book]
    directory = directory / book
    subprocess.run([build / "test-tesseract-rtl-order"], check=True)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = fetch(directory, "metadata.jsonl", digest, book)
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if len(records) != count or len({r["id"] for r in records}) != count:
        raise ValueError("Incomplete panel")
    source = data / "heb.traineddata"
    model = json.loads((PANEL / "report.json").read_text())["models"]["heb"]
    verify(source, model["source_sha256"])
    weights = {}
    for precision in ("f32", "f16"):
        dest = tmp / f"heb-{precision}.gguf"
        subprocess.run([sys.executable, ROOT / "models/convert-tesseract-to-gguf.py",
                        "--model", source, "--output", dest,
                        *(["--fp16"] if precision == "f16" else [])], check=True)
        verify(dest, model["files"][precision]["sha256"])
        weights[precision] = dest
    result = []
    for r in records:
        truth = r["text"]
        if hashlib.sha256(truth.encode()).hexdigest() != r["label_sha256"]:
            raise ValueError("Unexpected label")
        image = fetch(directory, r["file_name"], r["crop_sha256"], book)
        ref = tmp / "ref.gguf"
        ref.unlink(missing_ok=True)
        log = subprocess.check_output([sys.executable, ROOT / "tools/dump_tesseract_reference.py",
                                       "--model", source, "--image", image, "--output", ref], text=True)
        numpy = field(log, "CrispEmbed decode")
        official = field(log, "Tesseract decode")
        row = dict(id=r["id"], sha256=r["crop_sha256"], truth=truth, label_sha256=r["label_sha256"],
                   numpy=numpy, official=official, official_edits=edits(truth, official), native={})
        for precision, dest in weights.items():
            args = build / "test-tesseract-lstm-diff", dest, ref, image
            default = diff(*args, None, None, numpy)
            raw = default["text"]
            enabled = native_candidate(raw, "heb") or raw
            ordered = diff(*args, "1", enabled, numpy)
            if ordered["stages"] != default["stages"]:
                raise ValueError("Ordering changed the network output")
            inputs = build / "test-tesseract-rtl-order-scores", dest, image
            on = probe(*inputs, "1")
            if on[0] != enabled or probe(*inputs, "1", arabic=True) != on:
                raise ValueError("Inconsistent native text across score and diff calls")
            scores = check_scores("heb", probe(*inputs, None), probe(*inputs, "0"), on,
                                  probe(*inputs, None, beam=True), probe(*inputs, "1", beam=True),
                                  frozen_text=raw)
            readings = dict(raw=raw, enabled=enabled, diagnostic=prose(raw))
            row["native"][precision] = dict(**readings, scores=scores, stages=default["stages"],
                raw_exit=default["exit_code"], enabled_exit=ordered["exit_code"],
                edits={key: edits(truth, value) for key, value in readings.items()})
        result.append(row)
    return dict(revision=revision, manifest_sha256=digest, rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "crops", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--book", choices=BOOKS, default="dolitzky")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = run(args.build.resolve(), args.data.resolve(), args.crops, Path(work), args.book)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
