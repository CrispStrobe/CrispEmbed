"""Replay frozen Ovis processor tensors and separate markup errors from transcription.

Read the three unmodified OvisOCR2 archives under the dataset's qwen35-ovisocr2/
and the two capture.json files from the OvisOCR3 Markdown Actions artifact.
This is an offline reference check. It makes no native parity claim.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

import ocr_quality
import ovisocr3_markdown_smoke as markdown

ROOT = Path(__file__).resolve().parents[1]
HF_REV = "3528982465132c835ea0fc7c0b8b4b90ea99ecae"
ARCHIVES = {
    "original-processor/metadata.zip": "e3ddf289cbac24d48d4cb4818d7cc17a1ed46be3dd2afd361c6ad747d2c7dde5",
    "controlled-vllm-t4-5fe3fc90/reference.zip": "cf45bfd5d9c0dd995391ff6501372a600501bf7eac23e5c81f4fc51844082ac7",
    "controlled-vllm-quality-t4-4a616a8f/reference.zip": "6b17b79aadccbce4116b941b942c0a93374b855986d46bad4098e010d52f2830",
}
CAPTURES = {
    "columns": "d1ea524ca114efceacd6da1586987ca9f9457452bdf0afa11881c89731a4994c",
    "structure": "e860c1da1bd56cecedc898ebc4c1ed9f6d06db386edd7e36b626bc36b8a0b866",
}
FIELDS = {"image_grid_thw", "pixel_values", "input_ids", "attention_mask", "mm_token_type_ids"}


def checked(path, digest, *, git_text=False):
    data = path.read_bytes()
    if git_text:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Different reference bytes for {path.name}")
    return data


def compare_inputs(original, replay):
    rows = {}
    if set(original) != FIELDS or set(replay) != FIELDS:
        raise ValueError("Unexpected processor tensor names")
    for key in sorted(FIELDS):
        a, b = original[key], replay[key]
        if a.shape != b.shape or a.dtype != b.dtype or not a.size:
            raise ValueError(f"{key}: shape or dtype mismatch")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{key}: nonfinite tensor")
        rows[key] = {"shape": list(a.shape), "dtype": str(a.dtype),
                     "reference_max_abs": float(np.abs(a.astype(float)).max()),
                     "max_abs_error": float(np.abs(a.astype(float) - b.astype(float)).max()),
                     "exact": bool(np.array_equal(a, b))}
    return rows


def paired_plain_ocr(version):
    """Compare frozen HF and native plain OCR, distinct from Markdown and vLLM."""
    folder = ROOT / "tests/results/qwen35-ocr"
    original = json.loads((folder / f"ovisocr{version}-original-quality.json").read_bytes())
    name = "ovisocr2-final-runtime-f16-quality" if version == 2 else "ovisocr3-f16-quality"
    native = json.loads((folder / (name + ".json")).read_bytes())
    expected = original["producer"]["original_cases"]
    actual = native["producer"]["native_cases"]
    if version == 2:
        actual = actual["f16"]
    if set(expected) != set(actual) or len(expected) != 11:
        raise ValueError("Missing or unexpected paired cases")
    rows = {}
    for key, ref in expected.items():
        got = actual[key]
        for field in ("cap", "input_rgb_sha256" if version == 2 else "rgb_sha256"):
            if ref[field] != got[field]:
                raise ValueError(f"{key}: unmatched {field}")
        a, b = ref["token_ids"], got["token_ids"]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        rows[key] = {"first_different_id_index": first, "original_tokens": len(a), "native_tokens": len(b),
                     "text_exact": ref["raw_text"] == got["raw_text"],
                     "stop_exact": ref["stop_id"] == got["stop_id"],
                     "original_stop": ref["stop_id"], "native_stop": got["stop_id"]}
    return {"original_run": original["run"], "native_run": native["run"], "cases": rows}


def replay(archives, captures):
    files = [io.BytesIO(checked(archives / name, digest)) for name, digest in ARCHIVES.items()]
    report = {"hf_revision": HF_REV, "markdown_run": 50627437320, "inputs": {}, "ovis2": {}, "ovis3": {}}
    report["plain_ocr"] = {f"ovis{v}": paired_plain_ocr(v) for v in (2, 3)}
    with zipfile.ZipFile(files[0]) as ref, zipfile.ZipFile(files[1]) as worker:
        for case in ("small-control", "odd", "square"):
            with np.load(io.BytesIO(ref.read(case + "-processor.npz")), allow_pickle=False) as a, \
                 np.load(io.BytesIO(worker.read(case + "-processor-replay.npz")), allow_pickle=False) as b:
                report["inputs"][case] = compare_inputs(a, b)
    with zipfile.ZipFile(files[2]) as worker:
        outputs = json.loads(worker.read("ovisocr2-vllm-quality-worker.json"))["outputs"]
    panel = json.loads((ROOT / "tests/regression/ocr-quality/panel.json").read_bytes())
    for case in panel["cases"]:
        gold = json.loads(checked(ROOT / case["gold"], case["gold_sha256"], git_text=True))
        output = outputs[case["id"]]
        text = output["processed_text"]
        views = report["ovis2"][case["id"]] = {}
        for label, value in (("strict", text), ("border_only", markdown.BORDER.sub("<table>", text))):
            result = ocr_quality.score(gold, value, complete=output["complete"])
            views[label] = {k: result[k] for k in ("complete", "parse_ok", "content", "table", "exact_quality")}
    for case in json.loads(markdown.GOLD.read_bytes())["cases"]:
        key = case["id"]
        capture = json.loads(checked(captures / key / "capture.json", CAPTURES[key]))
        strict = markdown.score(case, capture)
        # Keep raw output and the original token/stop record immutable.
        view = markdown.score(case, capture, presentation_only=True)
        report["ovis3"][key] = {"strict": strict, "border_only": view}
    return report


def native_markdown(path):
    """Check a paired hosted report against the independently pinned original IDs."""
    summary = {}
    with zipfile.ZipFile(path) as archive:
        cases = json.loads(archive.read("comparison.json"))
        if set(cases) != set(CAPTURES):
            raise ValueError("Unexpected Markdown cases")
        for key, sha in CAPTURES.items():
            raw = archive.read(f"ovisocr3-markdown-hf-smoke/{key}/capture.json")
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"{key}: original Markdown drift")
            row, gold = cases[key], json.loads(raw)
            if row["native"] != gold or not row["exact"]:
                raise ValueError(f"{key}: Markdown generation drift")
            inputs = row["inputs"]
            if (set(inputs) != FIELDS - {"attention_mask"}
                    or any(v["count"] <= 0 or v["max_abs"] != 0 for v in inputs.values())):
                raise ValueError(f"{key}: Markdown input drift")
            steps, ids = row["matched_prefix_logits"], gold["token_ids"]
            if len(steps) != len(ids):
                raise ValueError(f"{key}: incomplete logit trace")
            for i, (step, token) in enumerate(zip(steps, ids)):
                values = [step[k] for k in ("hf_norm", "native_norm", "cosine", "max_abs", "rms")]
                if (step["step"] != i or step["count"] != 248320 or not np.isfinite(values).all()
                        or any(step[k] != token for k in ("hf_id", "native_id", "hf_argmax", "native_argmax"))):
                    raise ValueError(f"{key}: invalid logit evidence at step {i}")
            summary[key] = {"tokens": len(ids), "stop_id": ids[-1],
                            "min_cosine": min(x["cosine"] for x in steps),
                            "max_abs": max(x["max_abs"] for x in steps)}
            if "prefill_pass" in row:
                summary[key]["prefill_pass"] = row["prefill_pass"]
                if row["prefill_pass"] is not True:
                    raise ValueError(f"{key}: native prefill failed despite matching output IDs")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--native-markdown", type=Path, help="Paired hosted comparison ZIP")
    args = parser.parse_args()
    result = replay(args.archives, args.captures)
    if args.native_markdown:
        result["native_markdown"] = native_markdown(args.native_markdown)
    print(json.dumps(result, indent=2, allow_nan=False))
    if any(row["first_different_id_index"] is not None or not row["text_exact"] or not row["stop_exact"]
           for model in result["plain_ocr"].values() for row in model["cases"].values()):
        raise SystemExit(1)
    if not all(row["exact"] for case in result["inputs"].values() for row in case.values()):
        raise SystemExit(1)
