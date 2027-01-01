#!/usr/bin/env python3
"""CER/WER panel for Waraqa v1 GGUF line models and Tesseract-LSTM on frozen crops.

Runs one engine over the manifest rows (real-scanned Arabic Wikisource line
crops) and scores the readings against the frozen transcriptions.  The
normalisation variants are explicit in the output JSON:

  raw                           : NFC, whitespace collapsed, stripped
  nfkc                          : NFKC, Unicode format characters (bidi marks)
                                  removed, whitespace collapsed, stripped
  nfkc_nopunct                  : nfkc + Unicode punctuation (P*) removed
  nfkc_nomarks                  : nfkc + Arabic tashkeel and Quranic marks removed
  nfkc_nomarks_nopunct          : nfkc_nomarks + punctuation removed
  nfkc_nomarks_nopunct_nospace  : nfkc_nomarks_nopunct with all whitespace removed

CER is the Levenshtein edit distance over Unicode codepoints; WER over
whitespace-split words.  Micro is total edits / total reference units; macro is
the mean per-line ratio.  The manifest stores the GT and crop boxes; the
crops live next to it or under --image-root.

Usage:
  python3 tools/bench_waraqa_panel.py --manifest tests/results/waraqa/20270101/manifest.json \
      --image-root tests/data/waraqa-panel --engine waraqa \
      --model ~/.cache/crispembed/waraqa-v1-f16.gguf --label waraqa-v1-f16 \
      --output tests/results/waraqa/20270101/cer-panel-f16.json --per-line
  python3 tools/bench_waraqa_panel.py --manifest tests/results/waraqa/20270101/manifest.json \
      --image-root tests/data/waraqa-panel --engine tesseract --lang ara --psm 13 \
      --label tesseract-lstm-ara --output tests/results/waraqa/20270101/cer-panel-tesseract-ara.json --per-line
  # score externally produced predictions (JSONL/JSON records keyed by line id)
  python3 tools/bench_waraqa_panel.py --manifest tests/results/waraqa/20270101/manifest.json \
      --engine predictions --predictions preds.jsonl --engine-meta engine.json \
      --label qari-ocr-0.2.2.1-vl-2b-instruct \
      --output tests/results/waraqa/20270101/cer-panel-qari-0.2.2.1.json --per-line
"""

import argparse
import hashlib
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path

TASHKEEL = set(range(0x064B, 0x0653)) | set(range(0x0653, 0x0660)) | {0x0670} | {0x0640}
QURANIC = (set(range(0x0610, 0x061B)) | set(range(0x06D6, 0x06EE)) | set(range(0x08D3, 0x0900))
           | {0x06DD, 0x06DE, 0x06E9, 0xFD3E, 0xFD3F})
MARKS = TASHKEEL | QURANIC
FORMAT_CATEGORIES = {"Cf"}

VARIANTS = {
    "raw": "NFC, whitespace collapsed, stripped (diacritics, Quranic marks, punctuation, digits kept)",
    "nfkc": "NFKC, Unicode format characters (bidi marks) removed, whitespace collapsed, stripped",
    "nfkc_nopunct": "NFKC, format characters and Unicode punctuation (P*) removed, diacritics/Quranic marks kept, whitespace collapsed, stripped",
    "nfkc_nomarks": "NFKC, format characters, Arabic tashkeel U+064B..U+0652/U+0653..U+065F/U+0670, tatweel U+0640, Quranic annotation marks U+0610..U+061A, U+06D6..U+06ED, U+08D3..U+08FF and ornate brackets U+FD3E/U+FD3F removed, whitespace collapsed, stripped",
    "nfkc_nomarks_nopunct": "nfkc_nomarks plus Unicode punctuation (P*) removed, whitespace collapsed, stripped",
    "nfkc_nomarks_nopunct_nospace": "nfkc_nomarks_nopunct with all whitespace removed",
}


def normalize(text, variant="raw"):
    text = text.replace("\n", " ").replace("\r", " ")
    if variant == "raw":
        return unicodedata.normalize("NFC", text).strip()
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if cat in FORMAT_CATEGORIES:
            continue
        if variant in ("nfkc_nopunct", "nfkc_nomarks_nopunct", "nfkc_nomarks_nopunct_nospace") and cat.startswith("P"):
            continue
        if variant in ("nfkc_nomarks", "nfkc_nomarks_nopunct", "nfkc_nomarks_nopunct_nospace") and cp in MARKS:
            continue
        out.append(ch)
    s = " ".join("".join(out).split())
    if variant == "nfkc_nomarks_nopunct_nospace":
        s = "".join(s.split())
    return s


def lev(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pairs, variant):
    total_edit = total_ref = 0
    total_wer_edit = total_ref_words = 0
    ratios_cer, ratios_wer = [], []
    exact = 0
    for hyp, ref in pairs:
        hyp = normalize(hyp, variant)
        ref = normalize(ref, variant)
        if hyp == ref:
            exact += 1
        ed = lev(list(hyp), list(ref))
        total_edit += ed
        total_ref += len(ref)
        ratios_cer.append(ed / len(ref) if ref else (0.0 if not hyp else 1.0))
        hw, rw = hyp.split(), ref.split()
        wed = lev(hw, rw)
        total_wer_edit += wed
        total_ref_words += len(rw)
        ratios_wer.append(wed / len(rw) if rw else (0.0 if not hw else 1.0))
    n = len(pairs)
    return {
        "lines": n,
        "exact": exact,
        "exact_rate": exact / n if n else 0.0,
        "char_edits": total_edit,
        "ref_chars": total_ref,
        "cer_micro": total_edit / total_ref if total_ref else 0.0,
        "cer_macro": sum(ratios_cer) / n if n else 0.0,
        "word_edits": total_wer_edit,
        "ref_words": total_ref_words,
        "wer_micro": total_wer_edit / total_ref_words if total_ref_words else 0.0,
        "wer_macro": sum(ratios_wer) / n if n else 0.0,
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BENCH_RE = re.compile(r"waraqa-bench preprocess=([\d.]+) graph=([\d.]+) decode=([\d.]+) total=([\d.]+) ms conf=([\d.\-eE]+)")


def run_waraqa(rows, image_root, model, test_bin):
    preds, metas = [], []
    for row in rows:
        img = Path(row["file"])
        if not img.is_absolute() and image_root:
            img = Path(image_root) / img.name
        if not img.exists():
            raise SystemExit(f"missing image {img}")
        t0 = time.perf_counter()
        proc = subprocess.run([test_bin, model, str(img), "--bench"], capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise SystemExit(f"waraqa runtime failed on {row['id']} rc={proc.returncode}: {proc.stderr[-500:]}")
        hyp = proc.stdout.strip()
        m = BENCH_RE.search(proc.stderr)
        meta = {"wall_ms": wall_ms}
        if m:
            meta.update({"preprocess_ms": float(m.group(1)), "graph_ms": float(m.group(2)),
                         "decode_ms": float(m.group(3)), "total_ms": float(m.group(4)),
                         "confidence": float(m.group(5))})
        preds.append(hyp)
        metas.append(meta)
    engine_info = {
        "engine": "waraqa",
        "binary": Path(test_bin).name,
        "binary_sha256": sha256_file(test_bin) if Path(test_bin).exists() else None,
        "model": Path(model).name,
        "model_sha256": sha256_file(model) if Path(model).exists() else None,
    }
    return preds, metas, engine_info


def run_tesseract(rows, image_root, binary, lang, psm):
    preds, metas = [], []
    for row in rows:
        img = Path(row["file"])
        if not img.is_absolute() and image_root:
            img = Path(image_root) / img.name
        if not img.exists():
            raise SystemExit(f"missing image {img}")
        t0 = time.perf_counter()
        proc = subprocess.run([binary, str(img), "stdout", "-l", lang, "--psm", str(psm)],
                              capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise SystemExit(f"tesseract failed on {row['id']} rc={proc.returncode}: {proc.stderr[-500:]}")
        preds.append(" ".join(proc.stdout.split()))
        metas.append({"wall_ms": wall_ms, "total_ms": wall_ms})
    try:
        ver = subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.splitlines()
        version = ver[0].strip() if ver else None
    except OSError:
        version = None
    engine_info = {
        "engine": "tesseract",
        "binary": Path(binary).name,
        "version": version,
        "lang": lang,
        "psm": int(psm),
    }
    return preds, metas, engine_info


def run_predictions(rows, predictions_path, engine_meta_path):
    """Score externally produced predictions (JSONL or JSON list keyed by row id)."""
    raw = Path(predictions_path).read_text()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        recs_list = json.loads(raw)
    else:
        recs_list = [json.loads(line) for line in raw.splitlines() if line.strip()]
    recs = {}
    for r in recs_list:
        if "id" in r:
            recs[r["id"]] = r
    preds, metas, missing = [], [], []
    for row in rows:
        r = recs.get(row["id"])
        if r is None:
            missing.append(row["id"])
            continue
        preds.append(r.get("hyp", ""))
        meta = {k: v for k, v in r.items() if k not in ("id", "hyp", "ref")}
        meta.setdefault("wall_ms", meta.get("total_ms", 0.0))
        meta.setdefault("total_ms", meta.get("wall_ms", 0.0))
        metas.append(meta)
    if missing:
        raise SystemExit(f"missing predictions for {len(missing)} rows: {missing[:5]}")
    if engine_meta_path:
        engine_info = json.loads(Path(engine_meta_path).read_text())
    else:
        engine_info = {"engine": "predictions", "predictions": Path(predictions_path).name}
    engine_info.setdefault("engine", "predictions")
    return preds, metas, engine_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root")
    ap.add_argument("--engine", choices=["waraqa", "tesseract", "predictions"], required=True)
    ap.add_argument("--predictions", help="JSONL/JSON per-line predictions for --engine predictions")
    ap.add_argument("--engine-meta", help="Engine metadata JSON for --engine predictions")
    ap.add_argument("--model", help="Waraqa GGUF path")
    ap.add_argument("--test-bin", default="build/test-waraqa")
    ap.add_argument("--tesseract", default="/opt/homebrew/bin/tesseract")
    ap.add_argument("--lang", default="ara")
    ap.add_argument("--psm", type=int, default=13)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-line", action="store_true")
    ap.add_argument("--max-lines", type=int, default=1000)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    rows = manifest["rows"][: args.max_lines]
    image_root = args.image_root
    if image_root is None:
        image_root = str(Path(args.manifest).resolve().parents[3] / "tests/data/waraqa-panel")
    if args.engine == "waraqa":
        if not args.model:
            raise SystemExit("--model is required for --engine waraqa")
        preds, metas, engine_info = run_waraqa(rows, image_root, args.model, args.test_bin)
    elif args.engine == "predictions":
        if not args.predictions:
            raise SystemExit("--predictions is required for --engine predictions")
        preds, metas, engine_info = run_predictions(rows, args.predictions, args.engine_meta)
    else:
        preds, metas, engine_info = run_tesseract(rows, image_root, args.tesseract, args.lang, args.psm)

    pairs = [(hyp, row["text"]) for hyp, row in zip(preds, rows)]
    variants = {name: score(pairs, name) for name in VARIANTS}
    books = sorted({row.get("book", "?") for row in rows})
    by_book = {}
    for b in books:
        idx = [i for i, row in enumerate(rows) if row.get("book", "?") == b]
        bp = [pairs[i] for i in idx]
        by_book[b] = {name: score(bp, name) for name in VARIANTS}
    total_ms = [m.get("total_ms", m.get("wall_ms", 0.0)) for m in metas]
    wall_ms = [m.get("wall_ms", 0.0) for m in metas]
    timings = {
        "wall_s": sum(wall_ms) / 1000.0,
        "total_ms_sum": sum(total_ms),
        "mean_ms_per_line": sum(total_ms) / len(total_ms) if total_ms else 0.0,
        "max_ms": max(total_ms) if total_ms else 0.0,
        "mean_wall_ms_per_line": sum(wall_ms) / len(wall_ms) if wall_ms else 0.0,
    }
    result = {
        "label": args.label,
        "engine": engine_info,
        "manifest": args.manifest,
        "dataset": manifest.get("dataset"),
        "licence": manifest.get("licence"),
        "split": manifest.get("split"),
        "lines": len(pairs),
        "normalization": VARIANTS,
        "raw": variants["raw"],
        "norm": variants["nfkc_nomarks_nopunct"],
        "variants": variants,
        "by_book": by_book,
        "timing": timings,
    }
    confs = [m["confidence"] for m in metas if "confidence" in m]
    if confs:
        result["confidence"] = {"mean": sum(confs) / len(confs), "min": min(confs), "max": max(confs), "n": len(confs)}
    if args.per_line:
        result["per_line"] = []
        for row, hyp, meta in zip(rows, preds, metas):
            rec = {"id": row["id"], "file": row["file"], "book": row.get("book"),
                   "page_title": row.get("page_title"), "ref": row["text"], "hyp": hyp}
            rec.update(meta)
            result["per_line"].append(rec)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"label": result["label"], "lines": result["lines"],
                      "raw": {k: result["raw"][k] for k in ("exact", "cer_micro", "cer_macro", "wer_micro", "wer_macro")},
                      "norm": {k: result["norm"][k] for k in ("exact", "cer_micro", "cer_macro", "wer_micro", "wer_macro")},
                      "timing": timings}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
