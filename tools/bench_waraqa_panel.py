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
# U+06D6..U+06ED small-high Quranic annotation marks (the WARAQA-06 scope).
SMALL_HIGH_MARKS = {chr(cp) for cp in range(0x06D6, 0x06EE)}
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


def align_chars(a, b):
    """Levenshtein alignment with mark-sensitive costs.

    Matches cost 0, same-kind substitutions cost 1, a mark aligned against a
    non-mark costs 3 (so a missing mark is classified as a deletion + an
    insertion rather than substituted with its neighbour), and gaps cost 1.
    Returns ops in forward order: ('match'|'sub'|'del'|'ins', ref_char, hyp_char).
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ca = a[i - 1]
        for j in range(1, m + 1):
            cb = b[j - 1]
            if ca == cb:
                cost = 0
            elif (ca in SMALL_HIGH_MARKS) != (cb in SMALL_HIGH_MARKS):
                cost = 3
            else:
                cost = 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            ca, cb = a[i - 1], b[j - 1]
            if ca == cb:
                cost = 0
            elif (ca in SMALL_HIGH_MARKS) != (cb in SMALL_HIGH_MARKS):
                cost = 3
            else:
                cost = 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("match" if ca == cb else "sub", ca, cb))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", a[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, b[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def cp_key(ch):
    return f"U+{ord(ch):04X}"


def mark_line_metrics(hyp, ref):
    """Mark-presence metrics for one (hypothesis, reference) pair.

    Scope is U+06D6..U+06ED on the raw/NFC strings.  `matched` counts
    reference marks emitted as the same codepoint in the alignment; `deleted`
    counts reference marks aligned to a gap; `substituted` counts reference
    marks aligned to a different mark; `inserted` counts extra hypothesis
    marks aligned to a gap.
    """
    a = normalize(ref, "raw")
    b = normalize(hyp, "raw")
    ref_marks = sum(1 for ch in a if ch in SMALL_HIGH_MARKS)
    hyp_marks = sum(1 for ch in b if ch in SMALL_HIGH_MARKS)
    matched = deleted = substituted = inserted = 0
    ref_by, hyp_by, matched_by, deleted_by, sub_by = {}, {}, {}, {}, {}
    for ch in a:
        if ch in SMALL_HIGH_MARKS:
            ref_by[cp_key(ch)] = ref_by.get(cp_key(ch), 0) + 1
    for ch in b:
        if ch in SMALL_HIGH_MARKS:
            hyp_by[cp_key(ch)] = hyp_by.get(cp_key(ch), 0) + 1
    for op, ca, cb in align_chars(a, b):
        if ca in SMALL_HIGH_MARKS:
            if op == "match":
                matched += 1
                matched_by[cp_key(ca)] = matched_by.get(cp_key(ca), 0) + 1
            elif op == "del":
                deleted += 1
                deleted_by[cp_key(ca)] = deleted_by.get(cp_key(ca), 0) + 1
            elif op == "sub":
                substituted += 1
                sub_by[cp_key(ca)] = sub_by.get(cp_key(ca), 0) + 1
        if op == "ins" and cb in SMALL_HIGH_MARKS:
            inserted += 1
    return {
        "reference_marks": ref_marks,
        "hypothesis_marks": hyp_marks,
        "aligned_matched": matched,
        "aligned_deleted": deleted,
        "aligned_substituted": substituted,
        "hypothesis_inserted": inserted,
        "emitted_fraction": matched / ref_marks if ref_marks else 0.0,
        "deleted_fraction": deleted / ref_marks if ref_marks else 0.0,
        "substituted_fraction": substituted / ref_marks if ref_marks else 0.0,
        "not_emitted_fraction": (deleted + substituted) / ref_marks if ref_marks else 0.0,
        "ref_marks_by_codepoint": ref_by,
        "hypothesis_marks_by_codepoint": hyp_by,
        "matched_marks_by_codepoint": matched_by,
        "deleted_marks_by_codepoint": deleted_by,
        "substituted_marks_by_codepoint": sub_by,
    }


def mark_score(pairs, with_lines=False):
    """Aggregate U+06D6..U+06ED mark-presence metrics over (hyp, ref) pairs."""
    metrics = [mark_line_metrics(hyp, ref) for hyp, ref in pairs]
    total_ref = sum(m["reference_marks"] for m in metrics)
    total_hyp = sum(m["hypothesis_marks"] for m in metrics)
    matched = sum(m["aligned_matched"] for m in metrics)
    deleted = sum(m["aligned_deleted"] for m in metrics)
    substituted = sum(m["aligned_substituted"] for m in metrics)
    inserted = sum(m["hypothesis_inserted"] for m in metrics)
    ref_by, hyp_by, matched_by, deleted_by, sub_by = {}, {}, {}, {}, {}
    for m in metrics:
        for dst, src in ((ref_by, m["ref_marks_by_codepoint"]),
                         (hyp_by, m["hypothesis_marks_by_codepoint"]),
                         (matched_by, m["matched_marks_by_codepoint"]),
                         (deleted_by, m["deleted_marks_by_codepoint"]),
                         (sub_by, m["substituted_marks_by_codepoint"])):
            for k, v in src.items():
                dst[k] = dst.get(k, 0) + v
    lines_with_ref = sum(1 for m in metrics if m["reference_marks"])
    lines_all_emitted = sum(1 for m in metrics
                            if m["reference_marks"] and m["aligned_matched"] == m["reference_marks"])
    lines_any_emitted = sum(1 for m in metrics
                            if m["reference_marks"] and m["aligned_matched"] > 0)
    result = {
        "scope": "U+06D6..U+06ED",
        "reference_marks": total_ref,
        "hypothesis_marks": total_hyp,
        "aligned_matched": matched,
        "aligned_deleted": deleted,
        "aligned_substituted": substituted,
        "hypothesis_inserted": inserted,
        "emitted_fraction": matched / total_ref if total_ref else 0.0,
        "deleted_fraction": deleted / total_ref if total_ref else 0.0,
        "substituted_fraction": substituted / total_ref if total_ref else 0.0,
        "not_emitted_fraction": (deleted + substituted) / total_ref if total_ref else 0.0,
        "hypothesis_mark_ratio": total_hyp / total_ref if total_ref else 0.0,
        "lines_with_reference_marks": lines_with_ref,
        "lines_all_reference_marks_emitted": lines_all_emitted,
        "lines_any_reference_mark_emitted": lines_any_emitted,
        "ref_marks_by_codepoint": ref_by,
        "hypothesis_marks_by_codepoint": hyp_by,
        "matched_marks_by_codepoint": matched_by,
        "deleted_marks_by_codepoint": deleted_by,
        "substituted_marks_by_codepoint": sub_by,
    }
    if with_lines:
        result["per_line"] = metrics
    return result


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
    mark_metrics = mark_score(pairs)
    books = sorted({row.get("book", "?") for row in rows})
    by_book = {}
    for b in books:
        idx = [i for i, row in enumerate(rows) if row.get("book", "?") == b]
        bp = [pairs[i] for i in idx]
        by_book[b] = {name: score(bp, name) for name in VARIANTS}
    # Optional paired-variant subset (synthetic clean/marked minimal pairs).
    variant_names = sorted({row.get("variant") for row in rows if row.get("variant")})
    by_variant = {}
    for v in variant_names:
        idx = [i for i, row in enumerate(rows) if row.get("variant") == v]
        vp = [pairs[i] for i in idx]
        by_variant[v] = {
            "lines": len(idx),
            "variants": {name: score(vp, name) for name in VARIANTS},
            "mark_metrics": mark_score(vp),
        }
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
        "mark_metrics": mark_metrics,
        "mark_metrics_definition": {
            "scope": "U+06D6..U+06ED on raw/NFC text",
            "emitted_fraction": "aligned identical reference marks / reference marks",
            "deleted_fraction": "reference marks aligned to a gap / reference marks",
            "substituted_fraction": "reference marks aligned to another mark / reference marks",
            "hypothesis_inserted": "hypothesis marks aligned to a gap",
            "alignment": "mark-sensitive Levenshtein; mark vs non-mark costs 3 (delete+insert)",
            "keep_variants": ["raw", "nfkc", "nfkc_nopunct"],
            "strip_variants": ["nfkc_nomarks", "nfkc_nomarks_nopunct", "nfkc_nomarks_nopunct_nospace"],
        },
        "by_book": by_book,
        "timing": timings,
    }
    if by_variant:
        result["by_variant"] = by_variant
    confs = [m["confidence"] for m in metas if "confidence" in m]
    if confs:
        result["confidence"] = {"mean": sum(confs) / len(confs), "min": min(confs), "max": max(confs), "n": len(confs)}
    if args.per_line:
        result["per_line"] = []
        for row, hyp, meta in zip(rows, preds, metas):
            rec = {"id": row["id"], "file": row["file"], "book": row.get("book"),
                   "page_title": row.get("page_title"), "ref": row["text"], "hyp": hyp,
                   "variant": row.get("variant"), "base_id": row.get("base_id"),
                   "mark_count": row.get("mark_count", 0),
                   "mark_metrics": mark_line_metrics(hyp, row["text"])}
            rec.update(meta)
            result["per_line"].append(rec)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    summary = {"label": result["label"], "lines": result["lines"],
               "raw": {k: result["raw"][k] for k in ("exact", "cer_micro", "cer_macro", "wer_micro", "wer_macro")},
               "norm": {k: result["norm"][k] for k in ("exact", "cer_micro", "cer_macro", "wer_micro", "wer_macro")},
               "mark_metrics": {k: mark_metrics[k] for k in (
                   "reference_marks", "hypothesis_marks", "aligned_matched", "aligned_deleted",
                   "aligned_substituted", "emitted_fraction", "deleted_fraction",
                   "lines_all_reference_marks_emitted")},
               "timing": timings}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
