#!/usr/bin/env python3
"""Bounded CER/WER panel for a HeOCR 48 px CRNN GGUF (print/modern/pointed/...).

Runs test-heocr-crnn once over the panel images (multi-image TSV mode: image,
text, confidence, accepted, convention, total_ms) and scores the reading
against the manifest transcriptions.  The normalization is explicit in the
output JSON:

  raw   : the strings as they stand (NFC, trailing whitespace stripped)
  norm  : NFC, Hebrew points/cantillation removed (U+0591..U+05BD, U+05BF,
          U+05C1, U+05C2, U+05C4, U+05C5, U+05C7), all Unicode punctuation
          removed, whitespace collapsed, stripped

CER is the Levenshtein edit distance over Unicode codepoints; WER over
whitespace-split words.  Both micro (total edits / total reference units) and
macro (mean per-line ratio) are reported; timing is the per-line total_ms
from the runtime.

Usage:
  python3 tools/bench_heocr_crnn_panel.py --model heocr-modern-v1.1-f16.gguf \
      --manifest panels/rivok-manifest.json --image-root DIR \
      --label modern-v1.1-rivok-dev100 --output panel-modern.json \
      [--convention N] [--per-line]
"""

import argparse
import json
import subprocess
import time
import unicodedata
from pathlib import Path

POINTS = set(range(0x0591, 0x05BE)) | {0x05BF, 0x05C1, 0x05C2, 0x05C4, 0x05C5, 0x05C7}


def normalize(text, strip_marks=True):
    text = unicodedata.normalize("NFC", text).replace("\n", " ").replace("\r", " ")
    out = []
    for ch in text:
        cp = ord(ch)
        if strip_marks and cp in POINTS:
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        out.append(ch)
    return " ".join("".join(out).split())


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


def score(pairs, norm):
    total_edit = total_ref = 0
    total_wer_edit = total_ref_words = 0
    micro_cer, micro_wer, exact = [], [], 0
    for hyp, ref in pairs:
        if norm:
            hyp, ref = normalize(hyp), normalize(ref)
        else:
            hyp, ref = hyp.strip(), ref.strip()
        if hyp == ref:
            exact += 1
        ed = lev(list(hyp), list(ref))
        total_edit += ed
        total_ref += len(ref)
        micro_cer.append(ed / len(ref) if ref else (0.0 if not hyp else 1.0))
        hw, rw = hyp.split(), ref.split()
        wed = lev(hw, rw)
        total_wer_edit += wed
        total_ref_words += len(rw)
        micro_wer.append(wed / len(rw) if rw else (0.0 if not hw else 1.0))
    n = len(pairs)
    return {
        "lines": n,
        "exact": exact,
        "exact_rate": exact / n if n else 0.0,
        "char_edits": total_edit,
        "ref_chars": total_ref,
        "cer_micro": total_edit / total_ref if total_ref else 0.0,
        "cer_macro": sum(micro_cer) / n if n else 0.0,
        "word_edits": total_wer_edit,
        "ref_words": total_ref_words,
        "wer_micro": total_wer_edit / total_ref_words if total_ref_words else 0.0,
        "wer_macro": sum(micro_wer) / n if n else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", help="directory used to resolve manifest file basenames")
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--convention", type=int, default=None)
    ap.add_argument("--per-line", action="store_true")
    ap.add_argument("--test-bin", default="build/test-heocr-crnn")
    ap.add_argument("--max-lines", type=int, default=1000)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    rows = manifest["rows"][: args.max_lines]
    paths = []
    refs = []
    for row in rows:
        f = row["file"]
        p = Path(f)
        if not p.is_absolute():
            if args.image_root and (Path(args.image_root) / p.name).exists():
                p = Path(args.image_root) / p.name
            elif args.image_root and (Path(args.image_root) / f).exists():
                p = Path(args.image_root) / f
        if not p.exists():
            raise SystemExit(f"missing image {p}")
        paths.append(str(p))
        refs.append(row.get("text", ""))
    cmd = [args.test_bin, args.model] + paths + ["--fields"]
    if args.convention is not None:
        cmd += ["--convention", str(args.convention)]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"native failed rc={proc.returncode}: {proc.stderr[-800:]}")
    out_rows = [ln.split("\t") for ln in proc.stdout.strip().splitlines() if ln.count("\t") >= 5]
    if len(out_rows) != len(paths):
        raise SystemExit(f"expected {len(paths)} output rows, got {len(out_rows)}")
    pairs = []
    times = []
    confs = []
    accepted = 0
    conventions = {}
    per_line = []
    for row, ref in zip(out_rows, refs):
        text = row[1]
        pairs.append((text, ref))
        times.append(float(row[5]))
        confs.append(float(row[2]))
        accepted += 1 if row[3] == "1" else 0
        conventions[row[4]] = conventions.get(row[4], 0) + 1
        if args.per_line:
            per_line.append({"hop": text, "ref": ref, "confidence": float(row[2]), "accepted": row[3] == "1",
                             "convention": int(row[4]), "total_ms": float(row[5])})
    result = {
        "label": args.label,
        "model": args.model,
        "manifest": args.manifest,
        "dataset": manifest.get("dataset"),
        "dataset_revision": manifest.get("revision", manifest.get("config")),
        "licence": manifest.get("licence") or sorted({r.get("licence") for r in rows if r.get("licence")}),
        "split": manifest.get("split"),
        "lines": len(pairs),
        "normalization": {
            "raw": "NFC source and hypothesis, trailing whitespace stripped",
            "norm": "NFC, Hebrew points/cantillation U+0591..U+05BD/U+05BF/U+05C1/U+05C2/U+05C4/U+05C5/U+05C7 removed, Unicode punctuation removed, whitespace collapsed",
        },
        "raw": score(pairs, False),
        "norm": score(pairs, True),
        "timing": {
            "wall_s": wall,
            "total_ms_sum": sum(times),
            "mean_ms_per_line": sum(times) / len(times),
            "max_ms": max(times),
        },
        "confidence": {
            "mean": sum(confs) / len(confs),
            "accepted": accepted,
            "rejected_below_min_confidence": len(confs) - accepted,
        },
        "conventions": conventions,
    }
    if args.per_line:
        result["per_line"] = per_line
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("label", "lines", "raw", "norm", "timing", "confidence")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
