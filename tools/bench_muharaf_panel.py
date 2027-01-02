#!/usr/bin/env python3
"""Score a Muharaf line panel with the native recognizer and normalized CER/WER.

Reads a manifest JSON (dataset/split/licence/rows with image_file + text),
runs ``test-muharaf <gguf> <image>`` per line, and records raw plus normalized
CER/WER.  Normalization follows upstream submission_code/ocr_helpers.py
TextConfig defaults: NFC, remove tatweel (U+0640), collapse whitespace, strip;
the no-punctuation variant additionally removes ASCII and Arabic punctuation.
No reference text or image is stored outside the manifest/results JSON.

Usage:
  python tools/bench_muharaf_panel.py --manifest panel.json --lines DIR \
      --bin build/test-muharaf --gguf muharaf-f16.gguf --label f16 \
      --out cer-panel-f16.json
"""

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

TATWEEL = "\u0640"
SPACE_PATTERN = re.compile(r"\s+")
ARABIC_PUNCTUATION = "،؛؟"
ASCII_PUNCTUATION = r"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
PUNCTUATION_PATTERN = re.compile("[" + re.escape(ASCII_PUNCTUATION + ARABIC_PUNCTUATION) + "]")


def normalize(text, keep_punctuation=True):
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace(TATWEEL, "")
    if not keep_punctuation:
        s = PUNCTUATION_PATTERN.sub("", s)
    s = SPACE_PATTERN.sub(" ", s)
    return s.strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(rows, key_ref, key_pred):
    char_edits = 0
    char_total = 0
    word_edits = 0
    word_total = 0
    cer_lines = []
    wer_lines = []
    exact = 0
    for r in rows:
        ref = r[key_ref]
        pred = r[key_pred]
        ce = edit_distance(list(ref), list(pred))
        we = edit_distance(ref.split(), pred.split())
        rt = max(len(ref), 1)
        wt = max(len(ref.split()), 1)
        char_edits += ce
        char_total += rt
        word_edits += we
        word_total += wt
        cer_lines.append(ce / rt)
        wer_lines.append(we / wt)
        if ref == pred:
            exact += 1
    n = max(len(rows), 1)
    return {
        "lines": len(rows),
        "lines_exact": exact,
        "char_edits": char_edits,
        "char_ref": char_total,
        "word_edits": word_edits,
        "word_ref": word_total,
        "char_micro": char_edits / max(char_total, 1),
        "char_macro": sum(cer_lines) / n,
        "word_micro": word_edits / max(word_total, 1),
        "word_macro": sum(wer_lines) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--bin", required=True, help="test-muharaf binary")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lm", default="", help="optional upstream char_lm.json: enable beam+5-gram LM decoding")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    rows = manifest["rows"][: args.limit] if args.limit else manifest["rows"]
    lines_dir = Path(args.lines)
    out_rows = []
    failures = []
    for row in rows:
        image = lines_dir / row["image_file"]
        cmd = [args.bin, args.gguf, str(image)]
        if args.lm:
            cmd += ["--lm", args.lm]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        pred = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if proc.returncode != 0 or not pred:
            failures.append(row["index"])
        out_rows.append({
            "index": row["index"],
            "reference": row["text"],
            "prediction": pred,
            "raw_cer": edit_distance(list(row["text"]), list(pred)) / max(len(row["text"]), 1),
            "norm": normalize(row["text"]),
            "pred_norm": normalize(pred),
            "norm_np": normalize(row["text"], keep_punctuation=False),
            "pred_norm_np": normalize(pred, keep_punctuation=False),
        })
    result = {
        "label": args.label,
        "model": args.gguf,
        "lm": args.lm or None,
        "dataset": manifest["dataset"],
        "dataset_revision": manifest["dataset_revision"],
        "dataset_license": manifest["dataset_license"],
        "split": manifest["split"],
        "offset": manifest["offset"],
        "length": manifest["length"],
        "lines": len(rows),
        "lines_decoded": len(rows) - len(failures),
        "lines_failed": failures,
        "row_indices": [r["index"] for r in rows],
        "normalization": {
            "raw": "no normalization (model output vs manifest text)",
            "norm": "NFC, tatweel U+0640 removed, whitespace collapsed, stripped",
            "norm_np": "norm plus ASCII/Arabic punctuation removed",
        },
        "metrics": {
            "raw": score(out_rows, "reference", "prediction"),
            "norm": score(out_rows, "norm", "pred_norm"),
            "norm_np": score(out_rows, "norm_np", "pred_norm_np"),
        },
        "per_line": [
            {"index": r["index"], "reference": r["reference"], "prediction": r["prediction"],
             "raw_cer": r["raw_cer"]}
            for r in out_rows
        ],
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"{args.label}: lines={result['lines']} failed={len(failures)} "
          f"raw CER={result['metrics']['raw']['char_micro']:.4f} WER={result['metrics']['raw']['word_micro']:.4f} | "
          f"norm CER={result['metrics']['norm']['char_micro']:.4f} WER={result['metrics']['norm']['word_micro']:.4f} | "
          f"norm_np CER={result['metrics']['norm_np']['char_micro']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
