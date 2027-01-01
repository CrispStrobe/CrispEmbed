#!/usr/bin/env python3
"""Bounded CATMuS/medieval test CER/WER panel for medieval TrOCR GGUFs.

Runs a model on every line listed in a panel manifest (produced from
https://datasets-server.huggingface.co/filter?dataset=CATMuS/medieval...),
scores raw and NFKC+lowercase CER/WER (medieval characters such as long-s,
combining tildes and abbreviations are kept) and writes a JSON record.

Usage:
  python tools/bench_trocr_medieval_panel.py \
      --manifest panel-manifest-print.json --images panel/print \
      --gguf trocr-medieval-print-f16.gguf --label f16 \
      --binary build/test-ocr-recognize --out cer-panel-print.json
"""

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path


def levenshtein(a, b):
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


def norm_text(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return " ".join(s.split())


def score(ref, pred):
    out = {}
    ref_raw = " ".join(ref.split())
    pred_raw = " ".join(pred.split())
    for tag, r, p in (("raw", ref_raw, pred_raw), ("norm", norm_text(ref), norm_text(pred))):
        ed = levenshtein(r, p)
        out[f"cer_{tag}"] = ed / max(1, len(r))
        out[f"edit_{tag}"] = ed
        out[f"chars_{tag}"] = len(r)
        rw, pw = r.split(), p.split()
        wed = levenshtein(rw, pw)
        out[f"wer_{tag}"] = wed / max(1, len(rw))
        out[f"words_{tag}"] = len(rw)
        out[f"word_edits_{tag}"] = wed
    return out


def recognize(binary, gguf, image):
    env = dict(**__import__("os").environ)
    env["MATH_OCR_FORCE_CPU"] = "1"
    t0 = time.time()
    proc = subprocess.run([binary, gguf, str(image)], capture_output=True, env=env)
    dt = time.time() - t0
    # Upstream tokenizer.decode uses UTF-8 errors="replace"; mirror that when
    # a rare byte-level token sequence is not valid UTF-8.
    out = proc.stdout.decode("utf-8", errors="replace")
    err = proc.stderr.decode("utf-8", errors="replace")
    m = re.search(r'Recognized text \(\d+ chars\):\n  "(.*)"', out, re.S)
    if not m:
        raise RuntimeError(f"cannot parse recognizer output for {image}:\n{out[-500:]}\n{err[-500:]}")
    return m.group(1), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--label", default="f16")
    ap.add_argument("--binary", default="build/test-ocr-recognize")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    rows = manifest["rows"]
    if args.limit:
        rows = rows[: args.limit]
    records = []
    seconds = []
    for i, row in enumerate(rows):
        img = Path(args.images) / row["image_file"]
        pred, dt = recognize(args.binary, args.gguf, img)
        seconds.append(dt)
        sc = score(row["text"], pred)
        rec = {
            "index": i,
            "row_idx": row["row_idx"],
            "script_type": row.get("script_type", ""),
            "image_file": row["image_file"],
            "image_sha256": row["image_sha256"],
            "reference": row["text"],
            "prediction": pred,
            "seconds": round(dt, 3),
        }
        rec.update(sc)
        records.append(rec)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(rows)} lines", file=sys.stderr)

    def micro(prefix):
        return sum(r[f"edit_{prefix}"] for r in records) / max(1, sum(r[f"chars_{prefix}"] for r in records))

    def macro(prefix):
        return sum(r[f"cer_{prefix}"] for r in records) / max(1, len(records))

    def wer_micro(tag):
        return sum(r[f"word_edits_{tag}"] for r in records) / max(1, sum(r[f"words_{tag}"] for r in records))

    def wer_macro(tag):
        return sum(r[f"wer_{tag}"] for r in records) / max(1, len(records))

    result = {
        "model": manifest.get("model", ""),
        "dataset": manifest["dataset"],
        "dataset_revision": manifest["dataset_revision"],
        "dataset_license": manifest["dataset_license"],
        "config": manifest["config"],
        "split": manifest["split"],
        "filter_parts": manifest.get("filter_parts", []),
        "gguf": Path(args.gguf).name,
        "gguf_bytes": Path(args.gguf).stat().st_size,
        "label": args.label,
        "lines": len(records),
        "scoring": {
            "raw": "exact reference and prediction, leading/trailing and repeated whitespace collapsed",
            "norm": "NFKC + lowercase + whitespace collapse; medieval characters (ſ, combining tildes, macrons, ⁊, ꝑ) preserved",
            "cer": "Levenshtein char edits / reference chars (micro) and mean per-line CER (macro)",
            "wer": "Levenshtein word edits / reference words (micro) and mean per-line WER (macro)",
        },
        "aggregate": {
            "cer_raw_micro": micro("raw"),
            "cer_raw_macro": macro("raw"),
            "cer_norm_micro": micro("norm"),
            "cer_norm_macro": macro("norm"),
            "wer_raw_micro": wer_micro("raw"),
            "wer_raw_macro": wer_macro("raw"),
            "wer_norm_micro": wer_micro("norm"),
            "wer_norm_macro": wer_macro("norm"),
            "exact_norm": sum(1 for r in records if r["cer_norm"] == 0.0),
            "seconds_total": round(sum(seconds), 2),
            "seconds_mean": round(sum(seconds) / max(1, len(seconds)), 3),
        },
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    a = result["aggregate"]
    print(f"{args.label}: lines={len(records)} CER raw micro={a['cer_raw_micro']:.4f} macro={a['cer_raw_macro']:.4f} "
          f"norm micro={a['cer_norm_micro']:.4f} macro={a['cer_norm_macro']:.4f} "
          f"WER norm micro={a['wer_norm_micro']:.4f} exact_norm={a['exact_norm']} "
          f"seconds={a['seconds_total']}")


if __name__ == "__main__":
    main()
