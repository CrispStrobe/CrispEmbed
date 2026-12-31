#!/usr/bin/env python3
"""Score the PyLaia HOME-Alcar line model on the 40-line HOME-Alcar panel.

Runs the native CLI (crispembed -m <gguf> --ocr <line.jpg>) on the same 40
Teklia/HOME-Alcar-line test rows used for the Kraken PP-OCRv6 comparison
(tests/results/htr/kraken/20261231/bench-alcar40.json) and reports the same
metrics: NFKC + lowercase CER/WER, punctuation-stripped cer_np/wer_np (both
strings have Unicode P* punctuation removed; the ground truth's U+00AC marker
is removed first) and wall seconds for the 40 invocations.

Usage:
  python3 tools/bench_pylaia_alcar40.py --gguf pylaia-f16.gguf \
      --binary build/crispembed --lines /path/to/alcar \
      --out tests/results/pylaia/20261231/bench-alcar40.json \
      --samples-out tests/results/pylaia/20261231/bench-alcar40-samples.json
"""

import argparse
import json
import subprocess
import time
import unicodedata
from pathlib import Path


def lev(a, b):
    """Character/sequence edit distance (insert, delete, substitute)."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def norm(s):
    return unicodedata.normalize("NFKC", s).lower().strip()


def drop_punct(s):
    return "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))


def metrics(gt, hyp):
    a, b = norm(gt.replace("\u00ac", "")), norm(hyp)
    out = {}
    out["cer"] = lev(b, a) / max(1, len(a))
    wa, wb = a.split(), b.split()
    out["wer"] = lev(wb, wa) / max(1, len(wa))
    a2, b2 = drop_punct(a), drop_punct(b)
    out["cer_np"] = lev(b2, a2) / max(1, len(a2))
    wa2, wb2 = a2.split(), b2.split()
    out["wer_np"] = lev(wb2, wa2) / max(1, len(wa2))
    out["_gt_chars"] = len(a)
    out["_gt_words"] = len(wa)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--binary", default="build/crispembed")
    ap.add_argument("--lines", required=True, help="directory with line00.jpg..line39.jpg and .txt")
    ap.add_argument("--prefix", default="pylaia", help="model key in the JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples-out")
    args = ap.parse_args()

    lines_dir = Path(args.lines)
    rows = []
    t0 = time.perf_counter()
    for i in range(40):
        img = lines_dir / f"line{i:02d}.jpg"
        gt = (lines_dir / f"line{i:02d}.txt").read_text(encoding="utf-8").strip()
        proc = subprocess.run([args.binary, "-m", args.gguf, "--ocr", str(img)],
                              capture_output=True, text=True)
        out_lines = [l for l in proc.stdout.strip().splitlines() if l.strip() != ""]
        hyp = out_lines[-1] if out_lines else ""
        if proc.returncode != 0:
            hyp = ""
        m = metrics(gt, hyp)
        row = {"img": img.name, "gt": gt, "hyp": hyp,
               "cer": m["cer"], "wer": m["wer"], "cer_np": m["cer_np"], "wer_np": m["wer_np"],
               "rc": proc.returncode}
        rows.append(row)
        rows[-1]["_gt_chars"] = m["_gt_chars"]
        rows[-1]["_gt_words"] = m["_gt_words"]
    seconds = time.perf_counter() - t0

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    # micro CER/WER: recover the edit count of each line from the stored rate
    # and reference length (exact integers), and recompute the punctuation-
    # stripped edits directly.
    edits_cer = sum(round(r["cer"] * r["_gt_chars"]) for r in rows)
    edits_wer = sum(round(r["wer"] * r["_gt_words"]) for r in rows)
    chars_total = sum(r["_gt_chars"] for r in rows)
    words_total = sum(r["_gt_words"] for r in rows)
    edits_cer_np = 0
    chars_np_total = 0
    edits_wer_np = 0
    words_np_total = 0
    for r in rows:
        a = drop_punct(norm(r["gt"].replace("\u00ac", "")))
        b = drop_punct(norm(r["hyp"]))
        edits_cer_np += lev(b, a)
        chars_np_total += len(a)
        wa, wb = a.split(), b.split()
        edits_wer_np += lev(wb, wa)
        words_np_total += len(wa)
    summary = {
        "lines": len(rows),
        "cer_mean": round(mean("cer"), 4),
        "cer_micro": round(edits_cer / max(1, chars_total), 4),
        "wer_mean": round(mean("wer"), 4),
        "wer_micro": round(edits_wer / max(1, words_total), 4),
        "cer_np_mean": round(mean("cer_np"), 4),
        "cer_np_micro": round(edits_cer_np / max(1, chars_np_total), 4),
        "wer_np_mean": round(mean("wer_np"), 4),
        "wer_np_micro": round(edits_wer_np / max(1, words_np_total), 4),
        "seconds": round(seconds, 1),
        "lines_exact_rc0": sum(1 for r in rows if r["rc"] == 0),
    }
    result = {
        "dataset": "Teklia/HOME-Alcar-line",
        "dataset_license": "mit",
        "split": "test",
        "input": "first 40 test rows from datasets-server (rows 0..39), same lines as tests/results/htr/kraken/20261231/bench-alcar40.json",
        "binary": f"{args.binary} -m <gguf> --ocr <line.jpg> (native pylaia path, greedy CTC, no external LM)",
        "normalization": "NFKC+lowercase for cer/wer; punctuation-stripped for cer_np/wer_np; ground-truth \u00ac removed",
        "models": {args.prefix: summary},
        "per_line": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if args.samples_out:
        Path(args.samples_out).write_text(json.dumps({args.prefix: result["per_line"]}, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
