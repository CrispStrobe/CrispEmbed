#!/usr/bin/env python3
"""Hebrew handwriting CER/WER panel for the HeOCR engine 29 line reader.

Runs the native HeOCR line recognizer (``test-heocr <gguf> <line.png>``) on a
manifest of handwritten Hebrew line crops and reports character/word error
rates against the reference transcription.  The default manifest is the
HeOCR/hebrew-handwriting-lines-v1 DEV sample recorded in
``tests/results/heocr/20261231/cer-panel-manifest.json`` (CC0-1.0).

Normalization variants (all reported, none is the single truth):

  raw      reference and hypothesis exactly as given (no normalization)
  norm     NFKC, niqqud and cantillation marks (Unicode Mn) removed, whitespace
           collapsed.  Hebrew final forms and punctuation are KEPT (they are
           orthographic / part of the line).
  norm_ns  ``norm`` with all whitespace removed (character errors only)
  norm_np  ``norm`` with punctuation removed (Unicode category P*), whitespace
           collapsed and Hebrew final forms folded to medial (ך→כ, ם→מ, ן→נ,
           ף→פ, ץ→צ) for a punctuation-insensitive comparison

The decoder inside the runtime already carries the CTC prefix beam search with
the six-gram character LM and the word unigram prior, so these numbers are not
a greedy-CTC baseline.

Usage:
  python3 tools/bench_heocr_handwriting_panel.py \\
    --manifest tests/results/heocr/20261231/cer-panel-manifest.json \\
    --images-dir /tmp/heocr-panel --gguf heocr-handwriting-v1.4-f16.gguf \\
    --binary build/test-heocr --out tests/results/heocr/20261231/cer-panel.json
"""

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

FINAL_FOLD = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})


def strip_marks(s):
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = strip_marks(s)
    return " ".join(s.split())


def norm_ns(s):
    return "".join(norm(s).split())


def norm_np(s):
    s = norm(s)
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    s = s.translate(FINAL_FOLD)
    return " ".join(s.split())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(ref, hyp, variant, level):
    if variant == "raw":
        r, h = ref, hyp
    elif variant == "norm":
        r, h = norm(ref), norm(hyp)
    elif variant == "norm_ns":
        r, h = norm_ns(ref), norm_ns(hyp)
    else:
        r, h = norm_np(ref), norm_np(hyp)
    if level == "char":
        return edit_distance(r, h), len(r)
    rw, hw = r.split(), h.split()
    return edit_distance(rw, hw), len(rw)


def summarize(pairs, variant):
    out = {}
    for level in ("char", "word"):
        errs = total = 0
        per_line = []
        exact = 0
        for ref, hyp in pairs:
            d, n = score(ref, hyp, variant, level)
            errs += d
            total += n
            exact += d == 0
            per_line.append(d / n if n else 0.0)
        out[f"{level}_micro"] = round(errs / total, 4) if total else None
        out[f"{level}_macro"] = round(sum(per_line) / len(per_line), 4) if per_line else None
        out[f"{level}_errors"] = errs
        out[f"{level}_ref_units"] = total
        if level == "char":
            out["lines_exact"] = exact
    return out


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                tmp.write_bytes(r.read())
            tmp.replace(dest)
            return dest
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    return dest


def run_line(row, args):
    image = Path(args.images_dir) / f"row{row['index']:04d}.png"
    try:
        fetch(row["url"], image)
    except Exception as exc:
        return {"index": row["index"], "error": f"download: {exc}"}
    started = time.time()
    try:
        proc = subprocess.run([args.binary, args.gguf, str(image)], capture_output=True, text=True,
                              timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"index": row["index"], "error": "timeout"}
    elapsed = time.time() - started
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        return {"index": row["index"], "error": f"rc={proc.returncode} {proc.stderr[-200:]}"}
    return {"index": row["index"], "hyp": lines[0], "seconds": round(elapsed, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--binary", required=True, help="test-heocr binary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--profile", default="heocr-reader-handwriting-v1.4",
                    help="profile label recorded in the JSON (e.g. heocr-reader-handwriting-mobile-v1.0)")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    Path(args.images_dir).mkdir(parents=True, exist_ok=True)
    rows = manifest["rows"]
    results = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_line, row, args): row for row in rows}
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            results[res["index"]] = res
            if "error" in res:
                print(f"row {res['index']}: ERROR {res['error']}", flush=True)
            else:
                print(f"row {res['index']}: {res['hyp']} ({res['seconds']}s)", flush=True)
    wall = time.time() - started

    graded, failed = [], []
    by_index = {row["index"]: row for row in rows}
    for idx, res in sorted(results.items()):
        if "error" in res:
            failed.append(res)
        else:
            graded.append((by_index[idx], res["hyp"], res["seconds"]))
    pairs = [(row["text"], hyp) for row, hyp, _ in graded]

    metrics = {variant: summarize(pairs, variant) for variant in ("raw", "norm", "norm_ns", "norm_np")}
    subsets = {}
    for key, pred in {
        "text_doubtful": lambda r: r.get("text_doubtful") is True,
        "text_clear": lambda r: r.get("text_doubtful") is False,
        "kids": lambda r: r["source_type"] == "kids",
        "staff_family": lambda r: r["source_type"] == "staff_family",
        "phone_photo": lambda r: r["capture"] == "phone_photo",
        "scanner": lambda r: r["capture"] != "phone_photo",
    }.items():
        sub = [(r["text"], h) for r, h, _ in graded if pred(r)]
        if sub:
            subsets[key] = {"lines": len(sub), **{f"norm_{k}": v for k, v in summarize(sub, "norm").items()}}

    doc = {
        "profile": args.profile,
        "dataset": manifest["dataset"],
        "dataset_revision": manifest["dataset_revision"],
        "dataset_license": manifest["licence"],
        "split": manifest["split"],
        "selection": manifest["selection"],
        "row_indices": [r["index"] for r in rows],
        "lines": len(rows),
        "lines_decoded": len(graded),
        "lines_failed": failed,
        "binary": f"test-heocr <gguf> <line.png> ({args.binary})",
        "gguf": Path(args.gguf).name,
        "normalization": {
            "raw": "no normalization",
            "norm": "NFKC; niqqud/cantillation (Unicode Mn) removed; whitespace collapsed; "
                    "final forms, punctuation and spaces kept",
            "norm_ns": "norm with all whitespace removed (character edit distance on letters+punctuation)",
            "norm_np": "norm with punctuation removed (Unicode P*), whitespace collapsed, "
                       "Hebrew final forms folded to medial (ך→כ ם→מ ן→נ ף→פ ץ→צ)",
            "metrics": "micro = sum edit distance / sum reference units; macro = mean per-line rate; "
                       "WER units are whitespace tokens of the variant string",
        },
        "decoder": "native runtime: CTC top-k prefix beam search (beam 12, top-k 8) with six-gram "
                   "character LM (0.25), length bonus 0.6 and word unigram prior (0.10) from heocr.priors",
        "seconds_wall": round(wall, 1),
        "seconds_decode_sum": round(sum(s for _, _, s in graded), 1),
        "metrics": metrics,
        "subsets": subsets,
        "per_line": [
            {"index": r["index"], "id": r["id"], "source_type": r["source_type"], "capture": r["capture"],
             "writer_id": r["writer_id"], "text_doubtful": r["text_doubtful"], "marks": r["marks"],
             "ref": r["text"], "hyp": h, "seconds": s,
             "cer_norm": round(score(r["text"], h, "norm", "char")[0] / max(1, score(r["text"], h, "norm", "char")[1]), 4)}
            for r, h, s in graded
        ],
    }
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print("\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in metrics.items()))
    print(f"lines={len(graded)}/{len(rows)} failed={len(failed)} wall={wall:.1f}s decode_sum={doc['seconds_decode_sum']}s")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
