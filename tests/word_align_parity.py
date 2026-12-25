#!/usr/bin/env python3
"""Compare a word-aligner GGUF with the original awesome-align / SimAlign.

Reads the JSON lines tools/dump_word_align_reference.py pairs writes and reports,
per extraction method: sentence pairs with identical links, links that differ,
and score / hidden-state errors. With --gold (awesome-align's examples/*.gold)
it also prints the alignment error rate of both sides.

    python tests/word_align_parity.py --model awesome-align-co-f32.gguf --method awesome \\
        --reference ref/awesome-enfr.jsonl --gold awesome-align/examples/enfr.gold --one-based

Exits 1 when fewer than --min-identical of the pairs match for any method.
CRISPEMBED_LIB selects the shared library.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from crispembed import CrispEmbed  # noqa: E402


def options(name):
    """Reference method name -> align_words arguments."""
    if name in ("softmax", "entmax15"):
        return {"method": "awesome", "extraction": name}
    words, _, matching = name.rpartition(":")
    return {"method": "simalign", "matching": matching, "average_words": bool(words)}


def read_gold(path, one_based):
    """Lines of `i-j` (sure) and `ipj` (possible) links."""
    gold = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        sure, possible = set(), set()
        for item in line.split():
            link = tuple(int(x) - one_based for x in item.replace("p", "-").split("-"))
            possible.add(link)
            if "-" in item:
                sure.add(link)
        gold.append((sure, possible))
    return gold


def aer(rows, gold):
    hit_sure = hit_possible = size = n_sure = 0
    for line, links in rows:
        sure, possible = gold[line]
        hit_sure += len(links & sure)
        hit_possible += len(links & possible)
        size += len(links)
        n_sure += len(sure)
    return 100 * (1 - (hit_sure + hit_possible) / (size + n_sure))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--gold")
    ap.add_argument("--one-based", action="store_true", help="gold indices start at 1")
    ap.add_argument("--only", help="comma-separated method names (default: all in the reference)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-identical", type=float, default=0.99)
    args = ap.parse_args()

    with open(args.reference, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f][: args.limit]
    gold = read_gold(args.gold, args.one_based) if args.gold else None
    model = CrispEmbed(args.model, n_threads=args.threads, lib_path=os.environ.get("CRISPEMBED_LIB"))

    for row in rows:
        for side, want in row.get("hidden", {}).items():
            _, got = model.encode_words(row[side])
            want = np.asarray(want, dtype=np.float32)
            if got.shape != want.shape:
                print(f"line {row['line']} {side}: shape {got.shape}, expected {want.shape}")
                return 1
            cos = (got * want).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1))
            print(f"hidden line {row['line']} {side}: max abs error {np.abs(got - want).max():.2e} "
                  f"(magnitude {np.abs(want).max():.1f}), min cosine {cos.min():.8f}")

    failed = False
    names = args.only.split(",") if args.only else list(rows[0]["links"])
    for name in names:
        identical = missing = extra = total = 0
        worst = 0.0
        ours, theirs = [], []
        start = time.perf_counter()
        for row in rows:
            got = {(x.src, x.tgt): x.score for x in model.align_words(row["src"], row["tgt"], **options(name))}
            want = {(x[0], x[1]): x[2:] for x in row["links"][name]}
            identical += got.keys() == want.keys()
            missing += len(want.keys() - got.keys())
            extra += len(got.keys() - want.keys())
            total += len(want)
            worst = max([worst] + [abs(got[k] - v[0]) for k, v in want.items() if v and k in got])
            ours.append((row["line"], set(got)))
            theirs.append((row["line"], set(want)))
        ms = 1000 * (time.perf_counter() - start) / len(rows)
        text = (f"{name:13s} identical {identical}/{len(rows)}, links missing {missing} extra {extra} of {total}, "
                f"{ms:.1f} ms/pair")
        if name in ("softmax", "entmax15"):
            text += f", max score error {worst:.1e}"
        if gold:
            text += f", AER {aer(ours, gold):.2f} (upstream {aer(theirs, gold):.2f})"
        print(text)
        failed |= identical < args.min_identical * len(rows)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
