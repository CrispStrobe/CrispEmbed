"""Evaluate authored Latin sentences separately from dictionary quotations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from georges import (
    MIN_GAP,
    clean,
    compatible_ids,
    inventory,
    load,
    rank,
    supported_frame,
)
from latin_wsd import encode, normalize


def cases(path, rows):
    corpus = {r["group"] for r in rows}
    keys = inventory(rows)
    for line in path.read_text(encoding="utf8").splitlines():
        lemma, pos, label, word, text = line.split("\t")
        before, after = text.split(word)
        if before[-1:].isalpha() or after[:1].isalpha():
            raise ValueError("Partial word")
        ctx = (before, word, after)
        group = normalize(" ".join(clean(ctx)))
        if group in corpus:
            raise ValueError(f"Overlapping case: {text}")
        corpus.add(group)
        ids = keys[normalize(lemma), pos]
        targets = {rows[i]["id"] for i in ids if rows[i]["id"].endswith(".tl" + label)}
        if len(targets) != 1:
            raise ValueError(f"Unknown or ambiguous label: {text}")
        yield lemma, word, ctx, targets.pop(), ids


def compare(rows, vectors, data, queries):
    results = {}
    for use_forms in (False, True):
        by_lemma = defaultdict(Counter)
        for (lemma, word, ctx, expected, ids), query in zip(data, queries, strict=True):
            pool = compatible_ids(rows, ids, word) if use_forms else ids
            counts = by_lemma[lemma]
            counts["tested"] += 1
            counts["filtered"] += len(pool) < len(ids)
            counts["lost_gold"] += not any(rows[i]["id"] == expected for i in pool)
            ranked = rank(rows, vectors, pool, query)
            if not ranked:
                continue
            ordered, gap, consistent = ranked
            correct = ordered[0]["id"] == expected
            counts["first_correct"] += correct
            if (
                gap >= MIN_GAP
                and consistent
                and (
                    not use_forms
                    or supported_frame(rows, pool, ordered[0], clean(ctx), original=ctx)
                )
            ):
                counts["suggested"] += 1
                counts["correct"] += correct
        total = Counter()
        for c in by_lemma.values():
            c["abstained"] = c["tested"] - c["suggested"]
            c["wrong_suggestions"] = c["suggested"] - c["correct"]
            total.update(c)
        results["forms" if use_forms else "baseline"] = dict(
            total=total, lemmas=by_lemma
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--validation", action="store_true")
    group.add_argument("--second-sample", action="store_true")
    group.add_argument("--objects", action="store_true")
    args = parser.parse_args()
    rows, vectors = load(args.root / "georges.npz")
    data = list(cases(Path(__file__).with_name("georges_contrasts.tsv"), rows))
    if args.validation or args.objects:
        name = "georges_objects.tsv" if args.objects else "georges_validation.tsv"
        held = list(cases(Path(__file__).with_name(name), rows))
        if args.objects:
            data.extend(cases(Path(__file__).with_name("georges_validation.tsv"), rows))
        if {normalize(" ".join(clean(t[2]))) for t in held} & {
            normalize(" ".join(clean(t[2]))) for t in data
        }:
            raise ValueError("Repeated development context")
        data = held
    if args.second_sample:
        data = list(cases(Path(__file__).with_name("georges_second.tsv"), rows))
    queries = encode(args.root, [clean(item[2]) for item in data])
    print(json.dumps(compare(rows, vectors, data, queries), indent=2))
