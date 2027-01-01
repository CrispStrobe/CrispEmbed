"""Compare occurrence-linked German evidence on matched subsets."""

import argparse
from collections import Counter
import json
from pathlib import Path
import math
from georges import clean, load
from georges_parallel import dataset, EDITIONS, score
from georges_rerank import multilingual
from latin_wsd import encode


def extract(item, word, ref=None):
    if not item:
        return None
    if ref is not None and item["ref"] != ref:
        raise ValueError("Different target verse")
    span = item["span"]
    if span is None:
        return None
    tokens = span["tokens"]
    start, end = span["start"], span["end"]
    if (
        clean((span["word"],))[0] != word
        or type(span["source"]) is not int
        or span["source"] < 0
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(tokens)
        or end - start > 3
        or len(span["scores"]) != end - start
        or not all(math.isfinite(x) and 0.3 <= x <= 1.000001 for x in span["scores"])
        or any(not t.strip() for t in tokens)
    ):
        raise ValueError("Invalid word link")
    return tokens[start:end], tokens[max(0, start - 1) : end + 1]


def anchors(links):
    counts = {edition: Counter() for edition in EDITIONS}
    for line in Path(__file__).with_suffix(".tsv").read_text().splitlines():
        ref, word, *expected = line.split("\t")
        for edition, gold in zip(EDITIONS, expected, strict=True):
            if gold == "-":
                continue
            c = counts[edition]
            c["tested"] += 1
            result = extract(links[edition].get(ref), word.lower())
            if result is None:
                c["abstained"] += 1
            else:
                c["linked"] += 1
                c["correct"] += int(gold in result[0])
    return counts


def evaluate(root, archive, export, model, word_links, trial_index=None):
    rows, latin = load(trial_index or root / "georges.npz")
    if not all(row["reviewed"] for row in rows):
        raise ValueError("Use reviewed index")
    verses = json.loads(export.read_text())
    links = json.loads(word_links.read_text())
    _, cases = dataset(archive, verses, rows, trial_index is not None)
    matched = []
    texts = []
    coverage = Counter()
    for case in cases:
        ref, _, ctx, _, _ = case
        pair = []
        for key in EDITIONS:
            item = verses[ref][key]
            result = extract(links[key].get(ref), ctx[1], item["ref"])
            if result:
                coverage[key] += 1
                pair.append((item["text"], " ".join(result[0]), " ".join(result[1])))
        if len(pair) == 2:
            matched.append(case)
            texts.extend(t for mode in zip(*pair) for t in mode)
    result = dict(
        anchors=anchors(links), eligible=len(cases), linked=coverage, both=len(matched)
    )
    if not matched:
        return result
    gloss = {row["id"]: row["definition"] for row in rows}
    vectors = multilingual(
        model, [("", text, "") for text in [*gloss.values(), *texts]]
    )
    definitions = dict(zip(gloss, vectors[: len(gloss)], strict=True))
    translations = vectors[len(gloss) :].reshape(len(matched), 3, 2, -1)
    queries = encode(root, [c[2] for c in matched])
    for j, key in enumerate(("verse", "linked_span", "neighbours")):
        result[key] = score(
            matched, rows, latin, queries, definitions, translations[:, j]
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "export", "model", "word_links", "--trial-index"):
        parser.add_argument(name, type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
