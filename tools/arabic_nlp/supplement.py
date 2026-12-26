"""Project nested IAHLT annotations and filter OCR of public-domain editions."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from corpus import checked, words, split, annotate
from train import NER, norm


# Match the longest bounded entity first. B/I distinction isn't modeled.
def iahlt():
    for part, name, digest in [
        (
            "test",
            "test",
            "88a9a636c966acd48ee575d20383526fc0d51611f8e329f2e078efd1895deeaf",
        ),
        (
            "dev",
            "val",
            "fde6df7118c13d50cb147bb0552ae509a5894e40556dd5cfb2f0c2f9b144e2b0",
        ),
        (
            "train",
            "train",
            "20f7df8133499c988bd4703b6574f684198138fc3d0482c0912fd8221f5d65ee",
        ),
    ]:
        with checked(name + ".ner", digest).open() as f:
            for row in f:
                d = json.loads(row)
                spans = sorted(
                    [
                        (a, b, "LOC" if t == "GPE" else t)
                        for a, b, t in d["label"]
                        if t in ("PER", "LOC", "ORG", "GPE")
                    ],
                    key=lambda s: s[0] - s[1],
                )
                toks = list(
                    re.finditer(r"[ء-غف-يٱً-ٰٟـ]+|[a-zA-Z]+|[0-9٠-٩]+|[^\s]", d["text"])
                )
                if not 1 <= len(toks) <= 128:
                    continue
                labels = []
                for m in toks:
                    t = next(
                        (tag for a, b, tag in spans if m.start() < b and m.end() > a),
                        "O",
                    )
                    labels.append([-100, -100, NER.index(t), -100])
                yield part, "iahlt", [m.group() for m in toks], labels


def ocr():
    # Break at low confidence rather than stitching distant fragments together.
    for book, genre, first in [
        ("141230", "logic", 26),
        ("188001", "philosophy", 16),
        ("193574", "theology", 16),
    ]:
        for page in range(first, 116):
            path = Path(f"pages/{book}_{page}.tsv")
            with path.open() as f:
                span = []
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    if row["level"] != "5":
                        continue
                    seq = words(row["text"])
                    good = (
                        float(row["conf"]) >= 65 and seq and all(norm(t) for t in seq)
                    )
                    if good:
                        span.extend(seq)
                    if not good or len(span) >= 32 or span[-1] in ".؛؟":
                        if len(span) >= 5:
                            yield split(page), genre, span, None
                        span = []
                if len(span) >= 5:
                    yield split(page), genre, span, None


def merge():
    seen = set()
    stats = Counter()

    def read(name):
        with open(name) as f:
            for line in f:
                yield json.loads(line)

    with open("combined.jsonl", "w") as f:
        for rows in [iahlt(), read("silver.jsonl"), read("books.jsonl")]:
            for part, domain, w, labels in rows:
                key = tuple(map(norm, w))
                # Some MASAQ word fields span whitespace. Their projected
                # labels cannot be aligned one-to-one with native tokens.
                if not all(key) or key in seen or " ".join(w).split() != w:
                    continue
                seen.add(key)
                stats[part, domain] += len(w)
                print(json.dumps([part, domain, w, labels], ensure_ascii=False), file=f)
    print(stats)


if __name__ == "__main__":
    annotate(ocr(), "books.jsonl")
    merge()
