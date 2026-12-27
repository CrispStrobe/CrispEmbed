"""Measure built-in Arabic entity decisions with the released GGUF and held-out IAHLT."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from audit_parser import CLASSES
from hq_arabic import NER_PINS, sentences
from report_context import baseline
from report_refinement import check, digest

MODEL = Path("baseline/ar.gguf")


def rows(record):
    # Match the v2 projection. Longer overlapping mentions take precedence.
    text = record["text"]
    offsets = [0]
    for ch in text:
        offsets.append(offsets[-1] + len(ch.encode()))
    labels = sorted(((a, b, "LOC" if tag == "GPE" else tag) for a, b, tag in record["label"]
                     if tag in ("PER", "GPE", "LOC", "ORG")), key=lambda s: s[0] - s[1])
    spans = [(offsets[a], offsets[b], CLASSES.index(tag)) for a, b, tag in labels]
    for words, boundaries in sentences(text):
        tags = [next((t for a, b, t in spans if left < b and right > a), 0)
                for left, right in boundaries]
        yield words, tags


def examples(part):
    check(part in ("val", "test"), "expected held-out IAHLT split")
    path = Path(part + ".ner")
    check(digest(path) == NER_PINS[part], "wrong IAHLT input")
    counts = Counter()
    result = []
    with path.open() as stream:
        for line in stream:
            doc = json.loads(line)
            counts["records"] += 1
            for words, truth in rows(doc):
                if len(words) > 512:
                    counts["skipped_long"] += 1
                    continue
                counts["sentences"] += 1
                counts["tokens"] += len(words)
                result.append((doc["doc_id"], words, truth))
    return counts, result


def infer(binary, part):
    check(digest(MODEL) == baseline("ar")["paired"]["sha256"]["candidate"], "wrong Arabic Q8")
    counts, records = examples(part)
    print(part, counts, flush=True)
    with Path(part + ".decisions").open("w") as stream:
        for begin in range(0, len(records), 1024):
            chunk = records[begin:begin + 1024]
            text = "".join(" ".join(row[1]) + "\n" for row in chunk)
            result = subprocess.run([binary, MODEL, "ar", "--audit"], input=text.encode(),
                                    check=True, stdout=subprocess.PIPE)
            for (doc, _, gold), line in zip(chunk, result.stdout.decode().splitlines(), strict=True):
                for tag, token in zip(gold, line.split(), strict=True):
                    pos, _, entity, _, _, label, margin = token.split("/")
                    check(CLASSES.index(entity) == (int(label) if pos != "PUNCT" and float(margin) > 0 else 0),
                          "legacy entity replay changed")
                    stream.write(f"{doc} {tag} {pos} {label} {margin}\n")
            print(part, begin + len(chunk), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("part", choices=["val", "test"])
    options = parser.parse_args()
    infer(options.binary, options.part)
