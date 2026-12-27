"""Align IAHLT training entity spans with the permitted Arabic POS training rows."""

from collections import Counter
import json
from pathlib import Path

from hq_arabic import IAHLT, NER_PINS, sentences
from report_refinement import V3, check, digest, read

TARGETS = ("O", "PER", "GPE", "LOC", "ORG", "FAC", "TIMEX", "TTL", "OTHER")
MASK = -100


def align(text, labels):
    # IAHLT counts Unicode characters. The shared tokenizer returns UTF-8 bytes.
    offsets = [0]
    for ch in text:
        offsets.append(offsets[-1] + len(ch.encode()))
    spans = []
    for start, end, tag in labels:
        check(0 <= start < end <= len(text), "invalid entity offsets")
        spans.append((offsets[start], offsets[end], TARGETS.index(tag) if tag in TARGETS else 8))
    for words, boundaries in sentences(text):
        targets = []
        for left, right in boundaries:
            containing = [(b - a, tag) for a, b, tag in spans if a <= left and right <= b]
            if containing:
                shortest = min(width for width, _ in containing)
                kinds = {tag for width, tag in containing if width == shortest}
                targets.append(kinds.pop() if len(kinds) == 1 else MASK)
            elif any(a < right and left < b for a, b, _ in spans):
                targets.append(MASK)
            else:
                targets.append(0)
        yield tuple(words), targets


def collect(records, wanted):
    index = {}
    for record in records:
        for key, values in align(record["text"], record["label"]):
            if key not in wanted:
                continue
            if key in index:
                # A repeated sentence can have different manual span boundaries.
                values = [a if a == b else MASK for a, b in zip(index[key], values, strict=True)]
            index[key] = values
    return index


def main():
    source, annotations = Path("ar.soft.jsonl"), Path("ar.ner")
    check(digest(annotations) == NER_PINS["train"], "wrong Arabic NER split")
    check(digest(source) == read(V3.parent / "distilled/distillation.json")["ar"]["input"],
          "wrong POS input")
    rows = {}
    with source.open() as stream:
        for i, line in enumerate(stream):
            split, domain, words, _, _, tags, *_ = json.loads(line)
            if domain == "iahlt-ar":
                check(split == "train", "IAHLT outside training partition")
                rows[i] = (tuple(words), tags)
    check(rows, "missing IAHLT training rows")
    with annotations.open() as stream:
        index = collect(map(json.loads, stream), {words for words, _ in rows.values()})
    counts, classes = Counter(), {tag: Counter() for tag in (*TARGETS, "MASK")}
    output = Path("ar.entities.jsonl")
    with output.open("w") as stream:
        for i, (words, tags) in rows.items():
            check(words in index, f"unmatched IAHLT row {i}")
            labels = index[words]
            for tag, target in zip(tags, labels, strict=True):
                key = TARGETS[target] if target >= 0 else "MASK"
                classes[key][tag] += 1
                counts[key] += 1
            stream.write(json.dumps([i, labels]) + "\n")
    report = dict(credit="Israeli Association of Human Language Technologies, Arabic IAHLT NER",
                  license="CC-BY-4.0", url=IAHLT + "train.jsonl", sha256=NER_PINS["train"],
                  pos=digest(source), aligned=digest(output), sentences=len(rows),
                  targets=TARGETS, counts=counts, silver_tags=classes)
    Path("alignment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(rows), counts, digest(output), flush=True)


if __name__ == "__main__":
    main()
