"""Measure native decoded changes across precisions on the complete UD test input."""

import argparse
import json
from pathlib import Path
import subprocess as sp


def compare(binary, directory, source, lang):
    with source.open() as stream:
        words = [row[2] for row in map(json.loads, stream) if row[0] == "test"]
    if not words or any(not row or " ".join(row).split() != row for row in words):
        raise ValueError("Invalid test input")
    payload = "".join(" ".join(row) + "\n" for row in words).encode()
    report = dict(sentences=len(words), tokens=sum(map(len, words)), changed={})
    for size in ("sm", "md", "lg"):
        for kind in ("f32", "f16", "q8_0", "q4_0"):
            name = f"{lang}_v2_{size}-{kind}.gguf"
            raw = sp.check_output([binary, directory / name, lang], input=payload)
            predictions = [line.split() for line in raw.splitlines()]
            if list(map(len, predictions)) != list(map(len, words)):
                raise ValueError(f"{name}: mismatched sentence lengths")
            if kind == "f32":
                baseline = predictions
                continue
            counts = dict.fromkeys(
                ("sentences", "tokens", "pos", "relation", "entity", "head"), 0
            )
            for ref, test in zip(baseline, predictions, strict=True):
                counts["sentences"] += ref != test
                for a, b in zip(ref, test, strict=True):
                    if a == b:
                        continue
                    counts["tokens"] += 1
                    for label, x, y in zip(
                        ("pos", "relation", "entity", "head"),
                        a.split(b"/"),
                        b.split(b"/"),
                        strict=True,
                    ):
                        counts[label] += x != y
            report["changed"][name] = counts
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("lang", choices=("ar", "he", "grc", "la", "fa"))
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
