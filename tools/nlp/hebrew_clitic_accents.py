"""Verify component POS and UTF-8 byte alignment with source cantillation restored."""

import argparse
import json
from pathlib import Path
import subprocess

from eval_spans import parse_spans
from hebrew_biblical_source import get
from hebrew_broader_source import PIN
from hebrew_library_accents import ACCENTS, BOOKS, forms
from report_refinement import check, digest, read


def accent_boundaries(text):
    """Map each letter or point boundary past subsequent accent marks."""
    original = normalized = 0
    boundaries = {0: 0}
    for char in text:
        width = len(char.encode())
        original += width
        if not ACCENTS.fullmatch(char):
            normalized += width
        # A leading accent belongs to the first component.
        if normalized:
            boundaries[normalized] = original
    return boundaries


def verify(binary, model, pairs, mode):
    predictions = []
    for spelling in (0, 1):
        payload = "".join(pair[spelling] + "\n" for pair in pairs).encode()
        raw = subprocess.check_output([binary, model, "he", mode], input=payload)
        predictions.append(raw.decode().splitlines())
    count = 0
    for (pointed, accented), reference, actual in zip(pairs, *predictions, strict=True):
        check(ACCENTS.sub("", accented) == pointed, "wrong source projection")
        boundaries = accent_boundaries(accented)
        expected = {
            (boundaries[a], boundaries[b], t)
            for a, b, t in parse_spans(reference, pointed)
        }
        check(
            expected == parse_spans(actual, accented),
            f"{mode}: cantillation changed tag or literal span",
        )
        count += len(expected)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path("macula")
    folder.mkdir(exist_ok=True)
    pin = read(PIN)
    result = {}
    for part, book in BOOKS.items():
        rows = [
            row
            for name, spec in pin["files"].items()
            if spec["part"] == part
            for row in forms(get(pin, folder, name, spec))
        ]
        pairs = [(" ".join(row["pointed"]), " ".join(row["accented"])) for row in rows]
        result[book] = dict(
            words=verify(args.binary, args.model, pairs, "--spans"),
            components=verify(args.binary, args.model, pairs, "--component-spans"),
        )
        check(result[book]["components"] > result[book]["words"], "no splits exercised")
        print(book, result[book], flush=True)
    args.output.write_text(
        json.dumps(
            dict(sha256=digest(args.model), source=pin["revision"], books=result),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
