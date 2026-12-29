"""Check released expanded POS on pointed and cantillated source words."""

import argparse
import json
from pathlib import Path
import subprocess

from eval_v3 import predict
from hebrew_biblical_source import get
from hebrew_broader_source import PIN
from hebrew_library_accents import BOOKS, forms
from report_refinement import check, digest, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sha = digest(args.model)
    check(read(args.manifest)["sha256"] == sha, "unexpected model")
    pin = read(PIN)
    folder = Path("macula")
    folder.mkdir(exist_ok=True)
    records = {}
    for part, book in BOOKS.items():
        rows = [
            row
            for name, spec in pin["files"].items()
            if spec["part"] == part
            for row in forms(get(pin, folder, name, spec))
        ]
        labels = [r["tags"] for r in rows]

        def payload(view):
            return "".join(" ".join(row[view]) + "\n" for row in rows).encode()

        reference = predict(args.binary, args.model, "he", payload("pointed"), labels)[
            0
        ]
        spans = (
            subprocess.check_output(
                [args.binary, args.model, "he", "--spans"], input=payload("accented")
            )
            .decode()
            .splitlines()
        )
        count = 0
        for line, row, guesses in zip(spans, rows, reference, strict=True):
            start = 0
            for span, word, tag in zip(
                line.split(), row["accented"], guesses, strict=True
            ):
                end = start + len(word.encode())
                check(
                    span == f"{start}:{end}:{tag}", f"{book}: accent or offset mismatch"
                )
                count += 1
                start = end + 1
        records[book] = count
        print(book, count, flush=True)
    result = dict(sha256=sha, source=pin["revision"], verified_accented_spans=records)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
