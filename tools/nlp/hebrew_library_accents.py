"""Measure the effect of source cantillation and Unicode order on Hebrew POS."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import re
import subprocess
import unicodedata

from eval_v3 import predict
from hebrew_biblical_source import ID, get, verses
from hebrew_broader_source import PIN
from paired_pos import compare
from report_refinement import V3, check, digest, read

ACCENTS = re.compile("[\u0591-\u05af]")
BOOKS = {"dev": "ruth", "test": "jonah", "esther": "esther"}


def forms(root):
    source = {}
    nodes = sorted(root.iter("w"), key=lambda node: node.attrib[ID])
    for key, group in groupby(nodes, key=lambda node: node.attrib["ref"]):
        original = "".join(n.attrib["unicode"] for n in group)
        # Match the trained alphabet and add only the biblical accents.
        text = "".join(re.findall("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u05d0-\u05ea]", original))
        source.setdefault(key.split("!")[0], []).append(text)
    for verse, bare, pointed, tags in verses(root):
        accented = source[verse]
        check([ACCENTS.sub("", w) for w in accented] == pointed, "accent projection mismatch")
        yield dict(bare=bare, pointed=pointed, accented=accented, tags=tags,
                   nfc=[unicodedata.normalize("NFC", w) for w in pointed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path("macula")
    folder.mkdir(exist_ok=True)
    pin = read(PIN)
    report = read(V3.parent / "hebrew-library/hebrew-library.json")
    expected = report["training"]["291229"]["selected_precision"]["sha256"]
    check(digest(args.model) == expected, "wrong release")
    results = dict(sha256=expected, source=pin["revision"],
                   unicode=unicodedata.unidata_version, books={})
    for part, book in BOOKS.items():
        rows = [row for name, spec in pin["files"].items() if spec["part"] == part
                for row in forms(get(pin, folder, name, spec))]
        labels = [r["tags"] for r in rows]
        guesses, changed = {}, {}
        for spelling in ("accented", "pointed", "bare", "nfc"):
            payload = "".join(" ".join(row[spelling]) + "\n" for row in rows)
            changed[spelling] = sum(a != b for row in rows for a, b in
                                    zip(row["pointed"], row[spelling], strict=True))
            guesses[spelling] = predict(args.previous, args.model, "he", payload.encode(), labels)[0]
            if spelling == "accented":
                guesses["updated"] = predict(args.binary, args.model, "he", payload.encode(), labels)[0]
                spans = subprocess.check_output(
                    [args.binary, args.model, "he", "--spans"], input=payload.encode()).decode().splitlines()
        check(guesses["updated"] == guesses["pointed"], "accented prediction drift")
        positions = 0
        for line, row, predictions in zip(spans, rows, guesses["updated"], strict=True):
            offset = 0
            for word, tag, span in zip(row["accented"], predictions, line.split(), strict=True):
                end = offset + len(word.encode())
                check(span == f"{offset}:{end}:{tag}", "tokenizer changed span or tag")
                positions += 1
                offset = end + 1
        scores = {k: compare(labels, guesses["accented"], v) for k, v in guesses.items()}
        for view in ("bare", "pointed"):
            if book == "ruth":
                ref = read(V3.parent / "hebrew-library/hebrew-library-precision.json")
                hits = ref["291229"][view]["release_correct"]
            else:
                hits = report["biblical"][book + "-" + view]["291229"]["candidate_correct"]
            check(scores[view]["candidate_correct"] == hits, "release control changed")
        results["books"][book] = dict(changed_from_pointed=changed, verified_spans=positions, scores=scores)
        print(book, {k: (s["candidate_correct"], s["tokens"]) for k, s in scores.items()},
              changed, flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
