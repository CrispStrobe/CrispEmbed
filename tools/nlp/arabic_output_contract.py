"""Check written Arabic tokens and literal clitics on the same UTF-8 fixture."""

import argparse
import json
from pathlib import Path
import subprocess

TEXT = "📜 وكتب محمد بالقلم. فقرأ عمر الكتاب؟"
WORDS = ("📜", "وكتب", "محمد", "بالقلم", ".", "فقرأ", "عمر", "الكتاب", "؟")


def expected_spans():
    source = TEXT.encode()
    end = 0
    for word in WORDS:
        start = source.index(word.encode(), end)
        end = start + len(word.encode())
        yield start, end


def component_contract(document, *, utf16=False):
    """Return exact component spans in source bytes, including unsplit words."""
    assert document["text"] == TEXT
    tokens = document["tokens"]
    assert tuple(token["text"] for token in tokens) == WORDS
    source = TEXT.encode()
    components = []
    split_count = 0
    for token, (start, end) in zip(tokens, expected_spans(), strict=True):
        bounds = (start, end)
        if utf16:
            bounds = tuple(len(source[:offset].decode().encode("utf-16-le")) // 2 for offset in bounds)
        assert (token["start"], token["end"]) == bounds, token
        parts = token.get("segments", [])
        labels = token.get("segment_pos", [])
        literal = len(parts) > 1 and all(parts) and "".join(parts) == token["text"]
        if not literal:
            assert not labels, token
            components.append((start, end, token["pos"]))
            continue
        split_count += 1
        assert len(parts) == len(labels) and all(labels), token
        cursor = start
        for part, label in zip(parts, labels, strict=True):
            after = cursor + len(part.encode())
            assert source[cursor:after].decode() == part, token
            components.append((cursor, after, label))
            cursor = after
        assert cursor == end
    assert split_count, "the fixture must exercise a literal clitic split"
    return components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("standalone", "evaluator", "model"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python assertions")
    raw = subprocess.check_output([args.standalone, "--model", args.model, "--language", "ar", TEXT])
    document = json.loads(raw)
    actual = component_contract(document)
    result = subprocess.check_output([args.evaluator, args.model, "ar", "--component-spans"],
                                     input=(TEXT + "\n").encode()).decode()
    expected = [(int(start), int(end), label)
                for record in result.split() for start, end, label in [record.split(":", 2)]]
    assert actual == expected, (actual, expected)
    print(f"{len(WORDS)} written tokens and {len(actual)} literal component spans matched")


if __name__ == "__main__":
    main()
