"""Reproduce the Clementine sample and score the shared request path."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from georges import clean, inventory, load, load_predictor, morphology
from latin_wsd import normalize, target


def verses(archive):
    """Only plain single-line verse bodies from the latVUC USFM export."""
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if not name.endswith("latVUC.usfm"):
                continue
            book = chapter = None
            for line in source.read(name).decode("utf-8-sig").splitlines():
                if line.startswith(r"\id "):
                    book = line.split()[1]
                elif line.startswith(r"\c "):
                    chapter = line.split()[1]
                elif book and chapter and line.startswith(r"\v "):
                    body = re.sub(r"\\f .*?\\f\*", "", line[3:]).strip()
                    number, _, text = body.partition(" ")
                    if number.isdigit() and "\\" not in text and 32 <= len(text) <= 165:
                        yield f"{book}.{chapter}.{number}", text


def sample(archive, forms_path, rows, excluded, size=6):
    forms, _ = morphology(forms_path)
    keys = inventory(rows)
    lookup = defaultdict(set)
    for key in keys:
        for word in forms[key]:
            lookup[word].add(key)
    groups = {r["group"] for r in rows} | set(excluded)
    pools = defaultdict(list)
    for ref, text in verses(archive):
        hits = [
            (m, key)
            for m in re.finditer(r"[^\W\d_]+", text)
            for key in lookup.get(normalize(m[0]), ())
        ]
        if len(hits) != 1:
            continue
        match, key = hits[0]
        start = len(text[: match.start()].encode())
        token = dict(
            start=start,
            end=start + len(match[0].encode()),
            text=match[0],
            lemma=key[0],
            pos=key[1],
        )
        ctx = clean(target(text, token))
        group = normalize(" ".join(ctx))
        if group in groups:
            continue
        groups.add(group)
        pools[key].append((ref, text, token))
    for key in sorted(keys):
        if len(pools[key]) < size:
            raise ValueError(f"Too few verses for {key}")
        yield from sorted(
            pools[key], key=lambda x: hashlib.sha256(x[0].encode()).digest()
        )[:size]


def passages(root, archive, forms):
    rows, _ = load(root / "georges.npz")
    excluded = set()
    for suite in ("contrasts", "validation", "second"):
        path = Path(__file__).with_name(f"georges_{suite}.tsv")
        for line in path.read_text(encoding="utf8").splitlines():
            excluded.add(normalize(clean((line.split("\t")[-1],))[0]))
    return rows, list(sample(archive, forms, rows, excluded))


def evaluate(rows, data, labels, predict):
    # Check every annotation and the complete sample before running inference.
    keys = inventory(rows)
    cases = []
    for (ref, text, token), line in zip(data, labels, strict=True):
        reference, word, lemma, digest, label = line.split("\t")
        if (reference, word, lemma, digest) != (
            ref,
            token["text"],
            token["lemma"],
            hashlib.sha256(text.encode()).hexdigest(),
        ):
            raise ValueError(f"Sample changed at {ref}")
        kind = label if label in {"ambiguous", "missing", "mismatch"} else "scored"
        expected = None
        if kind == "scored":
            candidates = {
                rows[i]["id"]
                for i in keys[token["lemma"], token["pos"]]
                if rows[i]["id"].endswith(".tl" + label)
            }
            if len(candidates) != 1:
                raise ValueError(f"Unknown or ambiguous label for {ref}")
            expected = candidates.pop()
        cases.append((ref, text, token, kind, expected))
    counts = defaultdict(Counter)
    details = []
    for ref, text, token, kind, expected in cases:
        results = predict({"text": text, "tokens": [token]})["results"]
        actual = results[0]["id"] if results else None
        outcome = "abstained"
        if actual:
            outcome = "suggested"
            if expected:
                outcome = "correct" if actual == expected else "wrong"
        counts[kind][outcome] += 1
        details.append(
            dict(
                ref=ref,
                lemma=token["lemma"],
                expected=expected,
                actual=actual,
                category=kind,
                outcome=outcome,
            )
        )
    return dict(counts=counts, details=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("forms", type=Path)
    parser.add_argument(
        "--reader-fixture", type=Path, help="Write local JSON for Folio widget tests"
    )
    args = parser.parse_args()
    rows, data = passages(args.root, args.archive, args.forms)
    labels = Path(__file__).with_suffix(".tsv").read_text(encoding="utf8").splitlines()
    predictor = load_predictor(args.root, args.root / "georges.npz")
    report = evaluate(rows, data, labels, predictor)
    if args.reader_fixture:
        fixture = [
            dict(
                ref=ref,
                text=text,
                token=token,
                category=result["category"],
                matched=result["outcome"] == "correct",
            )
            for (ref, text, token), result in zip(data, report["details"], strict=True)
        ]
        args.reader_fixture.write_text(
            json.dumps(fixture, ensure_ascii=False), encoding="utf8"
        )
    print(json.dumps(report, indent=2))
