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


def excluded_contexts():
    excluded = set()
    for suite in ("contrasts", "validation", "second"):
        path = Path(__file__).with_name(f"georges_{suite}.tsv")
        for line in path.read_text(encoding="utf8").splitlines():
            excluded.add(normalize(clean((line.split("\t")[-1],))[0]))
    return excluded


def treebank(path):
    for block in path.read_text(encoding="utf8").split("\n\n"):
        fields = dict(
            line[2:].split(" = ", 1)
            for line in block.splitlines()
            if line.startswith("# ") and " = " in line
        )
        if "sent_id" in fields and "text" in fields:
            yield fields["sent_id"], fields["text"]


def challenge(sources, labels, excluded, *, keys=None):
    # The manifest selects an exact surface word in a specific passage.
    # Require unique whole words even if a shorter substring occurs first.
    remaining = set(line.split("\t")[0] for line in labels)
    texts = {}
    for source in sources:
        for ref, text in source:
            if ref in remaining:
                if ref in texts:
                    raise ValueError(f"Duplicate reference {ref}")
                texts[ref] = text
    data = []
    seen = set(excluded)
    for line in labels:
        ref, word, lemma, _, _ = line.split("\t")
        text = texts.get(ref, "")
        matches = list(re.finditer(r"\b" + re.escape(word) + r"\b", text))
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous target in {ref}")
        start = len(text[: matches[0].start()].encode())
        tags = (
            {pos for key, pos in keys if key == lemma} if keys is not None else {"VERB"}
        )
        if len(tags) != 1:
            raise ValueError(f"Unknown or ambiguous word class for {ref}")
        token = dict(
            start=start,
            end=start + len(word.encode()),
            text=word,
            lemma=lemma,
            pos=tags.pop(),
        )
        group = normalize(" ".join(clean(target(text, token))))
        if group in seen:
            raise ValueError(f"Overlapping context in {ref}")
        seen.add(group)
        data.append((ref, text, token))
    return data


def passages(root, archive, forms):
    rows, _ = load(root / "georges.npz")
    excluded = excluded_contexts()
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
            accepted = []
            for suffix in label.split("|"):
                candidates = {
                    rows[i]["id"]
                    for i in keys[token["lemma"], token["pos"]]
                    if rows[i]["id"].endswith(".tl" + suffix)
                }
                if len(candidates) != 1:
                    raise ValueError(f"Unknown or ambiguous label for {ref}")
                accepted.append(candidates.pop())
            expected = tuple(accepted)
            if len(expected) > 1:
                kind = "multiple"
        cases.append((ref, text, token, kind, expected))
    counts = defaultdict(Counter)
    details = []
    for ref, text, token, kind, expected in cases:
        response = predict({"text": text, "tokens": [token]})
        results = response["results"]
        actual = results[0]["id"] if results else None
        outcome = "abstained"
        if actual:
            outcome = "suggested"
            if expected:
                outcome = "correct" if actual in expected else "wrong"
        counts[kind][outcome] += 1
        details.append(
            dict(
                ref=ref,
                lemma=token["lemma"],
                expected=expected[0] if expected and len(expected) == 1 else expected,
                actual=actual,
                category=kind,
                outcome=outcome,
            )
        )
        if "rankings" in response:
            ranking = next(iter(response["rankings"]), None)
            failures = (
                ["unranked"]
                if ranking is None
                else [
                    key
                    for key in ("sufficient_gap", "consistent", "supported_frame")
                    if not ranking[key]
                ]
            )
            position = None
            if ranking and expected:
                position = next(
                    (i for i, rid in enumerate(ranking["ids"], 1) if rid in expected),
                    None,
                )
            details[-1].update(
                failed_checks=failures,
                expected_rank=position,
                first=ranking["ids"][0] if ranking else None,
                nearest=ranking["nearest"] if ranking else None,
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
    parser.add_argument(
        "--citation-mean",
        action="store_true",
        help="Reproduce the original citation mean",
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--proiel", type=Path, help="Evaluate the separate PROIEL sample"
    )
    suite.add_argument(
        "--challenge",
        type=Path,
        nargs="+",
        help="Add Perseus CoNLL-U paths for the separate verb challenge",
    )
    suite.add_argument(
        "--affection",
        action="store_true",
        help="Separate test of personal and nonpersonal objects",
    )
    args = parser.parse_args()
    rows, data = passages(args.root, args.archive, args.forms)
    labels = Path(__file__).with_suffix(".tsv").read_text(encoding="utf8").splitlines()
    original = (data, labels)
    if args.challenge or args.proiel or args.affection:
        excluded = excluded_contexts() | {r["group"] for r in rows}
        excluded.update(
            normalize(" ".join(clean(target(text, t)))) for _, text, t in data
        )
        suite_name = (
            "challenge" if args.challenge else "proiel" if args.proiel else "affection"
        )
        labels = (
            Path(__file__)
            .with_name(f"georges_{suite_name}.tsv")
            .read_text(encoding="utf8")
            .splitlines()
        )
        sources = (
            [treebank(args.proiel)]
            if args.proiel
            else [verses(args.archive), *map(treebank, args.challenge or [])]
        )
        data = challenge(sources, labels, excluded, keys=inventory(rows))
    predictor = load_predictor(
        args.root,
        args.root / "georges.npz",
        diagnostics=True,
        citation_mean=args.citation_mean,
    )
    report = evaluate(rows, data, labels, predictor)
    if args.reader_fixture:
        details = report["details"]
        if args.challenge or args.proiel or args.affection:
            # Keep positive controls from the original suite in the widget test.
            details = evaluate(rows, *original, predictor)["details"] + details
            data = original[0] + data
        definitions = {row["id"]: row["definition"] for row in rows}
        fixture = [
            dict(
                ref=ref,
                text=text,
                token=token,
                category=result["category"],
                matched=result["outcome"] == "correct",
                abstained=result["outcome"] == "abstained",
                definition=definitions.get(result["actual"]),
            )
            for (ref, text, token), result in zip(data, details, strict=True)
        ]
        args.reader_fixture.write_text(
            json.dumps(fixture, ensure_ascii=False), encoding="utf8"
        )
    print(json.dumps(report, indent=2))
