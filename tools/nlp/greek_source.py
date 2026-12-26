#!/usr/bin/env python3
"""Build grc.raw and its source receipt in the current directory.

Run on the remote preparation worker with Python 3 and requests:
    python tools/nlp/greek_source.py

Output rows are [split, domain, tokens, upos]. The receipt records the source
URLs, licenses, edition names, downloaded digests, and selection counts.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


RAW_GITHUB = "https://raw.githubusercontent.com"
PLATO = "johnhboyer-sys/plato-reader/2042e5abe12b1db32bdecd5747a51032e20e5dd3"
ARISTOTLE = "johnhboyer-sys/aristotle-reader/26b79d692332d3d4e3f96047439921c2372f5390"
MACULA = "Clear-Bible/macula-greek/8423afe47b9e8f24b7772e808af45c7159a6fe7e"
SBLGNT = "LogosBible/SBLGNT/736fdc76158950c3d04b949b7e013ca14305145a"

SOURCES = {
    "plato": {
        "credit": "Plato, Platonis Opera, ed. John Burnet. Digital files by John H. Boyer's Plato Reader.",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
        "notice": f"{RAW_GITHUB}/{PLATO}/corpus/greek/README.md",
    },
    "aristotle": {
        "credit": "Aristotle and the Aristotelian corpus. Digital files by John H. Boyer's Aristotle Reader.",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
        "notice": f"{RAW_GITHUB}/{ARISTOTLE}/corpus/greek/README.md",
    },
    "sblgnt": {
        "credit": [
            "MACULA Greek Linguistic Datasets, available at https://github.com/Clear-Bible/macula-greek/.",
            "MACULA Greek Linguistic Datasets © 2022–2024 by Biblica, Inc.",
            "The Greek New Testament: SBL Edition, edited by Michael W. Holmes. "
            "Copyright 2010 Society of Biblical Literature and Logos Bible Software.",
        ],
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "notice": f"{RAW_GITHUB}/{MACULA}/LICENSE.md",
        "text_notice": f"{RAW_GITHUB}/{SBLGNT}/LICENSE",
    },
}

# Source editions here are dated 1928 or earlier. The two Analytics exports
# carry the same later edition and are outside this allowlist.
PHILOSOPHY = {
    "plato": (
        PLATO,
        {
            "train": {
                "Republic": "Burnet, Platonis Opera vol. 4 (OCT, 1902)",
                "Laws": "Burnet, Platonis Opera vol. 5 (OCT, 1907)",
                "Timaeus": "Burnet, Platonis Opera vol. 4 (OCT, 1902)",
                "Gorgias": "Burnet, Platonis Opera vol. 3 (OCT, 1903)",
            },
            "dev": {
                "Phaedo": "Burnet, Platonis Opera vol. 1 (OCT, 1900)",
                "Euthyphro": "Burnet, Platonis Opera vol. 1 (OCT, 1900)",
            },
            "test": {
                "Symposium": "Burnet, Platonis Opera vol. 2 (OCT, 1901)",
                "Apology": "Burnet, Platonis Opera vol. 1 (OCT, 1900)",
            },
        },
    ),
    "aristotle": (
        ARISTOTLE,
        {
            "train": {
                "EN": "Bywater, Aristotelis Ethica Nicomachea (OCT, 1894)",
                "Prob": "I. Bekker, Aristotelis Opera (Berlin, 1831)",
                "Mech": "I. Bekker, Aristotelis Opera (Berlin, 1831)",
                "Mete": "Fobes, Aristotelis Meteorologicorum libri quattuor (Cambridge, Mass., 1919)",
            },
            "dev": {
                "AthPol": "H. Oppermann, Aristotelis Ἀθηναίων πολιτεία (Teubner, Leipzig 1928)",
                "Col": "I. Bekker, Aristotelis Opera (Berlin, 1831)",
            },
            "test": {
                "Mirab": "I. Bekker, Aristotelis Opera (Berlin, 1831)",
                "IA": "Jaeger, Aristotelis De animalium incessu (Teubner, 1913)",
                "Phgn": "I. Bekker, Aristotelis Opera (Berlin, 1831)",
                "MA": "Jaeger, Aristotelis De animalium motione (Teubner, 1913)",
            },
        },
    ),
}
NT_BOOKS = (
    "MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP COL 1TH 2TH "
    "1TI 2TI TIT PHM HEB JAS 1PE 2PE 1JN 2JN 3JN JUD REV"
).split()
NT_DEV = {"LUK", "EPH", "PHP"}
NT_TEST = {"JHN", "JAS"}
TARGETS = {
    "plato": {"train": 56000, "dev": 7000, "test": 7000},
    "aristotle": {"train": 56000, "dev": 7000, "test": 7000},
    "sblgnt": {"train": 80000, "dev": 10000, "test": 10000},
}

SPEAKER = re.compile(r"\{[^{}]*\}")
HYPHENATED_LINE = re.compile(r"([^\W\d_])[-‐][ \t]*\n[ \t]*(?=[^\W\d_])")
TERMINALS = frozenset(".;!?…")
CLOSERS = frozenset('»”’")]}')
CLAUSE_BREAKS = frozenset(",·:")
MACULA_POS = {
    "adj": "ADJ",
    "adjective": "ADJ",
    "adv": "ADV",
    "adverb": "ADV",
    "art": "DET",
    "det": "DET",
    "determiner": "DET",
    "intj": "INTJ",
    "interjection": "INTJ",
    "num": "NUM",
    "numeral": "NUM",
    "part": "PART",
    "particle": "PART",
    "prep": "ADP",
    "preposition": "ADP",
    "pron": "PRON",
    "pronoun": "PRON",
    "verb": "VERB",
}
COORDINATORS = {"καί", "δέ", "ἀλλά", "τε", "ἤ", "οὔτε", "μήτε", "οὐδέ", "μηδέ"}
SUBORDINATORS = {
    "ὅτι",
    "ἵνα",
    "ὅπως",
    "εἰ",
    "ἐάν",
    "ἐπεί",
    "ἐπειδή",
    "ὅτε",
    "ὅταν",
    "καθώς",
    "ἕως",
    "ἐπάν",
    "μήπως",
    "εἴπερ",
}


def fetch(session, url):
    response = session.get(url, timeout=(15, 120))
    response.raise_for_status()
    payload = response.content
    return payload.decode("utf-8-sig"), {
        "url": url,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def is_greek(char):
    return char.isalpha() and unicodedata.name(char, "").startswith("GREEK ")


def tokenize(text):
    """Match the native tokenizer's alphabetic runs and separate punctuation."""
    text = unicodedata.normalize("NFC", text)
    index = 0
    while index < len(text):
        start = index
        char = text[index]
        index += 1
        if char.isspace():
            continue
        if char.isalpha():
            while index < len(text) and (
                text[index].isalpha()
                or unicodedata.category(text[index]).startswith("M")
            ):
                index += 1
        else:
            while index < len(text) and unicodedata.category(text[index]).startswith(
                "M"
            ):
                index += 1
        yield text[start:index]


def sentence_chunks(tokens):
    """Use native sentence breaks, then split long sentences at clause marks."""
    pending = False
    sentence = []
    for token, label in tokens:
        if pending and token not in TERMINALS and token not in CLOSERS:
            yield from bounded_chunks(sentence)
            sentence = []
            pending = False
        sentence.append((token, label))
        pending |= token in TERMINALS
    yield from bounded_chunks(sentence)


def bounded_chunks(sentence):
    start = 0
    while len(sentence) - start > 48:
        stop = min(start + 48, len(sentence) - 4)
        boundary = next(
            (
                index
                for index in range(stop, start + 23, -1)
                if sentence[index - 1][0] in CLAUSE_BREAKS
            ),
            stop,
        )
        yield sentence[start:boundary]
        start = boundary
    if len(sentence) - start >= 4:
        yield sentence[start:]


def philosophy_chunks(text, work, expected_edition):
    lines = text.splitlines()
    if lines[:2] != [f"# work: {work}", f"# edition: {expected_edition}"]:
        raise ValueError(f"{work}: pinned work or edition header changed")
    columns = lines[2].removeprefix("# columns: ").split("\t")
    if columns[-2:] != ["n", "text"]:
        raise ValueError(f"{work}: unexpected corpus columns {columns}")
    paragraphs = []
    for line in lines[3:]:
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t", len(columns) - 1)
        if len(fields) != len(columns):
            raise ValueError(f"{work}: invalid TSV row at {fields[0]}")
        number, surface = fields[-2:]
        if number.endswith("t"):
            continue
        surface = SPEAKER.sub(" ", surface).replace("|", " ").strip()
        if surface:
            paragraphs.append(surface)
    joined = HYPHENATED_LINE.sub(r"\1", "\n".join(paragraphs))
    tokens = ((token, None) for token in tokenize(joined))
    for chunk in sentence_chunks(tokens):
        # Exclude non-Greek alphabetic text and fragments with no Greek words.
        words = [token for token, _ in chunk]
        letters = [char for token in words for char in token if char.isalpha()]
        if letters and all(is_greek(char) for char in letters):
            yield words, None


def macula_upos(word):
    category = word["class"].strip().lower()
    kind = word["type"].strip().lower()
    if category == "noun":
        return "PROPN" if kind == "proper" else "NOUN"
    if category == "conj":
        lemma = unicodedata.normalize("NFC", word["lemma"].strip().lower())
        if kind in {"coordinating", "coordinate"} or lemma in COORDINATORS:
            return "CCONJ"
        if kind in {"subordinating", "subordinate"} or lemma in SUBORDINATORS:
            return "SCONJ"
        return None
    return MACULA_POS.get(category)


def macula_book_tokens(tsv):
    columns = {"xml:id", "ref", "text", "after", "class", "type", "lemma"}
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not columns.issubset(reader.fieldnames or []):
        raise ValueError("Unexpected MACULA SBLGNT columns")
    books = defaultdict(list)
    seen = set()
    for word in reader:
        # Project only the licensed text and morphology columns. `after`
        # carries punctuation, including at the end of verses and sentences.
        book = word["ref"].partition(" ")[0]
        if book not in NT_BOOKS:
            raise ValueError(f"Unexpected MACULA SBLGNT book identifier {book!r}")
        if word["xml:id"] in seen:
            continue
        seen.add(word["xml:id"])
        pieces = list(tokenize(word["text"]))
        lexical_count = sum(piece[0].isalpha() for piece in pieces)
        upos = macula_upos(word) if lexical_count == 1 else None
        for piece in pieces:
            books[book].append((piece, upos if piece[0].isalpha() else "PUNCT"))
        books[book].extend((piece, "PUNCT") for piece in tokenize(word["after"]))
    if set(books) != set(NT_BOOKS):
        raise ValueError("MACULA SBLGNT is missing one or more books")
    return books


def select_rows(candidates, all_training=False):
    selected = []
    counts = defaultdict(int)
    seen = set()
    for split in ("test", "dev", "train"):
        for domain, targets in TARGETS.items():
            items = candidates[split, domain]

            # Sample throughout each source with a reproducible ordering.
            def order(item):
                group, words, _ = item
                key = " ".join((domain, group, *words))
                return hashlib.sha256(key.encode("utf-8")).digest()

            for group, words, upos in sorted(items, key=order):
                content = tuple(words)
                if content in seen:
                    continue
                count = sum(is_greek(word[0]) for word in words)
                if not count:
                    continue
                seen.add(content)
                counts[split, domain] += count
                counts[split, domain, group] += count
                selected.append([split, domain, words, upos])
                if counts[split, domain] >= targets[split] and not (
                    all_training and split == "train"
                ):
                    break
            if counts[split, domain] < targets[split] * 0.9:
                raise ValueError(
                    f"{split} {domain}: only {counts[split, domain]} Greek words"
                )
    return selected, counts


def write_output(path, render):
    with NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            render(output)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-training",
        action="store_true",
        help="Lift caps only for the existing training works.",
    )
    args = parser.parse_args()
    sources = defaultdict(dict)
    candidates = defaultdict(list)
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=1,
                    status_forcelist=(429, 500, 502, 503, 504),
                )
            ),
        )
        for domain, (repository, splits) in PHILOSOPHY.items():
            for split, works in splits.items():
                for work, edition in works.items():
                    url = f"{RAW_GITHUB}/{repository}/corpus/greek/{work}.tsv"
                    text, source = fetch(session, url)
                    sources[domain][work] = {
                        **source,
                        "split": split,
                        "edition": edition,
                    }
                    candidates[split, domain].extend(
                        (work, words, upos)
                        for words, upos in philosophy_chunks(text, work, edition)
                    )

        url = f"{RAW_GITHUB}/{MACULA}/SBLGNT/tsv/macula-greek-SBLGNT.tsv"
        tsv, macula_source = fetch(session, url)
        for book, tokens in macula_book_tokens(tsv).items():
            split = "dev" if book in NT_DEV else "test" if book in NT_TEST else "train"
            sources["sblgnt"][book] = {"split": split}
            for chunk in sentence_chunks(tokens):
                words, upos = map(list, zip(*chunk))
                candidates[split, "sblgnt"].append((book, words, upos))

    rows, counts = select_rows(candidates, args.all_training)
    for domain, groups in sources.items():
        for group, source in groups.items():
            source["selected_greek_words"] = counts[source["split"], domain, group]

    def render_raw(output):
        for row in rows:
            output.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    raw_path = Path("grc.raw")
    write_output(raw_path, render_raw)
    receipt = {
        "output_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "rows": len(rows),
        "sources": {
            domain: {**notice, "groups": sources[domain]}
            for domain, notice in SOURCES.items()
        },
        "macula_download": macula_source,
        "changes": "Greek-only surface extraction, NFC and punctuation tokenization, "
        "line dehyphenation for philosophy, MACULA POS projection to UD, "
        "whole-work/book splits, exact row deduplication and deterministic sampling.",
    }

    if args.all_training:
        receipt["all_training"] = True

    def render_receipt(output):
        json.dump(receipt, output, ensure_ascii=False, indent=2)
        output.write("\n")

    write_output(Path("grc.raw.receipt.json"), render_receipt)
    for domain in TARGETS:
        totals = ", ".join(
            f"{split}={counts[split, domain]}" for split in TARGETS[domain]
        )
        print(f"{domain}: {totals} Greek words")


if __name__ == "__main__":
    main()
