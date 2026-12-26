"""Prepare unlabelled Persian surfaces on Colab. Run from a fresh data directory.

Restore fa.inputs in the working directory for offline replay after Tatoeba's
weekly refresh. Each input must match the pinned SHA-256 before processing.
fa.credits.jsonl follows fa.raw in row order, including original source line,
contributor, and UTF-8 token spans relative to the original text field.
"""

import bz2
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata


REV = "2bde52b4c2cfd7056cf4ed07c48969647df79744"
EBIBLE = f"https://raw.githubusercontent.com/BibleNLP/ebible/{REV}/"
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/pes/"
BIBLE = "corpus/pes-pesOPV.txt"
REFS = "metadata/vref.txt"
DETAILS = "pes_sentences_detailed.tsv.bz2"
BASE = "pes_sentences_base.tsv.bz2"
LINKS = "pes-pes_links.tsv.bz2"
ENGLISH = "pes-eng_links.tsv.bz2"
BLOBS = {
    BIBLE: "c37eba77fe6a9d88db1792b16d1523ba105c702e",
    REFS: "93eeaf7efa57b877a3ed2be5de3fa595a99e069f",
}
# HTTP entity tags for the 2026-12-26 export. Pin the compressed inputs.
EXPORT = {
    DETAILS: "6b2f6087-ab400",
    BASE: "6b2f665f-3015a",
    LINKS: "6b2f646b-3d2",
    ENGLISH: "6b2f648d-d170",
}
SHA256 = {
    BIBLE: "6e3cfa649c93211948c6212b505f51792782d73b7eafee48f1576bef6bebd652",
    REFS: "a7575f550dd2260cf707f98c909a551f5b1ef9c0b52e1e3ccce96df1f2dba845",
    DETAILS: "b00b0ece608da03b30cf1e0a9bf88d9d3c03256c4c9e068c0335cf0578c5dd90",
    BASE: "66072ac034677fee1f2b0b3f2c9c3e2a39b5f666e66821e9c8fbe118012a6f2d",
    LINKS: "2b2f6c3bff941fb4ffb6187c03e8c653e2d2d6a3c8ae09469ec0437775ac512c",
    ENGLISH: "7670879bec1bea939054c48cf0f261322b456c9909aa92f3b9bcd410cbcffb64",
}
TERMS = {
    "tatoeba": {
        "credit": "Tatoeba contributors (individual names and sentence IDs in fa.credits.jsonl)",
        "source": "https://tatoeba.org/en/downloads",
        "sentence": "https://tatoeba.org/en/sentences/show/{id}",
        "license": "CC BY 2.0 FR",
        "terms": "https://creativecommons.org/licenses/by/2.0/fr/",
    },
    "pesOPV": {
        "credit": "The Old Persian Version of the Holy Bible, eBible.org via BibleNLP/ebible",
        "source": f"https://github.com/BibleNLP/ebible/tree/{REV}",
        "license": "Public domain",
        "terms": "https://ebible.org/pesOPV/copyright.htm",
    },
}


def fetch():
    cache = Path("fa.inputs")
    cache.mkdir(exist_ok=True)
    receipt = Path("fa.sources.json")
    files, lines = {}, {}
    for name in [*BLOBS, *EXPORT]:
        url = (EBIBLE if name in BLOBS else TATOEBA) + name
        revision = BLOBS.get(name) or EXPORT[name]
        path = cache / Path(name).name
        cached = path.is_file()
        if cached:
            data = path.read_bytes()
        else:
            import requests

            response = requests.get(url, timeout=90)
            response.raise_for_status()
            data = response.content
        digest = hashlib.sha256(data).hexdigest()
        if digest != SHA256[name]:
            raise ValueError(
                f"{name}: SHA-256 mismatch. Restore the archived input at {path}"
            )
        if name in BLOBS:
            header = f"blob {len(data)}\0".encode()
            if hashlib.sha1(header + data).hexdigest() != BLOBS[name]:
                raise ValueError(f"{name}: wrong Git blob")
        files[name] = {"url": url, "sha256": digest, "revision": revision}
        if not cached:
            path.write_bytes(data)
        if name in EXPORT:
            data = bz2.decompress(data)
        lines[name] = data.decode("utf-8-sig").splitlines()
    info = {
        "files": files,
        "domains": TERMS,
        "changes": "Sentence splitting, surface tokenization, filtering, deduplication and sampling",
    }
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    return lines


def arabic(c):
    return any(
        lo <= ord(c) <= hi
        for lo, hi in (
            (0x600, 0x6FF),
            (0x750, 0x77F),
            (0x870, 0x8FF),
            (0xFB50, 0xFDFF),
            (0xFE70, 0xFEFC),
        )
    )


def sentences(text):
    """Match the Persian branch in src/nlp/tokenizer.cpp without normalizing surfaces."""
    words, spans = [], []
    i = offset = 0
    pending = False
    while i < len(text):
        start = i
        c = text[i]
        i += 1
        if c.isspace():
            offset += len(c.encode())
            continue
        terminal = c in ".!?؟۔…"
        if pending and not terminal and c not in '»”’")]}':
            yield words, spans
            words, spans, pending = [], [], False
        pending |= terminal
        while i < len(text):
            d = text[i]
            mark = unicodedata.category(d).startswith("M")
            if c.isalpha():
                keep = (
                    mark
                    or d in "\u200c\u200d"
                    or (d.isalpha() and arabic(d) == arabic(c))
                )
            elif c.isdecimal():
                keep = d.isdecimal() or (
                    d in ".,٫٬" and i + 1 < len(text) and text[i + 1].isdecimal()
                )
            else:
                keep = mark
            if not keep:
                break
            i += 1
        words.append(text[start:i])
        end = offset + len(words[-1].encode())
        spans.append((offset, end))
        offset = end
    if words:
        yield words, spans


def dialogue(data):
    # Union translations with a common base, English link, or direct Persian link.
    parents = {}

    def root(x):
        while x != parents.setdefault(x, x):
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for file in (BASE, LINKS, ENGLISH):
        for row in data[file]:
            a, b = row.split("\t")
            if b.isdecimal() and int(b):
                x, y = root(a), root(b)
                parents[max(x, y)] = min(x, y)
    for line, row in enumerate(data[DETAILS], 1):
        sid, lang, text, author, _, _ = row.split("\t")
        if lang == "pes" and author not in ("", r"\N"):
            yield root(sid), sid, line, author, text


def prose(data):
    # Keep parallel historical narratives, Synoptics, and related epistles together.
    groups = (
        "1SA 2SA 1KI 2KI 1CH 2CH ISA",
        "MAT MRK LUK",
        "EPH COL",
        "2PE JUD",
        "EZR NEH",
    )
    family = {book: group for group in groups for book in group.split()}
    for line, (ref, text) in enumerate(zip(data[REFS], data[BIBLE], strict=True), 1):
        book = ref.split()[0]
        if text.strip() and "<" not in text and ">" not in text:
            yield family.get(book, book), ref, line, None, text


def rank(value):
    return hashlib.sha256(value.encode()).digest()


def main():
    data = fetch()
    seen = set()
    counts = Counter()
    with (
        open("fa.raw", "w", encoding="utf-8") as raw,
        open("fa.credits.jsonl", "w", encoding="utf-8") as credits,
    ):
        for domain, rows, limit in (
            ("tatoeba", dialogue(data), 120000),
            ("pesOPV", prose(data), 180000),
        ):
            for group, ref, line, author, text in sorted(
                rows, key=lambda row: rank(row[1])
            ):
                if counts.total() >= limit:
                    break
                if domain == "pesOPV":
                    # Whole books, with roughly one tenth of verses in each holdout.
                    split = (
                        "dev"
                        if group in {"EXO", "ACT", "RUT", "JAS"}
                        else "test"
                        if group in {"GEN", "JHN", "PHM", "EST"}
                        else "train"
                    )
                else:
                    bucket = int.from_bytes(rank(group)[:4], "big") % 10
                    split = "dev" if bucket == 0 else "test" if bucket == 1 else "train"
                for words, spans in sentences(text):
                    if (
                        not 4 <= len(words) <= 48
                        or sum(arabic(w[0]) and w[0].isalpha() for w in words) < 3
                    ):
                        continue
                    key = (
                        "".join(
                            c
                            for c in unicodedata.normalize("NFC", "".join(words))
                            if c.isalnum()
                        )
                        .replace("ي", "ی")
                        .replace("ك", "ک")
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    counts[domain, split] += len(words)
                    credit = dict(
                        domain=domain,
                        id=ref,
                        line=line,
                        author=author,
                        spans=spans,
                        split=split,
                    )
                    print(json.dumps(credit, ensure_ascii=False), file=credits)
                    print(
                        json.dumps([split, domain, words, None], ensure_ascii=False),
                        file=raw,
                    )
    for domain in TERMS:
        for split in ("train", "dev", "test"):
            if not counts[domain, split]:
                raise ValueError(f"empty {domain} {split}")
            print(domain, split, counts[domain, split], "tokens")


if __name__ == "__main__":
    main()
