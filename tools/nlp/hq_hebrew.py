#!/usr/bin/env python3
"""Build unlabelled Hebrew he.raw and its source receipt on a remote worker.

Run python tools/nlp/hq_hebrew.py with requests installed. Inputs come from
one immutable CrispFolio Sources snapshot and are verified before projection.
"""

from collections import Counter, deque
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unicodedata
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


REVISION = "e5fb8b807f6e71cbb75c7d49a0fa269c519cb131"
REPOSITORY = "https://huggingface.co/datasets/cstr/crispfolio-sources"
BASE = f"{REPOSITORY}/resolve/{REVISION}/"
REGISTRY_HASH = "884587cf6785782e4ae83f8fd12eb07e2ffccdd66cde2df903f8e78ebf843def"
REGISTRY_URL = f"{BASE}audit/hq_hebrew_etext_{REGISTRY_HASH}.json"
DOMAIN = "hq-hebrew"

# Keep related commentaries in the same split. The Nahmanides commentary
# on Sefer Yetzirah is omitted because Nahmanides is already in dev.
SPLITS = {
    "train": (
        "guide-for-the-perplexed",
        112000,
        (
            "efodi-on-guide-for-the-perplexed",
            "crescas-on-guide-for-the-perplexed",
            "abarbanel-on-guide-for-the-perplexed",
            "shem-tov-on-guide-for-the-perplexed",
            "narboni-on-guide-for-the-perplexed",
        ),
    ),
    "dev": (
        "sefer-hamitzvot",
        14000,
        (
            "sefer-hamitzvot",
            "hasagot-haramban-on-sefer-hamitzvot",
        ),
    ),
    "test": (
        "sefer-yetzirah",
        14000,
        (
            "sefer-yetzirah-gra-version",
            "ra-avad-on-sefer-yetzirah",
            "rasag-on-sefer-yetzirah",
        ),
    ),
}
TERMINALS = frozenset(".!?؟۔…׃")
CLOSERS = frozenset('»”’")]}')
CLAUSE_BREAKS = frozenset(",;:־")


def download(session, url, expected_hash, size=None):
    response = session.get(url, timeout=(15, 120))
    response.raise_for_status()
    payload = response.content
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_hash or (size is not None and len(payload) != size):
        raise ValueError(
            f"{url}: unexpected bytes ({len(payload)} bytes, SHA-256 {digest})"
        )
    return json.loads(payload)


def public_domain(value):
    return str(value).strip().lower() in {"pd", "public domain", "public-domain"}


class SurfaceHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = []

    def handle_starttag(self, tag, attrs):
        classes = set((dict(attrs).get("class") or "").split())
        if tag in {"sup", "script", "style"} or classes.intersection(
            {
                "footnote",
                "footnote-marker",
                "endnote",
            }
        ):
            self.skip.append(tag)
        elif not self.skip and tag in {"br", "p", "div", "li", "hr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip and tag == self.skip[-1]:
            self.skip.pop()
        elif not self.skip and tag in {"p", "div", "li"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def text_leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for child in value:
            yield from text_leaves(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from text_leaves(child)
    elif value is not None:
        raise ValueError("Unexpected value in Sefaria's text tree")


def hebrew(char):
    return char.isalpha() and unicodedata.name(char, "").startswith("HEBREW ")


def tokenize(text):
    """Match native surface boundaries and preserve Hebrew pointing."""
    i = 0
    while i < len(text):
        start = i
        first = text[i]
        i += 1
        if first.isspace():
            continue
        while i < len(text):
            char = text[i]
            mark = unicodedata.category(char).startswith("M")
            if first.isalpha():
                keep = char.isalpha() or mark or char in "\u200c\u200d"
            elif first.isdecimal():
                keep = char.isdecimal() or (
                    char in ".,٫٬" and i + 1 < len(text) and text[i + 1].isdecimal()
                )
            else:
                keep = mark
            if not keep:
                break
            i += 1
        yield text[start:i]


def sentences(tokens):
    sentence = []
    pending = False
    for word in tokens:
        char = word[0]
        if pending and char not in TERMINALS and char not in CLOSERS:
            yield sentence
            sentence = []
            pending = False
        sentence.append(word)
        pending |= char in TERMINALS
    if sentence:
        yield sentence


def chunks(words):
    start = 0
    while len(words) - start > 48:
        stop = min(start + 48, len(words) - 4)
        boundary = next(
            (
                index
                for index in range(stop, start + 23, -1)
                if words[index - 1] in CLAUSE_BREAKS
            ),
            stop,
        )
        yield words[start:boundary]
        start = boundary
    if len(words) - start >= 4:
        yield words[start:]


def candidates(document):
    for leaf in text_leaves(document["text"]):
        parser = SurfaceHTML()
        parser.feed(leaf)
        parser.close()
        for line in unicodedata.normalize("NFC", "".join(parser.parts)).splitlines():
            if "\0" in line:
                continue
            for sentence in sentences(tokenize(line)):
                for words in chunks(sentence):
                    letters = [c for word in words for c in word if c.isalpha()]
                    if sum(hebrew(word[0]) for word in words) >= 3 and all(
                        map(hebrew, letters)
                    ):
                        yield words


def signature(words):
    return " ".join(
        text for word in words if (text := "".join(c for c in word if c.isalnum()))
    )


def collect(session, registry):
    works = {work["id"]: work for work in registry["works"]}
    by_split = {}
    metadata = {}
    author_splits = {}
    for split, (family, _, ids) in SPLITS.items():
        by_split[split] = {}
        for work_id in ids:
            work = works[work_id]
            source = work["source"]
            if not (
                work["language"] == "he"
                and work["variant"] == "he-json"
                and public_domain(source["license"])
                and source["lane"] == "cc0"
                and source["rights"]["pass"] is True
            ):
                raise ValueError(f"{work_id}: registry language or rights check failed")
            if author_splits.setdefault(work["author"], split) != split:
                raise ValueError(f"{work_id}: author appears in more than one split")
            url = BASE + quote(work["path"], safe="/")
            document = download(session, url, work["sha256"], work["bytes"])
            if document.get("language") not in (None, "he", "hebrew") or document.get(
                "actualLanguage"
            ) not in (None, "he"):
                raise ValueError(
                    f"{work_id}: language conflicts with the pinned Hebrew registry"
                )
            if document.get("license") and not public_domain(document["license"]):
                raise ValueError(
                    f"{work_id}: Sefaria export differs from the registry rights notice"
                )
            by_split[split][work_id] = deque(
                sorted(
                    candidates(document),
                    key=lambda words: hashlib.sha256(
                        " ".join(words).encode("utf-8")
                    ).digest(),
                )
            )
            metadata[work_id] = {
                **work,
                "url": url,
                "split": split,
                "family": family,
                "credit": f"{work['author_name']}, {work['title']}, via Sefaria and CrispFolio Sources",
            }
    return by_split, metadata


def sample(by_split):
    seen = set()
    rows = []
    counts = Counter()
    for split in ("test", "dev", "train"):
        works = by_split[split]
        target = SPLITS[split][1]
        active = deque(works)
        while active and counts[split] < target:
            work = active.popleft()
            queue = works[work]
            while queue:
                words = queue.popleft()
                key = signature(words)
                if key in seen:
                    continue
                seen.add(key)
                rows.append([split, DOMAIN, words, None])
                counts[work] += len(words)
                counts[split] += len(words)
                break
            if queue:
                active.append(work)
        if counts[split] < target:
            raise ValueError(
                f"{split}: found only {counts[split]} of {target} requested tokens"
            )
    return rows, counts


def write(path, lines):
    target = Path(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            output.writelines(lines)
            output.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def main():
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
        registry = download(session, REGISTRY_URL, REGISTRY_HASH)
        if (
            registry["schema"] != 1
            or registry["collection"] != "high-quality-hebrew-aramaic-etext"
        ):
            raise ValueError("Unexpected HQ Hebrew registry schema or collection")
        by_split, works = collect(session, registry)

    rows, counts = sample(by_split)
    for work_id, work in works.items():
        work["selected_tokens"] = counts[work_id]
    write("he.raw", (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    receipt = {
        "domain": DOMAIN,
        "repository": REPOSITORY,
        "revision": REVISION,
        "registry": {"url": REGISTRY_URL, "sha256": REGISTRY_HASH},
        "rights_registry": registry["registry_source"],
        "works": works,
        "tokens": {split: counts[split] for split in SPLITS},
        "rows": len(rows),
        "output_sha256": hashlib.sha256(Path("he.raw").read_bytes()).hexdigest(),
        "changes": "Select public-domain entries cataloged as Hebrew, project JSON text leaves, "
        "remove HTML and footnotes, preserve NFC pointing, split and tokenize surfaces, "
        "deduplicate across splits, and sample deterministically by work. "
        "Language classification is at work level. Embedded quotes can retain Aramaic.",
    }
    write("he.sources.json", [json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"])
    for split in SPLITS:
        print(DOMAIN, split, counts[split], "tokens")


if __name__ == "__main__":
    main()
