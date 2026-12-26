#!/usr/bin/env python3
"""Build a Latin teacher input as [split, domain, surface_tokens, null] JSONL.

Run from any directory. The default destination is ./la.raw, with an adjacent
provenance receipt. The source manifest lists exact CLTK blobs and records the
editions and contributors credited by The Latin Library.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html import unescape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import unicodedata
from urllib.error import URLError
from urllib.request import urlopen


MANIFEST = Path(__file__).with_name("latin_sources.json")
MAX_TOKENS = 48
TERMINAL = frozenset(".!?…")
CLOSING = frozenset('»”’")]}')
CLAUSE_END = frozenset(";:,")
SPLIT_ORDER = {"test": 0, "dev": 1, "train": 2}
REFERENCE = re.compile(r"[\[(]\s*(?:\d+(?:[.:,-]\d+)*|[IVXLCDM]+)\s*[\])]")
BOILERPLATE = re.compile(
    r"(?im)^\s*(?:the latin library|the classics page|christian latin|"
    r"medieval latin|latin literature)\s*$|^[ \t]*(?:return to|back to|copyright|"
    r"text (?:provided|submitted|scanned|posted) by)\b[^\n]*$"
)


def download(url, blob_id):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    git_object = f"blob {len(data)}\0".encode("ascii") + data
    if hashlib.sha1(git_object).hexdigest() != blob_id:
        raise ValueError(f"Git blob mismatch for {url}")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    return text, hashlib.sha256(data).hexdigest()


def surface_tokens(text):
    """Match the native Latin tokenizer's letter, mark and number runs."""
    i = 0
    while i < len(text):
        char = text[i]
        start = i
        i += 1
        if char.isspace():
            continue
        if char.isalpha():
            while i < len(text) and (
                text[i].isalpha()
                or text[i] in "\u200c\u200d"
                or unicodedata.category(text[i]).startswith("M")
            ):
                i += 1
        elif char.isdecimal():
            while i < len(text):
                if text[i].isdecimal():
                    i += 1
                elif text[i] in ".," and i + 1 < len(text) and text[i + 1].isdecimal():
                    i += 1
                else:
                    break
        else:
            while i < len(text) and unicodedata.category(text[i]).startswith("M"):
                i += 1
        yield text[start:i]


def sentence_tokens(text):
    text = unicodedata.normalize("NFC", unescape(text))
    text = BOILERPLATE.sub("", text)
    text = REFERENCE.sub(" ", text)
    # The crawler flattens some pages. Catch their standard navigation footer.
    text = re.split(r"(?i)\bthe latin library\b", text, maxsplit=1)
    text = text[1] if len(text) == 2 and not text[0].strip() else text[0]
    tokens = []
    pending = False
    for token in surface_tokens(text):
        if pending and token not in TERMINAL and token not in CLOSING:
            yield tokens
            tokens = []
            pending = False
        tokens.append(token)
        pending |= token in TERMINAL
    if tokens:
        yield tokens


def passages(text):
    for tokens in sentence_tokens(text):
        if any(
            c.isalpha() and "LATIN" not in unicodedata.name(c, "")
            for t in tokens
            for c in t
        ):
            continue
        if any(
            c in "<>\ufffd" or unicodedata.category(c) == "Cc"
            for t in tokens
            for c in t
        ):
            continue
        while len(tokens) > MAX_TOKENS:
            # Keep long periods only when they can be divided at a clause mark.
            boundary = next(
                (i for i in range(MAX_TOKENS, 11, -1) if tokens[i - 1] in CLAUSE_END),
                None,
            )
            if boundary is None:
                tokens = []
                break
            yield tokens[:boundary]
            tokens = tokens[boundary:]
        if len(tokens) >= 4:
            yield tokens


def dedup_key(tokens):
    letters = [
        "".join(
            c for c in unicodedata.normalize("NFD", token.casefold()) if c.isalpha()
        )
        for token in tokens
        if token[0].isalpha()
    ]
    return " ".join(letters).translate(
        str.maketrans({"v": "u", "j": "i", "æ": "ae", "œ": "oe"})
    )


def write_data(manifest, output):
    groups = sorted(manifest["groups"], key=lambda group: SPLIT_ORDER[group["split"]])
    assignments = {}
    files = {}
    for group in groups:
        author, split = group["author"], group["split"]
        if assignments.setdefault(author, split) != split:
            raise ValueError(f"Author assigned to multiple splits: {author}")
        for path, blob_id in group["files"].items():
            if path in files:
                raise ValueError(f"Source file listed twice: {path}")
            files[path] = blob_id

    origin = manifest["repository"].replace(
        "https://github.com/", "https://raw.githubusercontent.com/"
    )
    base = f"{origin}/{manifest['revision']}"
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloads = {
            path: pool.submit(download, f"{base}/{path}", blob_id)
            for path, blob_id in files.items()
        }

    seen = set()
    counts = Counter()
    sources = []
    rows = 0
    for group in groups:
        split, domain = group["split"], group["domain"]
        remaining = group["max_words"]
        for path, blob_id in group["files"].items():
            text, digest = downloads.pop(path).result()
            first_row = rows + 1
            words = 0
            for tokens in passages(text):
                key = dedup_key(tokens)
                size = sum(t[0].isalpha() for t in tokens)
                if size < 3 or key in seen:
                    continue
                if remaining < size:
                    if remaining < 3:
                        break
                    continue
                seen.add(key)
                remaining -= size
                words += size
                rows += 1
                output.write(
                    json.dumps([split, domain, tokens, None], ensure_ascii=False) + "\n"
                )
            counts[split, domain] += words
            sources.append(
                {
                    "path": path,
                    "git_blob": blob_id,
                    "sha256": digest,
                    "author": group["author"],
                    "edition": group["edition"],
                    "split": split,
                    "domain": domain,
                    "row_start": first_row if words else None,
                    "rows": rows - first_row + 1,
                    "words": words,
                }
            )
    if any(not counts[group["split"], group["domain"]] for group in groups):
        raise ValueError("A selected split and domain produced no rows")
    return sources, [
        {"split": split, "domain": domain, "words": words}
        for (split, domain), words in sorted(counts.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("la.raw"))
    args = parser.parse_args()
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    receipt_path = args.out.with_name(args.out.name + ".receipt.json")
    with TemporaryDirectory(prefix=".latin-source-", dir=args.out.parent) as tmp:
        draft = Path(tmp) / "data"
        with draft.open("w", encoding="utf-8", newline="\n") as output:
            sources, counts = write_data(manifest, output)
        with draft.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        receipt = {key: value for key, value in manifest.items() if key != "groups"}
        receipt.update(
            {
                "rights_notice": f"{manifest['repository']}/blob/{manifest['revision']}/LICENSE.md",
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "output_sha256": digest,
                "words_by_split_and_domain": counts,
                "sources": sources,
            }
        )
        draft_receipt = Path(tmp) / "receipt"
        draft_receipt.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        draft.replace(args.out)
        draft_receipt.replace(receipt_path)
    print(f"{args.out}: {sum(row['words'] for row in counts):,} words")


if __name__ == "__main__":
    main()
