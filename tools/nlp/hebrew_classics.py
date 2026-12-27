#!/usr/bin/env python3
"""Prepare training-only Project Ben-Yehuda Hebrew surfaces on a hosted worker."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


FOLIO_REVISION = "5de06b0d0f047ec4e0e5f19e2323e82b68532d78"
FOLIO_BASE = f"https://raw.githubusercontent.com/CrispStrobe/CrispFolio/{FOLIO_REVISION}/tool/"
CATALOGS = {
    "ben_yehuda_classics.json": "e20da2d724bb8ced22a546a2ea07920271c1c040db1549a9eb5705e167a28ca0",
    "ben_yehuda_works.json": "2ceee80b945286a418c988615b0c9054f5fbc1173ca5d546d74b2d88eb605c7c",
    "ben_yehuda_pointed_works.json": "49ba08d2d473187bd7bbc4c23033f8131234a7e504568df5315ca5670a58021e",
}
PBY_REPO = "projectbenyehuda/public_domain_dump"
PBY_REVISION = "5e4277fead7b565f32cc4b352abd3565023a77d8"
PBY_BASE = f"https://raw.githubusercontent.com/{PBY_REPO}/{PBY_REVISION}/txt/"
REVIEW_URL = (
    "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/"
    "2b3bd0b3bd6cbb8c57bfe3ec7ba4685383a8e353/authors/"
    "moshe-leib-lilienblum/works/pby-661/project-ben-yehuda/he-plain.txt"
)
REVIEW_HASH = "aa50af972e6e67d3c0c97b7b6434d383613abc7ad498f3389e4d808ff3bff94e"
PRECISION = Path(__file__).resolve().parents[1] / "arabic_nlp" / "panel-he.txt"
PRECISION_HASH = "a00483788b3cbe883c5cc75819d8796a32fc8f7190476a9af8648a8b30ac8188"
HQ_RAW_HASH = "a38ccb268b9ecf868a013055e89884e8cc717f92ef6b4b4fe7b15b36f4e5fd87"
KNESSET_HASH = "2042522bfadfcb5fac2bf10f9cb5bd2e0acbb94181152454bec722b2cdbd63f6"

BOM = b"\xef\xbb\xbf"
WINDOW = 6
MAX_TOKENS = 48
PATH = re.compile(r"p([0-9]+)/m([0-9]+)")
HEX = re.compile(r"[0-9a-f]{64}")
MARGINALIA = re.compile(r"\[\^[^\]\n]+\]|<[^>\n]+>")
TERMINALS = frozenset(".!?…׃")
CLOSERS = frozenset('»”’")]}')
CLAUSE_ENDS = frozenset(",;:")
HOLDOUT_TITLE = ("ארחות התלמוד", "אורחות התלמוד", "ספר המצוות", "ספר יצירה")
HOLDOUT_CREATORS = {
    "anonymous",
    "gaon of vilna",
    "joseph ben shalom ashkenazi",
    "maimonides",
    "moses maimonides",
    "moshe ben maimon",
    "moshe leib lilienblum",
    "moshe leib lilinblum",
    "nahmanides",
    "rambam",
    "ramban",
    "saadia gaon",
    "vilna gaon",
    "משה בן מימון",
    "משה בן נחמן",
    "משה ליב ליליינבלום",
    "משה ליב לילינבלום",
    "סעדיה גאון",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify(data, expected, label, size=None):
    if (size is not None and len(data) != size) or sha256(data) != expected:
        raise ValueError(f"{label}: source does not match its size and SHA-256 pin")
    return data


def fetch(url, limit):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"{url}: source exceeds its size bound")
            return data
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in {
                429, 500, 502, 503, 504
            }):
                raise
            time.sleep(2**attempt)


def normalized_words(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return tuple("".join(
        char if char.isalpha() else " "
        for char in text
        if not unicodedata.category(char).startswith("M") and unicodedata.category(char) != "Cf"
    ).split())


def windows(words):
    for start in range(len(words) - WINDOW + 1):
        yield " ".join(words[start : start + WINDOW])


class Exclusions:
    def __init__(self):
        self.sentences = set()
        self.windows = set()

    def add(self, text):
        words = normalized_words(text)
        if words:
            self.sentences.add(words)
            self.windows.update(windows(words))
        return bool(words)

    def contains(self, words):
        return words in self.sentences or any(key in self.windows for key in windows(words))


def load_exclusion(path, expected, blocked):
    data = verify(path.read_bytes(), expected, path)
    counts = Counter()
    for number, line in enumerate(data.splitlines(), 1):
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                split, forms = "panel", row["words"]
            else:
                split, _, forms, *_ = row
                if split not in ("train", "dev", "test"):
                    raise ValueError("unexpected split")
            if not isinstance(forms, list) or not forms or not all(isinstance(w, str) for w in forms):
                raise ValueError("expected a list of surface tokens")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{number}: invalid exclusion row") from error
        counts[split] += blocked.add(" ".join(forms))
    if not sum(counts.values()):
        raise ValueError(f"{path}: no lexical exclusion rows")
    return {"file": path.name, "sha256": expected, "rows": dict(counts)}


def source_plan():
    catalogs = {}
    receipt = {}
    for name, digest in CATALOGS.items():
        url = FOLIO_BASE + name
        catalogs[name] = json.loads(verify(fetch(url, 4_000_000), digest, url))
        receipt[name] = {"url": url, "sha256": digest}
    classics = catalogs["ben_yehuda_classics.json"]
    if classics["source"] != f"https://github.com/{PBY_REPO}" or classics["commit"] != PBY_REVISION:
        raise ValueError("Unexpected Project Ben-Yehuda source")
    previous = {
        work["pby_id"] for name, catalog in catalogs.items()
        if name != "ben_yehuda_classics.json" for work in catalog["works"]
    }
    return classics, previous, receipt


def eligible_works(works, previous):
    seen_works = set()
    seen_parts = set()
    eligible = []
    excluded = {}
    for work in works:
        name, paths = work["id"], work["paths"]
        parts = [PATH.fullmatch(path) for path in paths]
        if not (
            paths and all(parts) and name not in seen_works
            and work["authors"] and work["deaths"] and max(work["deaths"]) <= 1925
            and work["editions"] and work["bytes"] > 0 and HEX.fullmatch(work["sha256"])
        ):
            raise ValueError(f"{name}: invalid classics manifest entry")
        ids = {int(part[2]) for part in parts}
        if len(ids) != len(parts) or seen_parts & ids:
            raise ValueError(f"{name}: repeated Project Ben-Yehuda work ID")
        seen_parts.update(ids)
        seen_works.add(name)
        people = {" ".join(normalized_words(p)) for p in work["authors"] + work["translators"]}
        title = " ".join(normalized_words(work["title"]))
        if 661 in ids or any(part[1] == "58" for part in parts) or people & HOLDOUT_CREATORS:
            excluded[name] = "reserved creator or PBY 661"
        elif any(term in title for term in HOLDOUT_TITLE):
            excluded[name] = "reserved work or edition"
        elif ids & previous:
            excluded[name] = "earlier pointed or unpointed Project Ben-Yehuda selection"
        else:
            eligible.append(work)
    return eligible, excluded


def select_works(eligible, requested):
    if not requested:
        return eligible
    names = set(requested)
    if len(names) != len(requested):
        raise ValueError("duplicate requested work")
    selected = [work for work in eligible if work["id"] in names]
    missing = names - {work["id"] for work in selected}
    if missing:
        raise ValueError(f"unknown or excluded work: {sorted(missing)}")
    return selected


def work_texts(work, dump=None):
    parts = []
    combined = hashlib.sha256()
    size = 0
    for path in work["paths"]:
        filename = f"{path}.txt"
        url = PBY_BASE + filename
        raw = (dump / "txt" / filename).read_bytes() if dump else fetch(url, work["bytes"] + 3)
        payload = raw.removeprefix(BOM)
        size += len(payload)
        combined.update(payload)
        parts.append((path, url, sha256(raw), len(raw), payload))
    if size != work["bytes"] or combined.hexdigest() != work["sha256"]:
        raise ValueError(f"{work['id']}: combined work bytes do not match the classics manifest")
    return parts


def surface_tokens(text):
    index = 0
    while index < len(text):
        start = index
        first = text[index]
        index += 1
        if first.isspace():
            continue
        while index < len(text):
            char = text[index]
            combining = unicodedata.category(char).startswith("M")
            if first.isalpha():
                keep = char.isalpha() or combining or char in "\u200c\u200d"
            elif first.isdecimal():
                keep = char.isdecimal() or (
                    char in ".," and index + 1 < len(text) and text[index + 1].isdecimal()
                )
            else:
                keep = combining
            if not keep:
                break
            index += 1
        yield text[start:index]


def sentences(tokens):
    sentence = []
    pending = False
    for token in tokens:
        if pending and token not in TERMINALS | CLOSERS:
            yield sentence
            sentence = []
            pending = False
        sentence.append(token)
        pending |= token in TERMINALS
    if sentence:
        yield sentence


def clauses(forms):
    while len(forms) > MAX_TOKENS:
        boundary = next(
            (i for i in range(MAX_TOKENS, 11, -1) if forms[i - 1] in CLAUSE_ENDS),
            None,
        )
        if boundary is None:
            return
        yield forms[:boundary]
        forms = forms[boundary:]
    if len(forms) >= 4:
        yield forms


def passages(data):
    for line in data.decode("utf-8").splitlines():
        if line.lstrip().startswith("[^"):
            continue
        line = MARGINALIA.sub(" ", unicodedata.normalize("NFC", line))
        line = "".join(char for char in line if unicodedata.category(char) != "Cf" or char in "\u200c\u200d")
        if any(unicodedata.category(char) == "Cc" and not char.isspace() for char in line):
            continue
        for forms in sentences(surface_tokens(line)):
            letters = [char for word in forms for char in word if char.isalpha()]
            if letters and all(unicodedata.name(char, "").startswith("HEBREW ") for char in letters):
                yield from clauses(forms)


def write_rows(output, works, blocked, dump, workers):
    counts = Counter()
    seen = set()
    credits = {}
    output_hash = hashlib.sha256()
    with output.open("wb") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        parts_by_work = pool.map(lambda work: work_texts(work, dump), works)
        for work, parts in zip(works, parts_by_work, strict=True):
            sources = []
            for path, url, digest, size, data in parts:
                part = PATH.fullmatch(path)[2]
                domain = f"pby-classics/{part}"
                start = counts["rows"]
                for forms in passages(data):
                    key = normalized_words(" ".join(forms))
                    if len(key) < 3:
                        counts["short"] += 1
                    elif blocked.contains(key):
                        counts["excluded_overlap"] += 1
                    elif key in seen:
                        counts["duplicates"] += 1
                    else:
                        seen.add(key)
                        line = (json.dumps(["train", domain, forms, None], ensure_ascii=False) + "\n").encode("utf-8")
                        stream.write(line)
                        output_hash.update(line)
                        counts["rows"] += 1
                        counts["surface_tokens"] += len(forms)
                sources.append({
                    "id": int(part), "domain": domain, "path": path, "url": url,
                    "raw_sha256": digest, "raw_bytes": size, "rows": counts["rows"] - start,
                })
            credits[work["id"]] = {**work, "parts": sources}
    if not counts["rows"]:
        raise ValueError("No training rows survived extraction and exclusion")
    return output_hash.hexdigest(), dict(counts), credits


def exclusion_arg(value):
    digest, sep, path = value.partition("=")
    if not sep or not HEX.fullmatch(digest) or not path:
        raise argparse.ArgumentTypeError("expected SHA256=PATH")
    return Path(path), digest


def run(args):
    if args.out.exists() or args.out.with_suffix(".sources.json").exists():
        raise ValueError(f"{args.out}: use a new output location")
    blocked = Exclusions()
    exclusions = [
        load_exclusion(path, digest, blocked) for path, digest in (
            (args.hq_raw, HQ_RAW_HASH), (args.knesset, KNESSET_HASH), *args.exclude,
        )
    ]
    review = verify(fetch(REVIEW_URL, 79470), REVIEW_HASH, REVIEW_URL, 79470).decode("utf-8-sig")
    # Screen over the whole review witness as well as over its individual lines.
    blocked.windows.update(windows(normalized_words(review)))
    for line in review.splitlines():
        blocked.add(line)
    panel = verify(PRECISION.read_bytes(), PRECISION_HASH, PRECISION).decode("utf-8")
    for line in panel.splitlines():
        blocked.add(line)
    classics, previous, catalogs = source_plan()
    works, excluded = eligible_works(classics["works"], previous)
    works = select_works(works, args.work)
    if args.max_works is not None:
        works = works[:args.max_works]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hebrew-classics-", dir=args.out.parent) as temp:
        draft = Path(temp) / "raw"
        report = Path(temp) / "receipt"
        digest, counts, credits = write_rows(draft, works, blocked, args.dump, args.workers)
        receipt = {
            "language": "he", "split": "train", "source": classics["source"],
            "revision": classics["commit"], "rights_index": classics["rights_index"],
            "rights": "Public domain per pinned CrispFolio edition selection",
            "credit": classics["credit"], "catalogs": catalogs,
            "earlier_catalog_ids": len(previous), "excluded_works": excluded,
            "review_exclusions": {
                "lilienblum_pby_661": {"url": REVIEW_URL, "sha256": REVIEW_HASH},
                "precision_panel": {"file": PRECISION.name, "sha256": PRECISION_HASH},
                "local_rows": exclusions, "lexical_window": WINDOW,
            },
            "max_works": args.max_works, "counts": counts,
            "works": credits, "output_sha256": digest,
        }
        report.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        draft.replace(args.out)
        report.replace(args.out.with_suffix(".sources.json"))
    print(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="destination named he.raw for the teacher")
    parser.add_argument("--hq-raw", type=Path, required=True, help="pinned v3 Hebrew he.raw exclusion")
    parser.add_argument("--knesset", type=Path, required=True, help="pinned IAHLT Knesset evaluation JSONL")
    parser.add_argument("--exclude", action="append", type=exclusion_arg, default=[], help="additional SHA256=PATH JSONL exclusion")
    parser.add_argument("--dump", type=Path, help="local copy of the pinned Project Ben-Yehuda dump root")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--max-works", type=int, help="limit manifest work groups for a smoke run")
    selection.add_argument("--work", action="append", help="eligible manifest ID, repeat to select multiple works")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.name != "he.raw" or (args.max_works is not None and args.max_works < 1) or not 1 <= args.workers <= 16:
        parser.error("use an output named he.raw, positive --max-works and 1–16 workers")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
