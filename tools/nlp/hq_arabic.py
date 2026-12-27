"""Prepare ar.raw and ar.sources.json on the remote preparation worker.

Run python tools/nlp/hq_arabic.py with requests installed. Keep ar.inputs
for offline replay. The allowlist excludes scripture, hadith collections and
the authors of the three prior OCR books. Filters for marked quotations are
heuristic and cannot rule out every allusion or unmarked quotation.
"""

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Arabic and Persian share surface boundaries, but differ in lookup normalization.
from persian_source import sentences


REVISION = "e5fb8b807f6e71cbb75c7d49a0fa269c519cb131"
ROOT = f"https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/{REVISION}/"
AUDIT = "30a45ca55172eaac1cea29d14daf48a89e1e584903095cecf15d2db7975c3926"
REGISTRY = f"audit/hq_arabic_etext_{AUDIT}.json"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
DOI = "https://doi.org/10.5878/7rbh-gy93"
PUBLIC_DOMAIN = "جميع حقوق النشر الخاصة بنص العمل الأصلي خاضعة للملكية العامة."
# One volume per author. The fourth volume of the Epistles covers theology.
BOOKS = {
    "test": {
        "48375831": "philosophy",  # al-Tawhidi
        "13068491": "travel",  # al-Shidyaq
    },
    "dev": {
        "97086179": "literature",  # Ibn Hazm
        "38039429": "biography",  # Zaynab Fawwaz
    },
    "train": {
        "82924024": "theology",  # Ikhwan al-Safa IV
        "49725914": "philosophy",  # Ibn Sina
        "97152818": "philosophy",  # al-Farabi
        "90463596": "philosophical-fiction",  # Ibn Tufayl
        "47090584": "literature",  # al-Jahiz
        "95904020": "literature",  # al-Maarri
        "30615370": "travel",  # Ibn Battuta
        "29513059": "novel",  # Jurji Zaydan
        "81936309": "novel",  # Labiba Hashim
        "83858057": "novel",  # Marrash
        "46205086": "travel",  # al-Tahtawi
        "96958241": "social-sciences",  # Qasim Amin
    },
}
SUPPLEMENT = {
    "17949406": "history",
    "20851796": "biography",
    "27208072": "history",
    "38614175": "history",
    "79420805": "history",
    "80618203": "history",
    "82613636": "travel",
    "83029750": "social-sciences",
    "84694028": "literature",
    "90971751": "biography",
    "91582486": "history",
    "92741931": "history",
    "94050268": "literature",
    "95927048": "history",
    "97029505": "history",
}
TARGET = {"train": 224000, "dev": 28000, "test": 28000}
CITATION = re.compile(
    r"قال الله|قال تعالي|قوله تعالي|رسول الله|صلي الله عليه|عليه السلام|"
    r"القران|سورة |اخرجه |رواه |حدثنا |اخبرنا |عن النبي|البخاري|"
    r"هنداوي|حقوق النشر|جميع الحقوق|الترقيم الدولي|المشاع الابداعي"
)
SKIP = re.compile(r"[A-Za-z﴿﴾ﷺ۝{}<>\[\]\u06d6-\u06ed]")


def read(session, path, expected):
    target = Path("ar.inputs") / path
    if target.is_file():
        data = target.read_bytes()
    else:
        response = session.get(ROOT + path, timeout=90)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return data


def normalized(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFD", text)
        if c != "ـ" and not unicodedata.category(c).startswith("M")
    ).replace("ى", "ي")


def candidates(data):
    pool = []
    for line in data.decode("utf-8-sig").splitlines():
        # Reject the entire paragraph around explicit citations.
        if any(c in line for c in "﴿﴾ﷺ۝") or CITATION.search(normalized(line)):
            continue
        for words, _ in sentences(line):
            if not 4 <= len(words) <= 48:
                continue
            text = " ".join(words)
            if (
                SKIP.search(text)
                or sum("\u0621" <= w[0] <= "\u064a" for w in words) < 4
            ):
                continue
            if any(len(w) > 48 or not normalized(w) for w in words):
                continue
            key = "".join(c for c in normalized(text) if c.isalnum())
            pool.append((hashlib.sha256(key.encode()).digest(), words))
    return deque(sorted(pool))


IAHLT = "https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a/iahlt_ner_"
NER_PINS = {
    "test": "88a9a636c966acd48ee575d20383526fc0d51611f8e329f2e078efd1895deeaf",
    "val": "fde6df7118c13d50cb147bb0552ae509a5894e40556dd5cfb2f0c2f9b144e2b0",
    "train": "20f7df8133499c988bd4703b6574f684198138fc3d0482c0912fd8221f5d65ee",
}


def additional_prose(session, seen):
    """Use only the text field. Reserve official held-out passages by signature."""
    for split, expected in NER_PINS.items():
        response = session.get(IAHLT + split + ".jsonl", timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"{split} IAHLT digest mismatch")
        for line in response.content.splitlines():
            text = json.loads(line)["text"]
            for words, _ in sentences(text):
                key = "".join(c for c in normalized(" ".join(words)) if c.isalnum())
                signature = hashlib.sha256(key.encode()).digest()
                if signature in seen:
                    continue
                seen.add(signature)
                if (
                    split == "train"
                    and 4 <= len(words) <= 64
                    and not CITATION.search(normalized(text))
                    and all(0 < len(normalized(w)) <= 48 for w in words)
                ):
                    yield words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    registry = json.loads(read(session, REGISTRY, AUDIT))
    if registry["source_licence"] != LICENSE or registry["source_doi"] != DOI:
        raise ValueError("Unexpected corpus rights or provenance")
    index = {b["booknr"]: b for b in registry["books"]}
    records, totals = {}, Counter()
    seen, authors, works = set(), set(), set()
    rows = []
    for split, selection in BOOKS.items():
        extra = args.extended and split == "train"
        if extra:
            selection = {**selection, **SUPPLEMENT}
        pools = {}
        for number, genre in selection.items():
            b = index[number]
            meta = b["metadata"]
            if not (
                b["format"] == "txt"
                and b["variant"] == "ar-etext"
                and b["source"] == f"hindawi-hallberg-{number}"
                and meta["translation"] == "FALSE"
                and meta["origlang"] == "Arabic"
                and b["rights_evidence"].endswith(PUBLIC_DOMAIN)
                and "نسب المصنف" in b["rights_evidence"]
            ):
                raise ValueError(f"{number}: unexpected edition or missing permission")
            if b["author"] in authors or b["work"] in works:
                raise ValueError(f"{number}: repeated author or work")
            authors.add(b["author"])
            works.add(b["work"])
            data = read(session, b["path"], b["sha256"])
            pools[number] = candidates(data)
            if not pools[number]:
                raise ValueError(f"{number}: no eligible sentences")
            records[number] = dict(
                b,
                url=ROOT + b["path"],
                split=split,
                genre=genre,
                eligible=len(pools[number]),
                sentences=0,
                tokens=0,
            )
        # Sample across each book, balancing token counts across available authors.
        while pools and (extra or totals[split] < TARGET[split]):
            number = min(pools, key=lambda n: records[n]["tokens"])
            signature, words = pools[number].popleft()
            if not pools[number]:
                del pools[number]
            if signature in seen:
                continue
            seen.add(signature)
            record = records[number]
            rows.append([split, record["source"], words, None])
            record["sentences"] += 1
            record["tokens"] += len(words)
            totals[split] += len(words)
        if totals[split] < TARGET[split]:
            raise ValueError(
                f"Insufficient eligible tokens in {split}: {totals[split]}"
            )
        print(split, totals[split], "tokens", flush=True)

    if args.extended:
        modern = list(additional_prose(session, seen))
        rows.extend(["train", "iahlt-ar", words, None] for words in modern)
        totals["train"] += sum(map(len, modern))

    raw = Path("ar.raw")
    with raw.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    receipt = {
        "credit": "Andreas Hallberg, The Arabic E-Book Corpus, Hindawi Foundation editions",
        "source_doi": DOI,
        "license": LICENSE,
        "original_text": "Public domain",
        "revision": REVISION,
        "registry": ROOT + REGISTRY,
        "registry_sha256": AUDIT,
        "changes": "Surface tokenization, citation and length filters, normalized deduplication, sampling by author",
        "limitations": "Unmarked quotations and paraphrases may remain.",
        "books": records,
        "tokens": totals,
        "sentences": len(rows),
        "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
    }
    if args.extended:
        receipt["additional"] = dict(
            credit="Israeli Association of Human Language Technologies, Arabic IAHLT NER",
            license=LICENSE,
            inputs=NER_PINS,
            url_prefix=IAHLT,
            changes="Training text only, sentence splitting, filtering and deduplication",
            sentences=len(modern),
            tokens=sum(map(len, modern)),
        )
    Path("ar.sources.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
