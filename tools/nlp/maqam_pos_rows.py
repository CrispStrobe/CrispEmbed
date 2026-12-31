"""Align published MAQAM POS labels with the permitted Tafsir Center text."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import unicodedata
from urllib.request import urlretrieve

REVISION = "2e52c1354a901e998a311c94f43d14c99f467f6f"
MAQAM_URL = f"https://raw.githubusercontent.com/CAMeL-Lab/MAQAM-Quranic-Corpus/{REVISION}/data/MAQAM%20Dataset.csv"
MAQAM_SHA = "2b14d207844f725e1fe217d158fa540e9ec6eb3a6f81549ea1a0f3d7caa318d2"
ALIGNED_SHA = "20a911c689d2b7379a087a22d34c37ac9fead988bd51858f124c83a1d3d0e9be"
POS = {
    "adj": "ADJ", "adj_comp": "ADJ", "adj_num": "NUM", "adv": "ADV",
    "conj": "CCONJ", "conj_sub": "SCONJ", "noun": "NOUN",
    "noun_num": "NUM", "noun_prop": "PROPN", "prep": "ADP", "pron": "PRON",
    "pron_dem": "PRON", "pron_interrog": "PRON", "pron_rel": "PRON", "verb": "VERB",
    **dict.fromkeys(("part", "part_focus", "part_fut", "part_interrog", "part_neg",
                     "part_restrict", "part_voc"), "PART"),
}
PREFIXES = ("prc3", "prc2", "prc1", "enc0", "enc1")
RESERVED = frozenset(range(45, 58))
FOLDED = str.maketrans({"ٱ": "ا", "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ـ": ""})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def spelling(word):
    return "".join(ch for ch in unicodedata.normalize("NFC", word).translate(FOLDED)
                   if not unicodedata.category(ch).startswith("M"))


def tag(row):
    if any(row[key] != "0" for key in PREFIXES) or row["prc0"] not in ("0", "Al_det"):
        return None
    category = POS.get(row["pos"].lower())
    if row["prc0"] == "Al_det" and category not in ("ADJ", "NOUN", "PROPN", "NUM"):
        return None
    return category


def acquire(path):
    if not path.exists():
        urlretrieve(MAQAM_URL, path)
    if digest(path) != MAQAM_SHA:
        raise ValueError("use the pinned MAQAM release")
    verses = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["surah_index"]), int(row["verse_index"])
            index = int(row["word_index"])
            if index != len(verses[key]) + 1:
                raise ValueError(f"{key} has a missing or repeated MAQAM word")
            words = (spelling(row["tanzil_imlaay"]), spelling(row["tanzil_uthmani"]))
            verses[key].append((words, tag(row)))
    if len(verses) != 6236 or sum(map(len, verses.values())) != 77429:
        raise ValueError("unexpected MAQAM release inventory")
    return verses


def aligned(path, verses):
    if digest(path) != ALIGNED_SHA:
        raise ValueError("use the pinned Tafsir Center alignment")
    omitted = Counter()
    panels = {name: [] for name in ("training", "development", "evaluation")}
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(map(int, row["ref"].split(".")))
            if key in seen or key not in verses:
                raise ValueError(f"unmatched or repeated Tafsir Center verse {key}")
            seen.add(key)
            surah, verse = key
            part = ("evaluation" if surah in RESERVED or surah % 5 == 0 else
                    "development" if surah % 5 == 1 else "training")
            forms = [word["form"] for word in row["words"]]
            annotations = verses[key]
            if len(forms) != len(annotations):
                omitted["verse_word_count"] += 1
                continue
            targets = []
            for form, (spellings, label) in zip(forms, annotations, strict=True):
                match = spelling(form) in spellings
                targets.append(label if match else None)
                omitted["spelling"] += not match
            if any(targets):
                panels[part].append(dict(surah=surah, verse=verse, forms=forms, tags=targets))
            else:
                omitted["no_projectable_label"] += 1
    return panels, omitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--source", type=Path, default=Path("maqam.csv"))
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    panels, omitted = aligned(args.aligned, acquire(args.source))
    with args.rows.open("w", encoding="utf-8") as output:
        for partition, rows in panels.items():
            for row in rows:
                print(json.dumps(dict(partition=partition, **row), ensure_ascii=False), file=output)
    inventory = {name: dict(verses=len(rows), surahs=len({row["surah"] for row in rows}),
                            tokens=sum(len(row["forms"]) for row in rows),
                            tags=dict(Counter(tag for row in rows for tag in row["tags"] if tag)))
                 for name, rows in panels.items()}
    receipt = dict(inputs=dict(maqam_revision=REVISION, maqam_sha256=MAQAM_SHA,
                               tafsir_alignment=ALIGNED_SHA, importer=digest(Path(__file__))),
                   output=digest(args.rows), partitions=inventory, omitted=dict(omitted))
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(inventory), flush=True)


if __name__ == "__main__":
    main()
