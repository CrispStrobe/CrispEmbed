"""Generate surface-token training data from an explicit allowlist."""

import bz2
import csv
import hashlib
import json
import random
import re
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
import stanza
from train import POS, NER, REL, norm


def checked(name, digest):
    p = Path(name)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    return p


def words(s):
    return re.findall(r"[ء-غف-يٱً-ٰٟـ]+|[0-9٠-٩]+|[.,!؟،؛:]", s)


def split(k):
    return ("test", "dev")[k % 10] if k % 10 < 2 else "train"


def masaq(t):
    if t in ("PV", "IV", "CV"):
        return "VERB"
    if t == "NOUN_PROP":
        return "PROPN"
    if t.startswith("NOUN") or t == "GERUND":
        return "NOUN"
    if t.startswith("ADJ"):
        return "ADJ"
    if "PRON" in t:
        return "PRON"
    return {"PREP": "ADP", "CONJ": "CCONJ", "ADV": "ADV", "NEG_PART": "PART"}.get(t)


def sources():
    verses = defaultdict(dict)
    with checked(
        "masaq.csv", "c29acac43caf46198da9392c95a52efdaa5479c44a40be0bf85627e6c11faa22"
    ).open() as f:
        for row in csv.DictReader(f):
            if not row["Sura_No"]:
                continue
            s, v = int(row["Sura_No"]), row["Verse_No"]
            rec = verses[s, v].setdefault(row["ID"], [row["Word"], None])
            if row["Morph_Type"] == "Stem":
                rec[1] = masaq(row["Morph_Tag"])
    for (s, v), verse in verses.items():
        w, g = zip(*verse.values())
        yield split(s), "quran", list(w), g
    with zipfile.ZipFile(
        checked(
            "ctan.zip",
            "3e8588b67dcf1766b6648042e2625df83807ef4ac8f418e06bbdf050f065cd1d",
        )
    ) as z:
        groups = defaultdict(list)
        for name in sorted(z.namelist()):
            m = re.fullmatch(r"hadith/tex/(\w+)/hadithtext-\1-ch(\d+)\.def", name)
            if not m:
                continue
            book = m[1]
            ch = int(m[2])
            if ch in {"bukhari": (1, 5, 27), "malik": (1, 14, 58)}.get(book, ()):
                continue
            for text in re.findall(
                r"\\hadithdefcmd\{\w+\}\{\d+\}\{([^\n]*?)\\hadithno\{",
                z.read(name).decode(),
            ):
                for part in re.split("[.؟!؛]", text):
                    w = [x for x in words(part) if norm(x)]
                    if 5 <= len(w) <= 56:
                        groups[book].append((split(ch), book, w, None))
        assert len(groups) == 7
        for book, rows in groups.items():
            random.Random(47).shuffle(rows)
            yield from rows[:2600]
    with bz2.open(
        checked(
            "ara.bz2",
            "31425daf004dbc79975664563e3b5fd2874af285db74916acba1b09f05762e96",
        ),
        "rt",
    ) as f:
        for line in f:
            i, lang, s, author, *_ = line.rstrip("\n").split("\t")
            if not author or author == "\\N" or re.search("[a-zA-Z]", s):
                continue
            w = words(s)
            if 5 <= len(w) <= 45:
                yield split(int(i)), "tatoeba", w, None


def annotate(rows, out):
    nlp = stanza.Pipeline(
        "ar",
        package=None,
        processors={
            "tokenize": "padt",
            "pos": "padt_nocharlm",
            "lemma": "padt_nocharlm",
            "depparse": "padt_nocharlm",
            "ner": "aqmar_nocharlm",
        },
        tokenize_pretokenized=True,
        download_method=None,
        use_gpu=True,
    )
    stats = Counter()
    # Give evaluation priority over training for exact normalized duplicates.
    seen = set()
    if Path("silver.jsonl").exists() and out != "silver.jsonl":
        with open("silver.jsonl") as f:
            for line in f:
                seen.add(tuple(map(norm, json.loads(line)[2])))
    unique = []
    for row in sorted(rows, key=lambda r: ("test", "dev", "train").index(r[0])):
        key = tuple(map(norm, row[2]))
        if not all(key) or not 1 <= len(key) <= 128 or key in seen:
            continue
        seen.add(key)
        unique.append(row)
    unique.sort(key=lambda r: len(r[2]))
    print("unique", len(unique), flush=True)
    with open(out, "w") as f:
        for i in range(0, len(unique), 128):
            batch = unique[i : i + 128]
            doc = nlp([r[2] for r in batch])
            for sent, (part, domain, w, gold) in zip(doc.sentences, batch, strict=True):
                assert [t.text for t in sent.words] == w
                labels = []
                for j, (tok, t) in enumerate(zip(sent.tokens, sent.words, strict=True)):
                    pos = gold[j] if gold else t.upos
                    rel = t.deprel.split(":")[0]
                    tag = (tok.ner or "O").split("-")[-1]
                    labels.append(
                        [
                            POS.index(pos) if pos in POS else -100,
                            REL.index(rel if rel in REL else "other"),
                            NER.index(tag if tag in NER else "O"),
                            t.head - 1 if t.head else -100,
                        ]
                    )
                print(json.dumps([part, domain, w, labels], ensure_ascii=False), file=f)
                stats[part, domain] += len(w)
            if i % 4096 == 0:
                print(i, sum(stats.values()), flush=True)
    print(stats, flush=True)


if __name__ == "__main__":
    annotate(sources(), "silver.jsonl")
