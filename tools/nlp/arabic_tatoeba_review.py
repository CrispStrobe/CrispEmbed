"""Prepare unlabelled Arabic homograph review passages from a pinned Folio source."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlretrieve

from arabic_chainbank_pos import bare
from arabic_contrast_frames import FRAMES
from arabic_split_choice import TRAINING
from prepare_ud import MANIFEST
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, keys, overlaps


REVISION = "f6386aedea224dd6841c7654f9348eeb32c6523b"
SOURCE = (f"https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/{REVISION}/"
          "sources/tatoeba-2026-12-26/tatoeba-ar-en.tsv.gz")
SOURCE_SHA = "6c761f80ad2f588a7c45a82ada0d267d2402e67ba97a88ebba55bc3ad6da5bc3"
WORD = re.compile(r"[\u0621-\u064A\u064B-\u065F\u0670\u0671]+")
TOKEN = re.compile(r"\w+(?:[\u064B-\u065F\u0670]+\w*)*|[^\w\s]")


def collect(source):
    if not source.exists():
        urlretrieve(SOURCE, source)
    check(digest(source) == SOURCE_SHA, "use the pinned Tatoeba Arabic–English snapshot")
    candidates = []
    seen = set()
    with gzip.open(source, encoding="utf-8", mode="rt", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            check(len(row) == 14 and row[1] == "ara" and row[8] == "eng", "unexpected Tatoeba row")
            arabic, english = row[:7], row[7:]
            check(arabic[6] == "CC-BY-2.0-FR" and english[6] in ("CC-BY-2.0-FR", "CC0-1.0"),
                  "unexpected Tatoeba licence")
            aid, _, text, author, *_ = arabic
            eid = english[0]
            check(aid not in seen and aid.isdecimal() and eid.isdecimal(), "repeated or invalid sentence ID")
            seen.add(aid)
            targets = []
            for item in WORD.finditer(text):
                form = bare(item.group())
                if form in FRAMES:
                    targets.append(dict(form=form, start=len(text[:item.start()].encode()),
                                        end=len(text[:item.end()].encode())))
            if not targets:
                continue
            uid = hashlib.sha256(f"ar-tatoeba-review:{aid}:{text}".encode()).hexdigest()
            candidates.append((TOKEN.findall(text), dict(
                id=uid, ref=aid, doc_id=aid, text=text, source=f"https://tatoeba.org/en/sentences/show/{aid}",
                credit=author or "Tatoeba contributor", license=arabic[6], targets=targets,
                linked_review_source=dict(id=eid, contributor=english[3], license=english[6],
                                          url=f"https://tatoeba.org/en/sentences/show/{eid}"),
                genre="modern-tatoeba")))
    check(len(seen) == 20000, "Tatoeba snapshot sentence count changed")
    return candidates


def clean(candidates, data):
    with TRAINING.open(encoding="utf-8") as replay:
        replay_overlap = overlaps((words for words, _ in candidates),
                                  (json.dumps(["train", None, json.loads(line)[2]]) for line in replay))
    spec = read(MANIFEST) | read(SOURCES)
    screens = {"all_permitted_replay": replay_overlap}
    for name in ("padt", "ar_pud"):
        pin = {"splits": {"test": spec[name]["splits"]["test"]}}
        reserved, _ = inputs(pin, data)
        screens[name] = overlaps((words for words, _ in candidates),
                                 (json.dumps(["train", None, row.forms]) for row in reserved))
    excluded = set().union(*(ids for index in screens.values() for ids in index.values()))
    return [entry for i, entry in enumerate(candidates) if i not in excluded], {
        name: {kind: len(ids) for kind, ids in index.items()} for name, index in screens.items()
    }


def split(candidates):
    panels = {"modern-tatoeba-train-review": [], "modern-tatoeba-dev-review": []}
    used_english, used_phrases = set(), set()
    contributors = defaultdict(list)
    duplicates = 0
    for words, record in sorted(candidates, key=lambda entry: entry[1]["id"]):
        english = record["linked_review_source"]["id"]
        fingerprints = set(keys(words))
        if english in used_english or not fingerprints.isdisjoint(used_phrases):
            duplicates += 1
            continue
        contributors[record["credit"]].append(record)
        used_english.add(english)
        used_phrases.update(fingerprints)
    desired = (sum(map(len, contributors.values())) + 3) // 4
    labels = {author: {item["form"] for row in rows for item in row["targets"]}
              for author, rows in contributors.items()}
    held, covered = [], set()
    count = 0
    while count < desired:
        eligible = [author for author, rows in contributors.items()
                    if author not in held and count + len(rows) <= desired + 4]
        if not eligible:
            break
        preferred = min(eligible, key=lambda author: (-len(labels[author] - covered),
                                                       abs(desired - count - len(contributors[author])), author))
        held.append(preferred)
        covered.update(labels[preferred])
        count += len(contributors[preferred])
    for author, rows in contributors.items():
        part = "modern-tatoeba-dev-review" if author in held else "modern-tatoeba-train-review"
        panels[part].extend(rows)
    check(all(panels.values()), "Tatoeba review split has an empty partition")
    return panels, duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("tatoeba-ar-en.tsv.gz"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay_pin = read(V3.parent / "distilled/distillation.json")["ar"]["input"]
    check(digest(TRAINING) == replay_pin, "use the pinned Arabic replay for screening")
    candidates = collect(args.source)
    retained, screens = clean(candidates, args.data)
    panels, duplicates = split(retained)
    inventory = {name: dict(sentences=len(rows), targets=dict(Counter(
        target["form"] for row in rows for target in row["targets"]))) for name, rows in panels.items()}
    result = dict(language="ar", use="needs_independent_review", source=SOURCE, source_sha256=SOURCE_SHA,
                  replay_sha256=replay_pin, candidates=len(candidates), retained=len(retained),
                  overlap=screens, duplicates=duplicates, inventory=inventory, panels=panels)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(inventory, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
