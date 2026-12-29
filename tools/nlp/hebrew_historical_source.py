"""Project permissive post-Rabbinic Hebrew POS into the clitic training format."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from unicodedata import combining, normalize
from urllib.request import urlopen

from eval_spans import COMMENT, UD_POS, project_tags
from hebrew_biblical_source import SOURCE, exclusions
from hebrew_clitic_eval import BOOKS
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_library_source import chapters
from prepare_ud import blocks
from report_refinement import V3, check, digest, read
from transfer_pos import normalize as overlap_form

REVISION = "6642425ebc6e1bff5bf51d57d0c6ae124a6aabb3"
URL = (
    "https://raw.githubusercontent.com/ERC-Midrash/UD_Hebrew-PostRab/"
    f"{REVISION}/he_postrab-ud.conllu"
)
SHA = "979fc1f0b6e99f6571e4c85cfc72e78a1d772f17bb04a591c7f2851b09521c91"
PUBLICATION = "https://aclanthology.org/2025.tlt-1.11/"
WORKS = {
    "אגרת_ארחות_עולם": ("train", "Igeret Orhot Olam"),
    "ספר_החינוך": ("train", "Sefer HaChinuch"),
    "שולחן_ערוך": ("train", "Shulchan Arukh"),
    "רשי_לתורה": ("test", "Rashi on the Torah"),
    "ספר_מהריל": ("test", "Sefer Maharil"),
}


def bare(text):
    return normalize(
        "NFC", "".join(c for c in normalize("NFD", text) if not combining(c))
    )


def fingerprints(words):
    lexical = tuple(filter(None, map(overlap_form, words)))
    if lexical:
        yield ("passage", lexical)
    for i in range(len(lexical) - 3):
        yield ("phrase", lexical[i : i + 4])


def panel_screen(train):
    # Include the complete Judges and Malachi books, even where their verses
    # were omitted from the earlier overlap-screened evaluation.
    paths = read(V3.parent / "hebrew-clitics/source.json")["partitions"]
    panels = {
        book: prepare(Path(f"he.clitics-{book}.jsonl"), paths[book]) for book in BOOKS
    }
    full = chapters(read(SOURCE), only_unused=True, archive=Path("macula.tar.gz"))
    blocked = {key for words in exclusions() for key in fingerprints(words)}
    sources = {
        "biblical-clitic-train": len(train),
        "permitted-modern-replay-and-pinned-modern-controls": True,
    }
    for name, book in (("judges", "07"), ("malachi", "39")):
        verses = [
            r
            for chapter, rows in full.items()
            if chapter.startswith(book)
            for r in rows
        ]
        blocked.update(k for row in verses for k in fingerprints(row[1]))
        sources[f"{name}-complete"] = len(verses)
    for key, rows in {"train": train, **panels}.items():
        blocked.update(k for row in rows for k in fingerprints(row[1]))
        sources[key] = len(rows)
    return blocked, sources


def target(tag):
    return "VERB" if tag == "AUX" else tag


def literal_groups(rows, forms, tag_projection=target):
    groups, owners = [], {}
    for row in rows:
        number = row[0]
        if "." in number:
            continue
        if "-" in number:
            first, last = map(int, number.split("-"))
            index = len(groups)
            groups.append([])
            owners.update((i, index) for i in range(first, last + 1))
            continue
        number = int(number)
        if number not in owners:
            owners[number] = len(groups)
            groups.append([])
        groups[owners[number]].append(row)
    result = []
    for index, (form, group) in enumerate(zip(forms, groups, strict=True)):
        parts = [bare(row[1]) for row in group]
        tags = [tag_projection(row[3]) if row[3] in UD_POS else None for row in group]
        outside = [
            i
            for i, row in enumerate(group)
            if row[6] != "_" and owners.get(int(row[6])) != index
        ]
        if form == "".join(parts) and len(outside) == 1 and all(parts):
            result.append([parts, parts, tags, outside[0]])
        else:
            result.append(None)
    return result


def historical_rows(text, blocked):
    split = {"train": [], "test": []}
    stats = Counter()
    by_work = {}
    seen = set()
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", text):
        comments = dict(
            (m[1], m[2]) for line in block.splitlines() if (m := COMMENT.match(line))
        )
        for rows in blocks(block):
            work = comments["source"]
            stats["source_sentences"] += 1
            if work not in WORKS:
                stats["unresolved_work"] += 1
                continue
            part, title = WORKS[work]
            counts = by_work.setdefault(title, Counter())
            counts["source_sentences"] += 1
            projected = project_tags(rows, counts)
            if projected is None:
                continue
            original, tags = projected
            forms = [bare(form) for form in original]
            component_forms = [row[1] for row in rows if row[0].isdigit()]
            fingerprints_here = set(
                k
                for words in (forms, component_forms, comments["text"].split())
                for k in fingerprints(words)
            )
            if not blocked.isdisjoint(fingerprints_here):
                counts["excluded_overlap"] += 1
                continue
            surface_key = tuple(map(overlap_form, forms))
            if surface_key in seen or not any(tag and tag != "PUNCT" for tag in tags):
                counts["excluded_duplicate_or_unlabeled"] += 1
                continue
            seen.add(surface_key)
            groups = literal_groups(rows, forms)
            labels = [target(tag) for tag in tags]
            sentence = [
                f"{work}/{comments['sent_id']}",
                forms,
                forms,
                tags,
                labels,
                groups,
            ]
            split[part].append((sentence, fingerprints_here, counts))
            counts.update(
                retained_sentences=1,
                retained_words=len(forms),
                labeled_words=sum(t is not None for t in labels),
                literal_words=sum(g is not None for g in groups),
            )
    evaluation = {key for _, prints, _ in split["test"] for key in prints}
    train = []
    for row, prints, counts in split["train"]:
        if evaluation.isdisjoint(prints):
            train.append(row)
        else:
            counts["excluded_historical_test_overlap"] += 1
            counts["retained_sentences"] -= 1
            counts["retained_words"] -= len(row[1])
            counts["labeled_words"] -= sum(t is not None for t in row[4])
            counts["literal_words"] -= sum(g is not None for g in row[5])
    return (
        {"train": train, "test": [row for row, _, _ in split["test"]]},
        stats,
        by_work,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("he_postrab-ud.conllu"))
    args = parser.parse_args()
    if not args.source.exists():
        with urlopen(URL, timeout=30) as response:
            args.source.write_bytes(response.read())
    check(digest(args.source) == SHA, "unexpected PostRab authors' corpus revision")
    paths = read(V3.parent / "hebrew-clitics/source.json")["partitions"]
    train = prepare(Path("he.clitics-train.jsonl"), paths["train"])
    blocked, checks = panel_screen(train)
    rows, stats, work_stats = historical_rows(
        args.source.read_text(encoding="utf-8"), blocked
    )
    partitions = {}
    for part, verses in rows.items():
        check(len(verses) >= 30, f"too little disjoint gold data: {part}")
        output = Path(f"he.historical-{part}.jsonl")
        partitions[part] = dict(
            sha256=write_partition(output, verses),
            verses=len(verses),
            words=sum(len(r[1]) for r in verses),
            noun_verb_name_targets=sum(
                t in ("NOUN", "VERB", "PROPN") for row in verses for t in row[4]
            ),
        )
    receipt = dict(
        source=URL,
        revision=REVISION,
        source_sha256=SHA,
        license="CC BY 4.0",
        license_grant=PUBLICATION,
        screen=checks,
        source_counts=stats,
        works=work_stats,
        partitions=partitions,
    )
    Path("he.historical-source.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    )
    print(partitions, work_stats, flush=True)


if __name__ == "__main__":
    main()
