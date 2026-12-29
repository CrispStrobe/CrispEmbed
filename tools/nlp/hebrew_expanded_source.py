"""Add high-confidence morphology labels to the frozen Hebrew book splits."""

from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path

from hebrew_biblical_source import SOURCE, exclusions, verses, word_tag
from hebrew_library_source import BOOKS, UNUSED, chapters, screen
from report_refinement import check, digest, read
from transfer_pos import keys

PARTICLES = {"Ta", "Te", "Ti", "Tn", "To"}
PREPOSITIONS = {"R", "Rd"}
CLITICS = PREPOSITIONS | {"C", "Td"}


def expanded_tag(morphs, bare):
    original = word_tag(morphs)
    if original is not None:
        return original

    core = [m for m in morphs if m not in CLITICS and not m.startswith("S")]
    if len(core) == 1:
        morph = core[0]
        if len(morph) > 2 and morph[0] == "V" and morph[2] in "rs":
            return "VERB"
        if morph.startswith("Ag"):
            return "ADJ"
        if morph.startswith("Ng"):
            return "NOUN"
        if morph == "Tr":
            return "SCONJ"
        if morph in PARTICLES:
            return "PART"
    if not core:
        remaining = [m for m in morphs if not m.startswith("S")]
        if remaining == ["C"] and bare in {"ו", "או"}:
            return "CCONJ"
        if remaining in (["Td"], ["C", "Td"]):
            return "DET"
        if remaining and remaining[-1] in PREPOSITIONS and len(remaining) <= 2:
            if len(remaining) == 1 or remaining[0] == "C":
                return "ADP"
    return None


def load_books(pin, archive, label=None, only_unused=False):
    parse = verses if label is None else partial(verses, label=label)
    books = defaultdict(list)
    for name, rows in sorted(
        chapters(pin, archive=archive, parse=parse, only_unused=only_unused).items()
    ):
        number = int(name[:2])
        key = (
            {7: "judges", 39: "malachi"}[number]
            if only_unused
            else BOOKS.get(number, "train")
        )
        books[key].extend(rows)
    return books


def write_partition(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return digest(path)


def main():
    source = read(SOURCE)
    archive = Path("macula.tar.gz")
    check(set(UNUSED) == {7, 39}, "unexpected unused books")
    legacy = load_books(source, archive)
    earlier = list(exclusions())
    legacy["train"] = list(screen(legacy, earlier))
    pins = read(Path("docs/validation/nlp/hebrew-library/hebrew-library.json"))[
        "sources"
    ]["sha256"]
    check(set(legacy) == set(pins), "unexpected original partitions")
    for book, rows in legacy.items():
        path = Path(f"he.library-{book}.jsonl")
        check(
            write_partition(path, rows) == pins[book], f"original split changed: {book}"
        )
    blocked = {k for sentence in earlier for k in keys(sentence)}
    blocked.update(
        k for rows in legacy.values() for _, words, _, _ in rows for k in keys(words)
    )
    fresh = load_books(source, archive, only_unused=True)
    for book, rows in fresh.items():
        legacy[book] = [row for row in rows if blocked.isdisjoint(keys(row[1]))]

    expanded = load_books(source, archive, expanded_tag)
    expanded.update(load_books(source, archive, expanded_tag, only_unused=True))
    receipt = {"source": source["revision"], "partitions": {}}
    for book, control in legacy.items():
        rows = {r[0]: r for r in expanded[book]}
        matched = []
        legacy_targets = 0
        new = Counter()
        for reference, bare, pointed, original in control:
            got = rows[reference]
            check(tuple(got[1:3]) == (bare, pointed), f"surface changed: {reference}")
            for old, tag in zip(original, got[3], strict=True):
                check(old is None or old == tag, f"legacy label changed: {reference}")
                if old:
                    legacy_targets += 1
                elif tag:
                    new[tag] += 1
            matched.append([reference, bare, pointed, original, got[3]])
        sha = write_partition(Path(f"he.expanded-{book}.jsonl"), matched)
        receipt["partitions"][book] = {
            "sha256": sha,
            "verses": len(control),
            "words": sum(len(r[1]) for r in control),
            "original_targets": legacy_targets,
            "new_tags": dict(new),
        }
        print(book, receipt["partitions"][book], flush=True)
    Path("he.expanded-source.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
