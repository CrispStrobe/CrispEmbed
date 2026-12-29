"""Project literal Biblical Hebrew components on the frozen book splits."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from itertools import groupby
import json
from pathlib import Path

from hebrew_biblical_source import ID, LETTER, POINTED, SOURCE, exclusions, word_tag
from hebrew_expanded_source import CLITICS, expanded_tag, write_partition
from hebrew_library_source import BOOKS, chapters, screen
from report_refinement import V3, check, read
from transfer_pos import keys


def component_tag(morph, word):
    if morph == "C":
        return "CCONJ" if word in ("ו", "או") else None
    if morph.startswith("Sp"):
        return "PRON"
    if morph == "Tj":
        return "INTJ"
    return expanded_tag([morph], word)


def components(units, plain, pointed, representative):
    if not all(plain) or not all(pointed):
        return None
    if not all(LETTER.match(word) for word in pointed):
        return None
    tags = [
        component_tag(unit.attrib["morph"], word)
        for unit, word in zip(units, plain, strict=True)
    ]
    preferred = [
        i
        for i, t in enumerate(tags)
        if representative is not None and t == representative
    ]
    # Match the word-level gold where it identifies a single component.
    # Otherwise pick the first lexical expression before suffixes.
    candidates = [
        i
        for i, unit in enumerate(units)
        if unit.attrib["morph"] not in CLITICS
        and not unit.attrib["morph"].startswith("S")
    ]
    i = (preferred or candidates or [len(units) - 1])[0]
    return [plain, pointed, tags, i]


def rows(root, *, with_morphology=False):
    nodes = sorted(root.iter("w"), key=lambda node: node.attrib[ID])
    check(len({node.attrib[ID] for node in nodes}) == len(nodes), "duplicate morph ID")
    for verse, items in groupby(nodes, key=lambda n: n.attrib["ref"].split("!")[0]):
        plain, pointed, original, broad, parts, morphology = [], [], [], [], [], []
        for _, group in groupby(items, key=lambda n: n.attrib["ref"]):
            units = list(group)
            if any(unit.get("lang") != "H" for unit in units):
                break
            bare = ["".join(LETTER.findall(unit.attrib["unicode"])) for unit in units]
            marked = [
                "".join(POINTED.findall(unit.attrib["unicode"])) for unit in units
            ]
            word = "".join(bare)
            if not word:
                break
            morphs = [unit.attrib["morph"] for unit in units]
            tag = expanded_tag(morphs, word)
            plain.append(word)
            pointed.append("".join(marked))
            original.append(word_tag(morphs))
            broad.append(tag)
            aligned = components(units, bare, marked, tag)
            parts.append(aligned)
            if with_morphology:
                morphology.append(morphs if aligned is not None else None)
        else:
            if len(plain) >= 3 and any(original):
                result = [verse, plain, pointed, original, broad, parts]
                yield result + [morphology] if with_morphology else result


def split_rows(parts, allow_partial=False):
    for book in ("train", "dev"):
        for row in parts[book]:
            verse, bare, pointed, _, _, components = row[:6]
            if not allow_partial and any(group is None for group in components):
                # Retain exactly annotated verses for learning segmentation.
                # All original words are retained for POS replay and evaluation.
                continue
            if all(group is None for group in components):
                continue
            tags = [item[2] if item is not None else None for item in components]
            indices = [item[3] if item is not None else None for item in components]
            for col, words in enumerate((bare, pointed)):
                yield [
                    book,
                    verse,
                    words,
                    [item[col] if item is not None else None for item in components],
                    indices,
                    tags,
                ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--morphology", action="store_true")
    args = parser.parse_args()
    source = read(SOURCE)
    archive = Path("macula.tar.gz")
    parts = defaultdict(list)
    project = partial(rows, with_morphology=args.morphology)
    for name, result in sorted(
        chapters(source, archive=archive, parse=project).items()
    ):
        parts[BOOKS.get(int(name[:2]), "train")].extend(result)
    blocked = list(exclusions())
    old = {key: [row[:4] for row in values] for key, values in parts.items()}
    keep = {row[0] for row in screen(old, blocked)}
    parts["train"] = [row for row in parts["train"] if row[0] in keep]
    check(len(parts["train"]) == len(keep), "duplicated verse after screening")
    targets = {k for sentence in blocked for k in keys(sentence)}
    targets.update(k for panel in parts.values() for row in panel for k in keys(row[1]))
    for name, result in sorted(
        chapters(source, archive=archive, parse=rows, only_unused=True).items()
    ):
        book = {7: "judges", 39: "malachi"}[int(name[:2])]
        parts[book].extend(row for row in result if targets.isdisjoint(keys(row[1])))
    earlier = read(V3.parent / "hebrew-expanded/he.expanded-source.json")
    check(set(parts) == set(earlier["partitions"]), "unexpected partition set")
    summary = {"source": source["revision"], "partitions": {}}
    for key, panel in parts.items():
        check(
            write_partition(
                Path(f"he.expanded-{key}.jsonl"), [row[:5] for row in panel]
            )
            == earlier["partitions"][key]["sha256"],
            f"frozen projection changed: {key}",
        )
        out = Path(f"he.clitics-{key}.jsonl")
        sha = write_partition(
            out, [row[:6] for row in panel] if args.morphology else panel
        )
        all_words = [part for row in panel for part in row[5]]
        ready = [part for part in all_words if part is not None]
        stats = summary["partitions"][key] = dict(
            sha256=sha,
            verses=len(panel),
            words=len(all_words),
            literal_words=len(ready),
            split_words=sum(len(part[0]) > 1 for part in ready),
            component_tags=dict(Counter(t for part in ready for t in part[2] if t)),
        )
        print(key, stats, flush=True)
    split = list(split_rows(parts))
    counts = dict(Counter(row[0] for row in split))
    summary["splitter"] = dict(
        sha256=write_partition(Path("he.clitics-splitter.jsonl"), split),
        examples=counts,
    )
    print("splitter", summary["splitter"], flush=True)
    Path("he.clitics-source.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.morphology:
        morph_sha = {
            key: write_partition(
                Path(f"he.clitics-morph-{key}.jsonl"),
                [[row[0], row[6]] for row in parts[key]],
            )
            for key in ("train", "dev")
        }
        Path("he.clitics-morph-source.json").write_text(
            json.dumps(dict(source=source["revision"], partitions=morph_sha), indent=2)
            + "\n"
        )


if __name__ == "__main__":
    main()
