"""Prepare the historical specialist's work split and verified modern replay."""

from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import urlopen

from eval_spans import COMMENT, dataset, project_tags
from hebrew_clitic_eval import BOOKS
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_historical_source import SHA, URL, bare, fingerprints, literal_groups
from prepare_ud import MANIFEST, TRAIN_LICENSES, blocks, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs

HISTORICAL = V3.parent / "hebrew-clitics" / "historical-validation.json"
DEV_WORK = "ספר_החינוך"


def sentence(rows, name):
    projected = project_tags(rows, Counter())
    if not projected:
        return None
    original, targets = projected
    forms = [bare(w) for w in original]
    if not all(forms) or not any(targets):
        return None
    groups = literal_groups(rows, forms, lambda tag: tag)
    return [name, forms, forms, targets, targets, groups]


def prepare_historical():
    manifest = read(HISTORICAL)["source"]
    accepted = {
        row[0]: (part, row)
        for part, spec in manifest["partitions"].items()
        for row in prepare(Path(f"he.historical-{part}.jsonl"), spec)
    }
    source = Path("he_postrab-ud.conllu")
    if not source.exists():
        with urlopen(URL, timeout=30) as f:
            source.write_bytes(f.read())
    check(digest(source) == SHA, "unexpected PostRab original source")
    gold = {"train": [], "dev": [], "test": []}
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", source.read_text(encoding="utf-8")):
        comments = dict(
            (m[1], m[2]) for line in block.splitlines() if (m := COMMENT.match(line))
        )
        for rows in blocks(block):
            work = comments["source"]
            key = f"{work}/{comments['sent_id']}"
            if key not in accepted:
                continue
            part, previous = accepted.pop(key)
            row = sentence(rows, key)
            check(
                row is not None and row[1] == previous[1] and row[3] == previous[3],
                f"historical projection changed: {key}",
            )
            if work == DEV_WORK:
                check(part == "train", "development work in test")
                part = "dev"
            gold[part].append(row)
    check(not accepted and all(gold.values()), "incomplete historical work split")
    return gold, manifest


def modern_rows(gold):
    manifest = read(MANIFEST)["iahlt-knesset"]
    check(manifest["license"] in TRAIN_LICENSES, "Knesset replay license is invalid")
    forbidden = {
        key
        for part in ("dev", "test")
        for row in gold[part]
        for key in fingerprints(row[1])
    }
    biblical = read(V3.parent / "hebrew-clitics/source.json")["partitions"]
    for book in BOOKS:
        for row in prepare(Path(f"he.clitics-{book}.jsonl"), biblical[book]):
            forbidden.update(fingerprints(row[1]))
    for part in ("dev", "test"):
        evaluation = read_pinned(Path("data"), manifest["splits"][part])[".conllu"]
        for row in dataset(evaluation)[0]:
            forbidden.update(fingerprints(row.forms))
    for row in inputs(read(SOURCES)["he_htb"], Path("data"))[0]:
        forbidden.update(fingerprints(row.forms))
    data = read_pinned(Path("data"), manifest["splits"]["train"])[".conllu"]
    result = []
    overlap = 0
    for i, rows in enumerate(blocks(data)):
        row = sentence(rows, f"knesset/{i}")
        if row is None:
            continue
        token_keys = set(fingerprints(row[1]))
        if token_keys & forbidden:
            overlap += 1
        else:
            result.append(row)
    check(len(result) >= 500, "insufficient screened modern replay")
    return result, dict(
        license=manifest["license"],
        pinned=manifest["splits"]["train"],
        excluded_overlap=overlap,
    )


def main():
    gold, manifest = prepare_historical()
    gold["modern"], modern = modern_rows(gold)
    receipt = dict(
        historical_source_sha256=manifest["source_sha256"],
        development_work=DEV_WORK,
        modern=modern,
        partitions={},
    )
    for part, rows in gold.items():
        name = Path(f"he.specialist-{part}.jsonl")
        receipt["partitions"][part] = dict(
            sha256=write_partition(name, rows),
            verses=len(rows),
            words=sum(len(row[1]) for row in rows),
            targets=sum(t is not None for row in rows for t in row[4]),
            literal_words=sum(g is not None for row in rows for g in row[5]),
        )
    Path("he.specialist-source.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    )
    print(receipt["partitions"], flush=True)


if __name__ == "__main__":
    main()
