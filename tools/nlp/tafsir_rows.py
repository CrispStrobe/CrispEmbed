"""Align Tafsir Center word analyses by verse and position. Never infer UD labels."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request

SOURCES = Path(__file__).with_name("tafsir_sources.json")
BASE = "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/"
ENTRY = re.compile(r"(\d+)\. (\S+) (?:\[([^\]]+)\] )?(.+)")
MARKS = re.compile("[ً-ْ]")


def load(folder, item):
    name = item["id"].split("/")[1]
    if item["licence"] != "CC-BY-4.0" or item["source"] != "tafsir-center":
        raise ValueError(f"unapproved source {name}")
    path = folder / (name + ".csv")
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(BASE + item["revision"] + "/" + item["path"], timeout=120) as r:
            data = r.read(item["bytes"] + 1)
    if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"wrong source {name}")
    if not path.exists():
        path.write_bytes(data)
    csv.field_size_limit(16 * 1024 * 1024)
    for row in csv.reader(io.StringIO(data.decode("utf-8-sig"))):
        ref, text = row
        yield ref, text


def parse(text):
    entries = []
    for pos, part in enumerate(text.split(" • "), 1):
        m = ENTRY.fullmatch(part)
        if not m or int(m[1]) != pos:
            return []
        entries.append((m[2], m[3], m[4]))
    return entries


def align(folder, rows, out):
    sources = {}
    for name in ("morphology", "word-syntax"):
        pairs = list(load(folder, rows[name]))
        table = dict(pairs)
        if len(pairs) != len(table) or len(table) != 6236:
            raise ValueError("verse coverage changed")
        sources[name] = table
    morphology, syntax = sources.values()
    if morphology.keys() != syntax.keys():
        raise ValueError("unmatched verse IDs")
    stats = Counter()
    seen = set()
    for ref, text in morphology.items():
        a, b = parse(text), parse(syntax[ref])
        if not a or not b:
            stats["unparsed"] += 1
            continue
        if [x[:2] for x in a] != [y[:2] for y in b]:
            stats["unaligned"] += 1
            continue
        words = []
        for (form, key, analysis), (_, _, grammar) in zip(a, b, strict=True):
            words.append(dict(form=form, index_term=key, morphology=analysis, syntax=grammar))
            stats["marked"] += bool(MARKS.search(form))
            stats["words"] += 1
            seen.add(form)
        stats["verses"] += 1
        if out:
            print(json.dumps(dict(ref=ref, words=words), ensure_ascii=False), file=out)
    stats["unique_spellings"] = len(seen)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    records = json.loads(SOURCES.read_text())
    rows = {r["id"].split("/")[1]: r for r in records}
    if len(rows) != len(records):
        raise ValueError("source collision")
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            stats = align(args.folder, rows, out)
    else:
        stats = align(args.folder, rows, None)
    if not stats["verses"]:
        raise ValueError("no aligned passages")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
