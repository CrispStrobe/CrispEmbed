"""Project pinned MACULA Hebrew morphology to unambiguous surface POS."""

from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from eval_spans import dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, keys

SOURCE = Path(__file__).with_name("hebrew_biblical_sources.json")
ID = "{http://www.w3.org/XML/1998/namespace}id"
LETTER = re.compile(r"[\u05d0-\u05ea]")
POINTED = re.compile(r"[\u05d0-\u05ea\u05b0-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")


def word_tag(morphs):
    tags = []
    for morph in morphs:
        if morph.startswith("Np"):
            tag = "PROPN"
        elif morph.startswith("Nc"):
            tag = "NOUN"
        elif morph.startswith("Aa"):
            tag = "ADJ"
        elif morph.startswith(("Ac", "Ao")):
            tag = "NUM"
        elif morph.startswith("V") and len(morph) > 2 and morph[2] not in "rs":
            tag = "VERB"
        elif morph == "D":
            tag = "ADV"
        elif morph.startswith("P"):
            tag = "PRON"
        else:
            continue
        tags.append(tag)
    if len(tags) == 1:
        return tags[0]
    if not tags and morphs == ["R"]:
        return "ADP"
    return None


def verses(root, *, label=None):
    nodes = sorted(root.iter("w"), key=lambda node: node.attrib[ID])
    check(len({node.attrib[ID] for node in nodes}) == len(nodes), "duplicate morph ID")
    for verse, items in groupby(nodes, key=lambda n: n.attrib["ref"].split("!")[0]):
        bare, pointed, tags = [], [], []
        for _, group in groupby(items, key=lambda n: n.attrib["ref"]):
            units = list(group)
            if any(unit.get("lang") != "H" for unit in units):
                break
            original = "".join(unit.attrib["unicode"] for unit in units)
            text = "".join(LETTER.findall(original))
            marks = "".join(POINTED.findall(original))
            if not text:
                break
            bare.append(text)
            pointed.append(marks)
            morphs = [unit.attrib["morph"] for unit in units]
            tags.append(word_tag(morphs) if label is None else label(morphs, text))
        else:
            if len(bare) >= 3 and any(tags):
                yield verse, bare, pointed, tags


def get(pin, folder, name, record):
    path = folder / name
    if not path.exists():
        url = f'https://raw.githubusercontent.com/{pin["repository"]}/{pin["revision"]}/WLC/lowfat/{name}'
        with urlopen(url, timeout=90) as response:
            data = response.read(record["size"] + 1)
    else:
        data = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    check(len(data) == record["size"] and blob == record["git_blob"], f"wrong MACULA file {name}")
    if not path.exists():
        path.write_bytes(data)
    return ET.fromstring(data)


def exclusions():
    source = Path("he.soft.jsonl")
    check(digest(source) == read(V3.parent / "distilled/distillation.json")["he"]["input"],
          "wrong Hebrew POS source")
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)[2]
    knesset = read(MANIFEST)["iahlt-knesset"]
    for part in ("dev", "test"):
        text = read_pinned(Path("data"), knesset["splits"][part])[".conllu"]
        for row in dataset(text)[0]:
            yield row.forms
    for row in inputs(read(SOURCES)["he_htb"], Path("data"))[0]:
        yield row.forms


def main():
    pin = read(SOURCE)
    folder = Path("macula")
    folder.mkdir(exist_ok=True)
    by_part = {part: [] for part in ("train", "dev", "test")}
    for name, record in pin["files"].items():
        by_part[record["part"]].extend(verses(get(pin, folder, name, record)))
    blocked = {key for words in exclusions() for key in keys(words)}
    for _, words, _, _ in by_part["dev"] + by_part["test"]:
        blocked.update(keys(words))
    kept = {part: [] for part in by_part}
    for ref, bare, pointed, tags in by_part["train"]:
        fingerprint = set(keys(bare))
        if fingerprint.isdisjoint(blocked):
            kept["train"].append([ref, bare, pointed, tags])
            blocked.update(fingerprint)
    # Reserve both books in full. Screening of test against training is independent
    # of format because every verse has the same normalized base letters.
    for part in ("dev", "test"):
        kept[part] = by_part[part]
    report = dict(source=pin, sha256={}, partitions={})
    for part, rows in kept.items():
        check(rows, f"empty MACULA {part}")
        path = Path("he.biblical-" + part + ".jsonl")
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
        report["sha256"][part] = digest(path)
        report["partitions"][part] = dict(
            verses=len(rows), eligible=len(by_part[part]), tokens=sum(len(r[1]) for r in rows),
            tags=dict(Counter(tag for r in rows for tag in r[3] if tag)))
    Path("he.biblical-source.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["partitions"], flush=True)


if __name__ == "__main__":
    main()
