"""Project pinned CoNLL-U data to CrispEmbed's surface-token JSONL format."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


MANIFEST = Path(__file__).with_name("ud_sources.json")
TRAIN_LICENSES = {"CC0-1.0", "CC-BY-4.0", "PDM-1.0"}
OUTPUT_SPLITS = {"train": ("train", "dev"), "eval": ("test",)}
IGNORE = -100
# Label order is the crisp_ar_v2 format contract (tools/arabic_nlp/train.py).
POS = (
    "NOUN VERB ADJ ADP PROPN PRON DET CCONJ ADV NUM PUNCT PART AUX SCONJ X SYM".split()
)
REL = "root nsubj obj case obl amod nmod punct advmod cc conj other".split()
NER = {"O": 0, "PER": 1, "LOC": 2, "GPE": 2, "ORG": 3}
TOKEN_ID = re.compile(r"(?:[1-9][0-9]*(?:-[1-9][0-9]*)?|[0-9]+\.[1-9][0-9]*)")


def blocks(text):
    rows = []
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if not line.strip():
            if rows:
                yield rows
                rows = []
        elif not line.startswith("#"):
            rows.append(line.split("\t"))
    if rows:
        yield rows


def verify_pin(path, data, expected):
    if expected.startswith("git-blob:"):
        header = f"blob {len(data)}\0".encode("ascii")
        if hashlib.sha1(header + data).hexdigest() != expected.removeprefix(
            "git-blob:"
        ):
            raise ValueError(f"{path}: Git blob hash does not match the pinned split")
    elif hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 does not match the pinned split")


def read_pinned(directory, files):
    contents = {}
    for name, expected in files.items():
        path = directory / name
        if path.suffix not in {".conllu", ".biose"} or path.suffix in contents:
            raise ValueError(f"{path}: unexpected or repeated split format")
        data = path.read_bytes()
        verify_pin(path, data, expected)
        contents[path.suffix] = data.decode("utf-8")
    return contents


def ner_label(tag):
    if tag == "O":
        return NER["O"]
    # BIOSE prefixes encode boundaries the model does not predict. Nested
    # annotations can contribute a label when exactly one supported type remains.
    classes = set()
    for item in tag.split("|"):
        prefix, _, entity = item.partition("-")
        if prefix in {"B", "I", "S", "E"} and entity in NER and entity != "O":
            classes.add(NER[entity])
    return next(iter(classes)) if len(classes) == 1 else IGNORE


def surface(rows, biose, counts):
    words = []
    owner = {}
    syntax = []
    for row in rows:
        if len(row) != 10 or not TOKEN_ID.fullmatch(row[0]):
            raise ValueError("invalid CoNLL-U row")
        token, form = row[:2]
        if "." in token:
            continue
        if "-" in token:
            first, last = map(int, token.split("-"))
            if not first < last or any(i in owner for i in range(first, last + 1)):
                raise ValueError("invalid multiword token range")
            for i in range(first, last + 1):
                owner[i] = len(words)
        else:
            i = int(token)
            syntax.append(row)
            if i in owner:
                continue
            owner[i] = len(words)
        words.append(form)
    if set(owner) != {int(row[0]) for row in syntax} or len(owner) != len(syntax):
        raise ValueError("invalid CoNLL-U word IDs")
    if not 1 <= len(words) <= 512 or any(form.split() != [form] for form in words):
        counts["unsupported_surface"] += 1
        return None

    aligned = biose is not None and [row[1] for row in syntax] == [
        row[0] for row in biose
    ]
    if biose is not None:
        counts["ner_aligned" if aligned else "ner_unaligned"] += 1
    arcs = [[] for _ in words]
    entities = [set() for _ in words]
    for j, row in enumerate(syntax):
        index = owner[int(row[0])]
        if aligned:
            entities[index].add(ner_label(biose[j][1]))
        if row[6] == "_":
            continue
        governor = int(row[6])
        head = owner[governor] if governor else IGNORE
        if index == head:
            continue
        pos = POS.index(row[3]) if row[3] in POS else IGNORE
        relation = row[7].partition(":")[0]
        rel = (
            IGNORE
            if relation == "_"
            else REL.index(relation if relation in REL else "other")
        )
        arcs[index].append((pos, rel, head))
    labels = []
    for candidates, tags in zip(arcs, entities):
        pos, rel, head = candidates[0] if len(candidates) == 1 else (IGNORE,) * 3
        ner = next(iter(tags)) if len(tags) == 1 else IGNORE
        labels.append([pos, rel, ner, head])
    return words, labels


def project(contents, counts):
    sentences = list(blocks(contents[".conllu"]))
    annotations = [None] * len(sentences)
    if ".biose" in contents:
        biose = list(blocks(contents[".biose"]))
        if any(len(row) != 2 for sentence in biose for row in sentence):
            raise ValueError("invalid BIOSE row")
        if len(biose) == len(sentences):
            annotations = biose
        else:
            counts["ner_unaligned"] = len(sentences)
    for sentence, annotation in zip(sentences, annotations):
        counts["source_sentences"] += 1
        payload = surface(sentence, annotation, counts)
        if payload is not None:
            words, labels = payload
            counts["emitted_sentences"] += 1
            counts["emitted_tokens"] += len(words)
            counts["ner_labeled_tokens"] += sum(row[2] != IGNORE for row in labels)
            counts["ner_entity_tokens"] += sum(row[2] > 0 for row in labels)
            yield words, labels


def prepare(mode, source_id, directory):
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if source_id not in sources:
        raise ValueError(f"unknown source: {source_id}")
    source = sources[source_id]
    if mode == "train" and source["license"] not in TRAIN_LICENSES:
        raise ValueError(f"{source_id} is evaluation-only")
    splits = OUTPUT_SPLITS[mode]
    if not all(split in source["splits"] for split in splits):
        raise ValueError(f"{source_id} has no pinned {' and '.join(splits)} data")

    lines = []
    reports = {}
    inputs = {}
    for split in splits:
        files = source["splits"][split]
        contents = read_pinned(directory, files)
        counts = Counter()
        for words, labels in project(contents, counts):
            lines.append(
                json.dumps([split, source_id, words, labels], ensure_ascii=False)
            )
        if not counts["emitted_sentences"]:
            raise ValueError(f"{source_id} {split} produced no usable sentences")
        reports[split] = dict(counts)
        inputs[split] = files
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    receipt = {key: value for key, value in source.items() if key != "splits"}
    receipt.update(
        source=source_id,
        mode=mode,
        inputs=inputs,
        projection="surface-v1",
        output_sha256=hashlib.sha256(payload).hexdigest(),
        counts=reports,
    )
    return payload, receipt


def write_atomic(path, data):
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=OUTPUT_SPLITS)
    parser.add_argument("source")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".jsonl":
        parser.error("output must end in .jsonl")
    try:
        payload, receipt = prepare(args.mode, args.source, args.input_dir)
        receipt_path = args.output.with_name(args.output.name + ".receipt.json")
        write_atomic(args.output, payload)
        write_atomic(
            receipt_path, (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
