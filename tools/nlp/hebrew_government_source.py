"""Project first-party government morphology into literal Hebrew POS drill rows."""

import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
from unicodedata import normalize

from prepare_ud import write_atomic

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs/validation/nlp/hebrew-government/sources.json"
UD_POS = set(
    "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()
)
CLITICS = {"ADP", "CCONJ", "DET", "PART", "PRON", "PUNCT", "SCONJ"}
LEXICAL = UD_POS - CLITICS
MTW = re.compile(r"(\d+)[-–](\d+)")
SENTENCE = re.compile(r"# sent_id\s*=\s*(\d+)\.(\d+)\s*$")


def read_response(path):
    body = path.read_bytes()
    response = json.loads(body)
    if response["success"] is not True:
        raise ValueError(f"{path}: unsuccessful datastore response")
    return response["result"], hashlib.sha256(body).hexdigest()


def read_metadata(path, source):
    data, sha = read_response(path)
    rows = data["records"]
    if (
        data["total"] != source["metadata"]["expected_rows"]
        or len(rows) != data["total"]
    ):
        raise ValueError("the metadata snapshot is incomplete or changed")
    by_doc = {str(r["ID"]): r["SOURCE"].strip() for r in rows}
    if len(by_doc) != len(rows):
        raise ValueError("duplicate document metadata")
    return by_doc, sha


def sentences(records, total):
    marker, tokens, last = None, [], 0
    for row_id, index, form, _, tag, *_ in records:
        last = int(row_id)
        if index.startswith("# sent_id"):
            if marker is not None:
                yield marker, tokens
            match = SENTENCE.fullmatch(index)
            if match is None:
                raise ValueError(f"unrecognized sentence ID: {index}")
            marker, tokens = match.groups(), []
        elif index and not index.startswith("#") and marker is not None:
            tokens.append((index, normalize("NFC", form), tag))
    if marker is not None and last == total:
        yield marker, tokens


def project(tokens, counts):
    groups = []
    remaining = []
    next_id = 1
    for raw_id, form, tag in tokens:
        if not form or form.split() != [form]:
            return None
        match = MTW.fullmatch(raw_id)
        if match:
            first, last = map(int, match.groups())
            if remaining or first != next_id or not first < last:
                return None
            remaining = list(range(first, last + 1))
            groups.append((form, []))
        elif raw_id == str(next_id):
            next_id += 1
            if remaining:
                remaining.pop(0)
                groups[-1][1].append((form, tag))
            else:
                groups.append((form, [(form, tag)]))
        else:
            return None
    if remaining or not groups or len(tokens) > 512:
        return None

    surface, pos, components = [], [], []
    for word, group in groups:
        parts, tags = map(list, zip(*group, strict=True))
        surface.append(word)
        if len(parts) == 1:
            representatives = [0]
        else:
            representatives = [i for i, t in enumerate(tags) if t in LEXICAL]
            counts["multiword"] += 1
        scored = len(representatives) == 1 and tags[representatives[0]] in UD_POS
        pos.append(tags[representatives[0]] if scored else None)
        counts["scored_words"] += int(scored)
        counts["words"] += 1
        literal_split = len(parts) > 1 and "".join(parts) == word
        if literal_split:
            counts["literal_split"] += 1
        if literal_split and scored:
            counts["labeled_literal_split"] += 1
            components.append(
                [
                    parts,
                    parts,
                    [t if t in UD_POS else None for t in tags],
                    representatives[0],
                ]
            )
        else:
            components.append(None)
    return surface, pos, components


def read_pages(paths, total, snapshot):
    hashes, expected = [], 1
    for path in paths:
        data, sha = read_response(path)
        if data["total"] != total or not isinstance(data["records"], str):
            raise ValueError(f"{path}: unexpected datastore snapshot or output format")
        hashes.append(sha)
        for row in csv.reader(StringIO(data["records"])):
            if len(row) != 8 or row[0] != str(expected):
                raise ValueError(f"{path}: expected datastore row {expected}")
            expected += 1
            yield row
    count = expected - 1
    if not 1 <= count <= total:
        raise ValueError("unexpected annotation snapshot size")
    snapshot.update(
        annotation_page_sha256=hashes,
        rows_read=count,
        total_rows=total,
        complete_snapshot=count == total,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("annotation_pages", type=Path, nargs="+")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--reservation",
        dest="selection",
        action="store_const",
        const="reservation_sources",
        help="Project the separate evaluation sources.",
    )
    selection.add_argument(
        "--reranker-audit",
        dest="selection",
        action="store_const",
        const="reranker_audit_sources",
        help="Project the held-out sources for the POS reranker.",
    )
    parser.set_defaults(selection="selected_sources")
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.suffix != ".jsonl":
        parser.error("output must use the .jsonl extension")
    if args.output.exists() or report_path.exists():
        parser.error("output and its receipt must have new paths")
    source = json.loads(MANIFEST.read_text())
    metadata, meta_sha = read_metadata(args.metadata, source)
    total = source["annotations"]["expected_rows"]
    snapshot = {}
    records = read_pages(args.annotation_pages, total, snapshot)
    selected = set(source[args.selection])
    blocked = {
        "reservation_sources": source["selected_sources"],
        "reranker_audit_sources": (
            source["selected_sources"] + source["reservation_sources"]
        ),
    }
    if selected.intersection(blocked.get(args.selection, ())):
        raise ValueError("the evaluation sources overlap the original source selection")
    stats, documents, ids, projected = Counter(), set(), set(), []
    for (doc, number), tokens in sentences(records, total):
        stats["sentences_seen"] += 1
        if metadata.get(doc) not in selected:
            stats["publisher_excluded"] += 1
            continue
        marker = f"{doc}.{number}"
        if marker in ids:
            raise ValueError(f"duplicate sentence: {marker}")
        ids.add(marker)
        values = project(tokens, stats)
        if values is None:
            stats["unsupported_structure"] += 1
            continue
        words, tags, groups = values
        if not any(tags):
            stats["unlabeled_sentence"] += 1
            continue
        documents.add(doc)
        stats["sentences_kept"] += 1
        projected.append(
            json.dumps([marker, words, words, tags, tags, groups], ensure_ascii=False)
            + "\n"
        )
    if not projected:
        raise ValueError("the page selection contains no usable sentences")
    data = "".join(projected).encode("utf-8")
    receipt = dict(
        dataset_id=source["dataset_id"],
        annotation_resource=source["annotations"]["resource_id"],
        metadata_resource=source["metadata"]["resource_id"],
        metadata_sha256=meta_sha,
        **snapshot,
        documents=len(documents),
        statistics=dict(stats),
        output_sha256=hashlib.sha256(data).hexdigest(),
    )
    if args.selection != "selected_sources":
        receipt["reserved_sources"] = sorted(selected)
    write_atomic(args.output, data)
    write_atomic(
        report_path, (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()
    )
    print(receipt)


if __name__ == "__main__":
    main()
