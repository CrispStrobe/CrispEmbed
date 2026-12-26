"""Generate surface expansions using Stanza 1.11 and optional pinned Hebrew gold.

Rows are [split, domain, forms, expansions, indices, tags]. Each index is
zero-based within the corresponding expansion. Use only train rows for fitting.
--components appends per-group UPOS lists for training rows only.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

import stanza

from pos_audit import PACKS
from prepare_ud import MANIFEST, blocks, verify_pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arabic_nlp"))
from fit import normalized


SOURCE = {"ar": "padt", "he": "iahlt-knesset", "fa": "perdt"}
PRIORITY = {"test": 0, "dev": 1, "train": 2}


class Word(NamedTuple):
    id: int
    text: str
    upos: str
    head: int


def select(groups):
    expansions, indices, tags = [], [], []
    for group in groups:
        if not group or any(w.text.split() != [w.text] or not w.upos for w in group):
            return None
        ids = {w.id for w in group}
        representative = next((i for i, w in enumerate(group) if w.head not in ids), 0)
        expansions.append([w.text for w in group])
        indices.append(representative)
        tags.append(group[representative].upos)
    return expansions, indices, tags, [[w.upos for w in group] for group in groups]


def predict(doc, forms):
    # Match the grouping and external-head rule in pos_segment.py.
    if len(doc.sentences) != 1:
        return None
    groups, ends = [[] for _ in forms], []
    offset = 0
    for form in forms:
        ends.append(offset + len(form))
        offset = ends[-1] + 1
    i = 0
    for token in doc.sentences[0].tokens:
        while i < len(forms) and token.start_char >= ends[i]:
            i += 1
        if i == len(forms) or token.end_char > ends[i]:
            return None
        groups[i].extend(token.words)
    return select(groups)


def gold_sentence(rows):
    forms, groups = [], []
    owners = {}
    for row in rows:
        token, form = row[:2]
        if "." in token:
            continue
        if "-" in token:
            start, end = map(int, token.split("-"))
            owners.update((i, len(forms)) for i in range(start, end + 1))
            forms.append(form)
            groups.append([])
            continue
        word_id = int(token)
        owner = owners.get(word_id)
        if owner is None:
            owner = len(forms)
            forms.append(form)
            groups.append([])
        groups[owner].append(
            Word(word_id, form, row[3], int(row[6]) if row[6] != "_" else -1)
        )
    return forms, select(groups)


def pinned_hebrew(directory):
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))[SOURCE["he"]]
    inputs = {}
    labelled = []
    heldout = []
    for split in PRIORITY:
        for name, pin in source["splits"][split].items():
            if not name.endswith(".conllu"):
                continue
            path = directory / name
            if split == "test" and not path.is_file():
                continue
            data = path.read_bytes()
            verify_pin(path, data, pin)
            inputs[name] = hashlib.sha256(data).hexdigest()
            for rows in blocks(data.decode("utf-8")):
                forms, payload = gold_sentence(rows)
                if split == "test":
                    heldout.append(forms)
                else:
                    labelled.append((split, SOURCE["he"], forms, payload, True))
    return (
        labelled,
        heldout,
        {
            "repository": source["repository"],
            "revision": source["revision"],
            "credit": source["credit"],
            "license": source["license"],
            "inputs_sha256": inputs,
            "used_test_as_exclusion": bool(heldout),
        },
    )


def raw_rows(data):
    for line in data.splitlines():
        split, domain, forms, _ = json.loads(line)
        yield split, domain, forms, None, False


def signature(forms, language):
    return tuple(normalized(word, language) for word in forms)


def processor_config(language):
    pack = PACKS[SOURCE[language]]
    stem = "combined" if language == "he" else pack
    return dict(
        tokenize="combined_nocharlm" if language == "he" else stem,
        mwt=stem,
        pos=pack + "_nocharlm",
        lemma=stem + "_nocharlm",
        depparse=stem + "_nocharlm",
    )


def run(args):
    if stanza.__version__.split(".")[:2] != ["1", "11"]:
        raise ValueError(f"Stanza 1.11 is required, found {stanza.__version__}")
    language = args.language
    raw_path = args.data / f"{language}.raw"
    target = args.out or args.data / f"{language}.expand.jsonl"
    if target.resolve() == raw_path.resolve():
        raise ValueError(f"{target}: output cannot overwrite the raw input")
    raw_data = raw_path.read_bytes()
    receipt = {
        "language": language,
        "input_sha256": hashlib.sha256(raw_data).hexdigest(),
    }
    counts = {split: Counter() for split in PRIORITY}
    rows = list(raw_rows(raw_data))
    heldout = []
    if args.gold_he:
        gold, heldout, receipt["gold_he"] = pinned_hebrew(args.gold_he)
        rows.extend(gold)
    receipt["external_exclusions"] = []
    for path in args.exclude:
        if path.resolve() == target.resolve():
            raise ValueError(f"{path}: exclusion data cannot be the output")
        data = path.read_bytes()
        for line in data.splitlines():
            split, _, forms, *_ = json.loads(line)
            if split != "test":
                raise ValueError(f"{path}: expected test rows")
            heldout.append(forms)
        receipt["external_exclusions"].append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    blocked = {signature(forms, language) for forms in heldout}
    seen = set()
    selected, silver = [], []
    for split, domain, forms, payload, is_gold in sorted(
        rows, key=lambda row: (PRIORITY[row[0]], not row[4])
    ):
        count = counts[split]
        count["input"] += 1
        if not 1 <= len(forms) <= 512 or any(form.split() != [form] for form in forms):
            count["invalid_surface"] += 1
            continue
        key = signature(forms, language)
        if not all(key):
            count["invalid_surface"] += 1
            continue
        if key in blocked and split != "test":
            count["external_overlap"] += 1
            continue
        if key in seen:
            count["duplicate"] += 1
            continue
        seen.add(key)
        index = len(selected)
        selected.append((split, domain, forms, payload, is_gold))
        if not is_gold:
            silver.append(index)
    del rows, seen, raw_data

    processors = processor_config(language)
    if silver:
        pipe = stanza.Pipeline(
            language,
            package=None,
            processors=processors,
            tokenize_no_ssplit=True,
            download_method=None,
            verbose=False,
        )
        for first in range(0, len(silver), args.batch_size):
            if first % (args.batch_size * 20) == 0:
                print(f"{language} {first}/{len(silver)}", file=sys.stderr, flush=True)
            indices = silver[first : first + args.batch_size]
            docs = pipe.bulk_process([" ".join(selected[i][2]) for i in indices])
            for i, doc in zip(indices, docs, strict=True):
                split, domain, forms, _, is_gold = selected[i]
                selected[i] = split, domain, forms, predict(doc, forms), is_gold

    receipt_path = target.with_name(target.name + ".receipt.json")
    with TemporaryDirectory(prefix=".expanded-", dir=target.parent) as temp:
        draft = Path(temp) / "rows"
        digest = hashlib.sha256()
        with draft.open("wb") as stream:
            for split, domain, forms, payload, is_gold in selected:
                count = counts[split]
                if payload is None:
                    count["unprojectable"] += 1
                    continue
                count["gold" if is_gold else "silver"] += 1
                count["surfaces"] += len(forms)
                count["split_surfaces"] += sum(len(words) > 1 for words in payload[0])
                row = [split, domain, forms, *payload[:3]]
                if args.components and split == "train":
                    row.append(payload[3])
                    count["component_labels"] += sum(map(len, payload[3]))
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
        if not (counts["train"]["silver"] or counts["train"]["gold"]):
            raise ValueError("No train rows produced")
        receipt.update(
            stanza_version=stanza.__version__,
            processors=processors,
            counts=counts,
            output_sha256=digest.hexdigest(),
        )
        draft_receipt = Path(temp) / "receipt"
        draft_receipt.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        draft.replace(target)
        draft_receipt.replace(receipt_path)
    print(json.dumps(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=SOURCE)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--components", action="store_true")
    parser.add_argument(
        "--gold-he", type=Path, help="directory with pinned Knesset CoNLL-U"
    )
    parser.add_argument(
        "--exclude", type=Path, action="append", default=[], help="test-only JSONL"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.components and args.out is None:
        parser.error("--components requires a separate --out path")
    if args.gold_he and args.language != "he":
        parser.error("--gold-he requires language he")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
