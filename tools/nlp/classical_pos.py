"""Generate identity-group UPOS expansions for Ancient Greek and Latin.

Input rows are [split, domain, forms, upos_or_null] in <lang>.raw.
Output rows are [split, domain, forms, expansions, indices, tags].
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import stanza

from expand_train import PRIORITY, signature
from pos_audit import PACKS


SOURCE = {"grc": "perseus", "la": "ittb"}
UD_POS = frozenset(
    "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()
)


def read_raw(data, path):
    for line_no, line in enumerate(data.splitlines(), 1):
        split, domain, forms, gold = json.loads(line)
        if split not in PRIORITY:
            raise ValueError(f"{path}:{line_no}: unknown split {split!r}")
        if gold is not None and (
            not isinstance(gold, list)
            or len(gold) != len(forms)
            or any(tag is not None and tag not in UD_POS for tag in gold)
        ):
            raise ValueError(f"{path}:{line_no}: invalid gold UPOS labels")
        yield split, domain, forms, gold if gold is not None else [None] * len(forms)


def blocked_signatures(paths, target, language):
    blocked, inputs = set(), []
    for path in paths:
        if path.resolve() == target.resolve():
            raise ValueError(f"{path}: exclusion data cannot be the output")
        data = path.read_bytes()
        for line_no, line in enumerate(data.splitlines(), 1):
            split, _, forms, *_ = json.loads(line)
            if split != "test":
                raise ValueError(f"{path}:{line_no}: expected test rows")
            blocked.add(signature(forms, language))
        inputs.append({"path": str(path), "sha256": hashlib.sha256(data).hexdigest()})
    return blocked, inputs


def select(rows, language, blocked, counts):
    seen = set()
    rows.sort(
        key=lambda row: (PRIORITY[row[0]], -sum(tag is not None for tag in row[3]))
    )
    for split, domain, forms, gold in rows:
        count = counts[split]
        count["input"] += 1
        if not 1 <= len(forms) <= 512 or any(
            form.split() != [form] or "\0" in form for form in forms
        ):
            count["invalid_surface"] += 1
            continue
        key = signature(forms, language)
        if not all(key):
            count["invalid_surface"] += 1
            continue
        if key in blocked:
            count["external_overlap"] += 1
            continue
        if key in seen:
            count["duplicate"] += 1
            continue
        seen.add(key)
        yield split, domain, forms, gold


def fill_tags(rows, language, processors, batch_size):
    needs_pos = [i for i, row in enumerate(rows) if None in row[3]]
    if not needs_pos:
        return
    pipe = stanza.Pipeline(
        language,
        package=None,
        processors=processors,
        tokenize_pretokenized=True,
        download_method=None,
        verbose=False,
    )
    for first in range(0, len(needs_pos), batch_size):
        indices = needs_pos[first : first + batch_size]
        doc = pipe([rows[i][2] for i in indices])
        for index, sentence in zip(indices, doc.sentences, strict=True):
            _, _, forms, gold = rows[index]
            if [word.text for word in sentence.words] != forms:
                raise ValueError("Stanza changed pretokenized surface forms")
            for j, word in enumerate(sentence.words):
                if gold[j] is None:
                    if word.upos not in UD_POS:
                        raise ValueError(f"Stanza emitted invalid UPOS {word.upos!r}")
                    gold[j] = word.upos


def source_receipt(raw_path, digest):
    path = raw_path.with_name(raw_path.name + ".receipt.json")
    if not path.is_file():
        return None
    data = path.read_bytes()
    receipt = json.loads(data)
    if receipt.get("output_sha256", digest) != digest:
        raise ValueError(f"{path}: source receipt digest differs from {raw_path}")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "attribution": receipt,
    }


def run(args):
    if stanza.__version__.split(".")[:2] != ["1", "11"]:
        raise ValueError(f"Stanza 1.11 is required, found {stanza.__version__}")
    language = args.language
    raw_path = args.data / f"{language}.raw"
    target = args.out or args.data / f"{language}.expand.jsonl"
    if target.resolve() == raw_path.resolve():
        raise ValueError(f"{target}: output cannot overwrite the raw input")
    raw = raw_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    blocked, exclusions = blocked_signatures(args.exclude, target, language)
    counts = {split: Counter() for split in PRIORITY}
    selected = list(select(list(read_raw(raw, raw_path)), language, blocked, counts))
    if not any(row[0] == "train" for row in selected):
        raise ValueError("No train rows produced")
    for split, _, forms, gold in selected:
        gold_count = sum(tag is not None for tag in gold)
        counts[split]["gold_tokens"] += gold_count
        counts[split]["silver_tokens"] += len(forms) - gold_count

    package = PACKS[SOURCE[language]]
    processors = {"tokenize": package, "pos": package + "_nocharlm"}
    receipt = {
        "language": language,
        "input_sha256": digest,
        "raw_source": source_receipt(raw_path, digest),
        "external_exclusions": exclusions,
        "stanza_version": stanza.__version__,
        "processors": processors,
        "counts": counts,
    }
    fill_tags(selected, language, processors, args.batch_size)

    receipt_path = target.with_name(target.name + ".receipt.json")
    with TemporaryDirectory(prefix=".classical-pos-", dir=target.parent) as temp:
        draft = Path(temp) / "rows"
        output_hash = hashlib.sha256()
        with draft.open("wb") as stream:
            for split, domain, forms, tags in selected:
                counts[split]["output"] += 1
                counts[split]["surfaces"] += len(forms)
                row = [
                    split,
                    domain,
                    forms,
                    [[form] for form in forms],
                    [0] * len(forms),
                    tags,
                ]
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                stream.write(line)
                output_hash.update(line)
        receipt["output_sha256"] = output_hash.hexdigest()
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
    parser.add_argument(
        "--exclude", type=Path, action="append", default=[], help="test-only JSONL"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
