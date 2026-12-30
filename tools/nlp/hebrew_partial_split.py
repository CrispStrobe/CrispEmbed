"""Fit on aligned Hebrew words while preserving the original verse context."""

import argparse
from collections import Counter
import json
from pathlib import Path

import gguf
import numpy as np

from hebrew_clitic_source import split_rows
from hebrew_expanded_source import write_partition
from hebrew_oov_check import retained
from report_refinement import V3, check, digest, read
from train_split import add_to_gguf
from transfer_pos import ROOT

DOCS = V3.parent / "hebrew-clitics"


def prepare(args):
    source = read(DOCS / "source.json")
    partitions = {
        part: retained(
            Path(f"he.clitics-{part}.jsonl"), source["partitions"][part]["sha256"]
        )
        for part in ("train", "dev")
    }
    rows = list(split_rows(partitions, allow_partial=True))
    stats = {part: Counter() for part in partitions}
    for part, _, words, groups, _, _ in rows:
        counts = stats[part]
        counts["verses"] += 1
        counts["words"] += len(words)
        counts["aligned"] += sum(g is not None for g in groups)
        counts["split"] += sum(g is not None and len(g) > 1 for g in groups)
    for part in stats:
        check(
            stats[part]["words"] > stats[part]["aligned"] > 0, "missing partial verses"
        )
    result = dict(sha256=write_partition(args.output, rows), panels=stats)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def pack(args):
    paths = (args.base, args.splitter, args.output, args.receipt)
    check(
        len({path.resolve() for path in paths}) == len(paths), "paths must be distinct"
    )
    catalog = read(ROOT / "examples/wasm-nlp/variants.json")
    expected = catalog["he-biblical-clitics"]["sha256"]
    check(digest(args.base) == expected, "wrong base checkpoint")
    reference = gguf.GGUFReader(args.base)
    writer = gguf.GGUFWriter(args.output, "crisp_nlp_v3")
    for key, field in reference.fields.items():
        if not key.startswith(("GGUF.", "split.")) and key != "general.architecture":
            writer.add_key_value(key, field.contents(), *field.types)
    tensors = [t for t in reference.tensors if not t.name.startswith("split.")]
    for tensor in tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    add_to_gguf(writer, args.splitter)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    split_names = {"split.table", "split.head", "split.bias"}
    model = gguf.GGUFReader(args.output)
    rules = model.get_field("split.rules")
    check(rules is not None, "missing candidate split rules")
    for rule in rules.contents():
        left, right, before, after, _ = rule.split("\t")
        check(
            before.replace(" ", "") == left and after.replace(" ", "") == right,
            "candidate contains a nonliteral split rule",
        )
    unchanged = []
    split = {}
    for tensor in model.tensors:
        if tensor.name.startswith("split."):
            split[tensor.name] = tensor.tensor_type.name
        else:
            unchanged.append(tensor)
    check(split == dict.fromkeys(split_names, "F32"), "unexpected splitter precision")
    check(
        all(
            a.name == b.name
            and a.tensor_type == b.tensor_type
            and tuple(a.shape) == tuple(b.shape)
            and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8))
            for a, b in zip(tensors, unchanged, strict=True)
        ),
        "non-split tensors changed",
    )
    result = dict(
        base=expected,
        splitter=digest(args.splitter),
        output=digest(args.output),
        bytes=args.output.stat().st_size,
        preserved_tensors=len(tensors),
        splitter_precision=split,
    )
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    projection = commands.add_parser("prepare")
    projection.add_argument("output", type=Path)
    projection.add_argument("receipt", type=Path)
    export = commands.add_parser("pack")
    export.add_argument("base", type=Path)
    export.add_argument("splitter", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("receipt", type=Path)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else pack)(args)


if __name__ == "__main__":
    main()
