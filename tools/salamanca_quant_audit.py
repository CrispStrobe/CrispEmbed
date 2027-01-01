#!/usr/bin/env python3
"""Audit the stored types and payloads of a crispembed-quantize result."""

import argparse
from collections import Counter
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import sys

from gguf import GGML_QUANT_SIZES, GGUFReader, GGMLQuantizationType


CHUNK_SIZE = 1024 * 1024


def digest_range(stream, offset, size):
    stream.seek(offset)
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = stream.read(min(remaining, CHUNK_SIZE))
        if not block:
            raise ValueError(f"Truncated tensor payload at byte {offset}")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def inventory(path):
    reader = GGUFReader(path, "r")
    field = reader.get_field("general.architecture")
    architecture = field.contents() if field is not None else None
    if not isinstance(architecture, str) or not architecture:
        raise ValueError(f"{path.name}: no named architecture")
    size = path.stat().st_size
    tensors = {}
    with path.open("rb") as stream:
        file_digest = digest_range(stream, 0, size)
        for tensor in reader.tensors:
            name = tensor.name
            start = int(tensor.data_offset)
            length = int(tensor.n_bytes)
            if name in tensors or start < 0 or length <= 0 or start + length > size:
                raise ValueError(f"{path.name}: invalid tensor {name}")
            tensors[name] = {
                "shape_ggml": [int(value) for value in tensor.shape],
                "type": tensor.tensor_type.name,
                "elements_per_block": GGML_QUANT_SIZES[tensor.tensor_type][0],
                "bytes": length,
                "sha256": digest_range(stream, start, length),
            }
    if not tensors:
        raise ValueError(f"{path.name}: no tensors")
    return {
        "name": path.name,
        "bytes": size,
        "sha256": file_digest,
        "architecture": architecture,
        "tensors": tensors,
    }


def check_rules(before, after, required_types, keep_exact):
    failures = []
    for glob, expected in required_types:
        names = [name for name in after if fnmatchcase(name, glob)]
        if not names:
            failures.append({"reason": "unmatched-precision-rule", "glob": glob})
        for name in names:
            actual = after[name]["type"]
            if actual != expected:
                row = after[name]["shape_ggml"][0]
                block = GGML_QUANT_SIZES[GGMLQuantizationType[expected]][0]
                failures.append(
                    {
                        "reason": "wrong-type",
                        "name": name,
                        "expected": expected,
                        "actual": actual,
                        "row_width": row,
                        "expected_block_elements": block,
                        "row_aligned": row % block == 0,
                    }
                )
    for glob in keep_exact:
        names = [name for name in before if fnmatchcase(name, glob)]
        if not names:
            failures.append({"reason": "unmatched-payload-rule", "glob": glob})
        for name in names:
            if before[name] != after.get(name):
                failures.append({"reason": "changed-protected-tensor", "name": name})
    return failures


def audit(source, candidate, required_types=(), keep_exact=()):
    baseline, result = inventory(source), inventory(candidate)
    before, after = baseline.pop("tensors"), result.pop("tensors")
    failures = check_rules(before, after, required_types, keep_exact)
    if baseline["architecture"] != result["architecture"]:
        failures.append({"reason": "wrong-architecture"})
    events = Counter()
    tensors = []
    for name in sorted(before.keys() | after.keys()):
        a, b = before.get(name), after.get(name)
        if a is None:
            failures.append({"reason": "unexpected-tensor", "name": name})
        elif b is None:
            failures.append({"reason": "missing-tensor", "name": name})
        else:
            events[f"{a['type']}->{b['type']}"] += 1
            if a["shape_ggml"] != b["shape_ggml"]:
                failures.append({"reason": "changed-shape", "name": name})
        tensors.append({"name": name, "source": a, "candidate": b})
    return {
        "schema": "crispembed.salamanca-quant-audit.v1",
        "source": baseline,
        "candidate": result,
        "transitions": dict(sorted(events.items())),
        "required_types": [dict(glob=glob, type=kind) for glob, kind in required_types],
        "keep_exact": list(keep_exact),
        "failures": failures,
        "tensors": tensors,
    }


def type_rule(value):
    glob, sep, kind = value.partition("=")
    kind = kind.upper()
    if not sep or not glob or kind not in GGMLQuantizationType.__members__:
        raise argparse.ArgumentTypeError("Expected GLOB=GGML_TYPE")
    return glob, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument(
        "--expect-type",
        metavar="GLOB=TYPE",
        type=type_rule,
        action="append",
        default=[],
    )
    parser.add_argument("--keep-exact", metavar="GLOB", action="append", default=[])
    args = parser.parse_args()
    if args.receipt.resolve() in (args.source.resolve(), args.candidate.resolve()):
        parser.error("Write the receipt to a separate file")
    record = audit(args.source, args.candidate, args.expect_type, args.keep_exact)
    with args.receipt.open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    print(
        json.dumps({"tensors": len(record["tensors"]), "failures": record["failures"]})
    )
    return int(bool(record["failures"]))


if __name__ == "__main__":
    sys.exit(main())
