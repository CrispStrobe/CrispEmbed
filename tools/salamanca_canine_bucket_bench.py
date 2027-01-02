#!/usr/bin/env python3
"""Verify Salamanca CANINE's compact-padding dependency prefixes and time the graph."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import tempfile

import gguf
import numpy as np

from salamanca_canine_batch_bench import agreement, digest, run

SEQUENCE = 128
WIDTH = 768
MOLECULES = 32
TRACE_LAYOUT = "dependency-prefix-v1"


def rows_for(stage, counts):
    # The last visible convolution output needs joined positions through
    # visible + 1. That last position gathers the next stride-four molecule.
    molecule = np.minimum((counts + 1) // 4 + 1, MOLECULES - 1)
    if stage in ("embedding", "initial"):
        return np.maximum(molecule * 4, np.minimum(counts + 2, SEQUENCE))
    if stage == "projection":
        return counts
    if stage in ("final", "logits"):
        return np.ones(len(counts), dtype=np.int64)
    if stage == "down" or stage.startswith("molecule."):
        return molecule + 1
    raise ValueError(f"Unknown CANINE stage {stage}")


def retained_prefix(stage, full, counts):
    hidden = 1 if stage == "logits" else WIDTH
    source_rows = (
        1
        if stage in ("final", "logits")
        else MOLECULES
        if stage == "down" or stage.startswith("molecule.")
        else SEQUENCE
    )
    vectors = full.reshape(len(counts), source_rows, hidden)
    limits = rows_for(stage, counts)
    return np.concatenate(
        [case[:length] for case, length in zip(vectors, limits, strict=True)]
    )


def crop_reference(source, destination):
    reader = gguf.GGUFReader(source)
    tensors = {tensor.name: tensor.data for tensor in reader.tensors}
    mask = tensors["attention_mask"].reshape(-1, SEQUENCE)
    counts = mask.sum(axis=1, dtype=np.int64)
    if np.any((np.arange(SEQUENCE) < counts[:, None]) != mask) or np.any(counts < 5):
        raise ValueError("The reference mask is not prefix-padded")
    writer = gguf.GGUFWriter(destination, "salamanca_canine-reference")
    writer.add_string("salamanca_canine.trace", TRACE_LAYOUT)
    for name, tensor in tensors.items():
        values = (
            tensor
            if name in ("input_ids", "attention_mask", "joins")
            else retained_prefix(name, tensor, counts)
        )
        writer.add_tensor(name, np.ascontiguousarray(values))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return counts


def compare_retained_stages(full, compact, counts):
    paths = sorted(compact.glob("*.f32"))
    if len(paths) != 18:
        raise ValueError("Expected 18 native stage dumps")
    stages = {}
    for path in paths:
        name = path.stem
        expected = retained_prefix(
            name, np.fromfile(full / path.name, dtype="<f4"), counts
        )
        actual = np.fromfile(path, dtype="<f4").reshape(expected.shape)
        differences = np.abs(actual - expected)
        error = float(differences.max())
        if not np.isfinite(differences).all() or error > 2e-4:
            raise ValueError(f"Compact stage {name} has maximum absolute drift {error}")
        stages[name] = {
            "rows": expected.shape[0],
            "byte_exact": expected.tobytes() == actual.tobytes(),
            "max_abs": error,
        }
    return stages


def compare_precision(
    args, binary, weight, reference, counts, cosine, absolute, directory
):
    full_dump = directory / "full"
    compact_dump = directory / "compact"
    full_dump.mkdir()
    compact_dump.mkdir()
    full, fixed_stats = run(
        binary,
        weight,
        args.parity_pairs,
        2,
        args.reference,
        cosine,
        absolute,
        dump=full_dump,
    )
    compact, compact_stats = run(
        binary,
        weight,
        args.parity_pairs,
        2,
        reference,
        cosine,
        absolute,
        compact=True,
        dump=compact_dump,
    )
    return {
        "against_fixed": agreement(full, compact),
        "fixed_source_parity": fixed_stats["source_parity"],
        "compact_source_parity": compact_stats["source_parity"],
        "native_retained_stage_comparison": compare_retained_stages(
            full_dump, compact_dump, counts
        ),
    }, compact


def validate_order(binary, weight, path, original, directory):
    lines = path.read_text().splitlines()
    by_id = {line.split("\t", 1)[0]: line for line in lines}
    # Mix long and short inputs in the same graph. A 7-row stream leaves a
    # one-row tail at batch two and a three-row tail at batch four.
    order = (
        "window-059",
        "window-005",
        "window-083",
        "window-058",
        "window-024",
        "window-057",
        "window-082",
    )
    rows = {name: original[name] for name in order}
    pairs = directory / "mixed.tsv"
    pairs.write_text("".join(by_id[name] + "\n" for name in order))
    results = {}
    for size in (1, 2, 4):
        compact, _ = run(binary, weight, pairs, size, compact=True)
        results[str(size)] = agreement(rows, compact)
    pairs.write_text("".join(by_id[name] + "\n" for name in reversed(order)))
    compact, _ = run(binary, weight, pairs, 4, compact=True)
    results["4-reversed"] = agreement(rows, compact, allow_reordering=True)
    return results


def benchmark(binary, weight, path, original, directory):
    arms = {"fixed-1": (1, False), "fixed-2": (2, False), "compact-2": (2, True)}
    quick = directory / "warm.tsv"
    lines = path.read_text().splitlines()
    quick.write_text("\n".join(lines[:4]) + "\n")
    expected = {
        key: original[key] for key in (line.split("\t", 1)[0] for line in lines)
    }
    for size, compact in arms.values():
        run(binary, weight, quick, size, compact=compact)
    repetitions = {name: [] for name in arms}
    names = list(arms)
    for round_index in range(3):
        for name in names[round_index:] + names[:round_index]:
            size, compact = arms[name]
            rows, stats = run(binary, weight, path, size, compact=compact)
            agreement(expected, rows)
            # Peak RSS can include the parity driver's pre-exec address space.
            # Measure memory from a separate process that never loads the taps.
            stats.pop("max_rss_kib")
            repetitions[name].append(stats)
            print(f"timing {name} round {round_index + 1} {stats}", flush=True)
    return {
        name: {
            "runs": rows,
            "median": {
                key: statistics.median(row[key] for row in rows) for key in rows[0]
            },
        }
        for name, rows in repetitions.items()
    }


def predicted_buckets(path, batch):
    def width(count):
        needed = (min((count + 1) // 4 + 1, MOLECULES - 1) + 1) * 4
        return 64 if needed <= 64 else 96 if needed <= 96 else 128

    # Python's len counts Unicode scalar values on these well-formed TSV inputs.
    counts = [
        min(40, len(left)) + min(40, len(right)) + 3
        for _, left, right in (row.split("\t") for row in path.read_text().splitlines())
    ]
    return dict(
        sorted(
            Counter(
                width(max(counts[i : i + batch])) for i in range(0, len(counts), batch)
            ).items()
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "binary",
        "parity_pairs",
        "timing_pairs",
        "reference",
        "f16",
        "q8",
        "output",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = {
        "native_threads": 2,
        "parity_tsv_sha256": digest(args.parity_pairs),
        "timing_tsv_sha256": digest(args.timing_pairs),
        "full_reference_sha256": digest(args.reference),
        "weights": {weight.name: digest(weight) for weight in (args.f16, args.q8)},
        "predicted_buckets": {
            "parity_batch_2": predicted_buckets(args.parity_pairs, 2),
            "timing_batch_2": predicted_buckets(args.timing_pairs, 2),
        },
        "precision": {},
    }
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        cropped = directory / "compact-reference.gguf"
        counts = crop_reference(args.reference, cropped)
        report["compact_reference_sha256"] = digest(cropped)
        for label, weight, cosine, absolute in (
            ("f16", args.f16, 0.98, 0.02),
            ("q8_0", args.q8, 0.97, 1),
        ):
            with tempfile.TemporaryDirectory(dir=directory) as trace_dir:
                report["precision"][label], predictions = compare_precision(
                    args,
                    args.binary,
                    weight,
                    cropped,
                    counts,
                    cosine,
                    absolute,
                    Path(trace_dir),
                )
            print(f"passed {label} retained-stage and decision parity", flush=True)
        report["tail_and_order_controls"] = validate_order(
            args.binary, args.q8, args.parity_pairs, predictions, directory
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["q8_0_timing"] = benchmark(
            args.binary, args.q8, args.timing_pairs, predictions, directory
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
