"""Measure interpolation from a seen bare word embedding for a novel pointed form."""

from collections import defaultdict, Counter
import json
from pathlib import Path
import tempfile
from unicodedata import normalize

import gguf

from eval_v3 import predict
from hebrew_clitic_eval import BINARY, BOOKS
from hebrew_clitic_prior import evidence, prepare
from paired_pos import compare
from report_refinement import V3, check, digest, read

WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
KEY = "pos.hebrew_bare_oov_weight"
DOCS = V3.parent / "hebrew-clitics"


def pack(base, output, weight):
    reader = gguf.GGUFReader(base)
    check(KEY not in reader.fields, "the baseline already has OOV backoff")
    writer = gguf.GGUFWriter(output, "crisp_nlp_v3")
    for key, field in reader.fields.items():
        if not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), *field.types)
    writer.add_float32(KEY, weight)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def payload(rows, column, model):
    gold = [r[4] for r in rows]
    data = "".join(" ".join(row[column]) + "\n" for row in rows).encode()
    return predict(BINARY, model, "he", data, gold)[0]


def selection(rows, model, variants):
    records = []
    for weight, variant in variants.items():
        counts = {}
        for col, style in ((1, "bare"), (2, "pointed")):
            pred = payload(rows, col, variant)
            counts[style] = sum(
                t == p
                for row, guesses in zip(rows, pred, strict=True)
                for t, p in zip(row[4], guesses, strict=True)
                if t
            )
        records.append(dict(weight=weight, **counts))
    chosen = max(records, key=lambda x: (x["pointed"] + x["bare"], -x["weight"]))
    print(model, "Ruth", records, "selected", chosen["weight"], flush=True)
    return records, chosen["weight"]


def panel(rows, col, base, candidate, lexicon, bare_forms):
    old, new = payload(rows, col, base), payload(rows, col, candidate)
    gold = [r[4] for r in rows]
    result = compare(gold, old, new)
    strata = defaultdict(Counter)
    for row, before, after in zip(rows, old, new, strict=True):
        for form, spelling, tag, a, b in zip(
            row[col], row[1], row[4], before, after, strict=True
        ):
            if tag:
                key = (
                    "seen_form" if normalize("NFC", form) in lexicon else "unseen_form"
                )
                if key == "unseen_form" and spelling in bare_forms:
                    key = "unseen_form_seen_bare"
                bucket = strata[key]
                bucket["tokens"] += 1
                bucket["baseline"] += a == tag
                bucket["candidate"] += b == tag
    result["strata"] = dict(strata)
    return result


def main():
    source = read(DOCS / "source.json")["partitions"]
    rows = {b: prepare(Path(f"he.clitics-{b}.jsonl"), source[b]) for b in BOOKS}
    train = prepare(Path("he.clitics-train.jsonl"), source["train"])
    lex = [evidence(train, i) for i in (1, 2)]
    known = read(V3.parents[3] / "examples/wasm-nlp/variants.json")[
        "he-biblical-clitics"
    ]["sha256"]
    partial = read(DOCS / "partial-validation.json")["export"]["output"]
    results = {}
    groups = {"heldout": BOOKS[1:6], "screened": BOOKS[6:]}
    for label, base, pin in (
        ("released", Path("released.gguf"), known),
        ("partial", Path("candidate.gguf"), partial),
    ):
        check(digest(base) == pin, "unexpected model")
        with tempfile.TemporaryDirectory() as work:
            variants = {0: base}
            for weight in WEIGHTS[1:]:
                path = Path(work) / f"oov-{weight}.gguf"
                pack(base, path, weight)
                variants[weight] = path
            grid, weight = selection(rows["dev"], base, variants)
            summary = dict(incumbent=pin, ruth=grid, selected_weight=weight, panels={})
            for diagnostic in (weight,) if weight == 1 else (weight, 1):
                measured = {}
                for group, members in groups.items():
                    sample = [r for label in members for r in rows[label]]
                    for col, style, vocab in zip(
                        (1, 2), ("bare", "pointed"), lex, strict=True
                    ):
                        key = f"{group}-{style}"
                        measured[key] = panel(
                            sample, col, base, variants[diagnostic], vocab, lex[0]
                        )
                        score = measured[key]
                        print(
                            base,
                            diagnostic,
                            key,
                            score["baseline_correct"],
                            score["candidate_correct"],
                            score["tokens"],
                            flush=True,
                        )
                summary["panels"][str(diagnostic)] = measured
            if weight:
                pack(base, Path(f"selected-oov-{label}.gguf"), weight)
            results[label] = summary
    Path("oov-backoff.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
