"""Measure whether a train-only form prior helps the released clitic POS model."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import subprocess
from unicodedata import normalize

import gguf
import numpy as np

from eval_v3 import predict
from paired_pos import compare
from report_refinement import V3, check, digest, read

BINARY = Path("build/eval-crisp-ar")
PANELS = ("dev", "esther", "jonah", "song", "amos", "nehemiah", "judges", "malachi")
SETTINGS = [(0.0, 0), *product((0.15, 0.30, 0.6, 1.2, 2.4), (2, 8))]


def prepare(path, pin):
    check(digest(path) == pin["sha256"], f"unexpected {path}")
    return [json.loads(row) for row in path.read_text().splitlines()]


def evidence(train, col):
    values = defaultdict(Counter)
    for row in train:
        for form, tag in zip(row[col], row[4], strict=True):
            if tag:
                values[normalize("NFC", form)][tag] += 1
    return values


def native(rows, col, model, vocabulary, counts):
    gold = [r[4] for r in rows]
    payload = "".join(" ".join(row[col]) + "\n" for row in rows).encode()
    prior = predict(BINARY, model, "he", payload, gold)[0]
    flat = np.asarray([t for row in prior for t in row])
    outputs = subprocess.check_output([BINARY, model, "he", "--logits"], input=payload)
    scores = np.fromstring(outputs.decode(), sep=" ").reshape(
        len(flat), len(vocabulary) + 4
    )[:, 4:]
    locked = (flat == "PROPN") | (flat != vocabulary[scores.argmax(axis=1)])
    forms = [normalize("NFC", w) for row in rows for w in row[col]]
    estimates = np.asarray(
        [[counts.get(w, {}).get(t, 0) for t in vocabulary] for w in forms]
    )
    return gold, prior, flat, scores, locked, estimates


def shifted(panel, vocabulary, weight, minimum):
    gold, _, flat, scores, locked, estimates = panel
    eligible = (estimates.sum(axis=1) >= minimum) & ~locked
    adjusted = scores + weight * np.log1p(estimates)
    predictions = np.where(eligible, vocabulary[adjusted.argmax(axis=1)], flat)
    return np.split(predictions, np.cumsum([len(row) for row in gold])[:-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = read(Path("he.clitics-source.json"))
    partitions = report["partitions"]
    model_receipt = read(V3.parent / "hebrew-clitics/pack.json")
    check(digest(args.model) == model_receipt["sha256"], "unexpected model")
    vocabulary = np.asarray(
        gguf.GGUFReader(args.model).get_field("pos.upos").contents()[4:]
    )
    train = prepare(Path("he.clitics-train.jsonl"), partitions["train"])
    lex = [evidence(train, col) for col in (1, 2)]
    dev = prepare(Path("he.clitics-dev.jsonl"), partitions["dev"])
    tuning = [
        native(dev, col, args.model, vocabulary, counts)
        for col, counts in zip((1, 2), lex, strict=True)
    ]
    dev_scores = []
    for weight, minimum in SETTINGS:
        scores = []
        for panel in tuning:
            gold = np.asarray([t or "" for row in panel[0] for t in row])
            pred = np.concatenate(shifted(panel, vocabulary, weight, minimum))
            scores.append(int(np.count_nonzero(gold == pred)))
        dev_scores.append(
            dict(weight=weight, minimum=minimum, bare=scores[0], pointed=scores[1])
        )
    chosen = max(
        range(len(SETTINGS)),
        key=lambda i: dev_scores[i]["bare"] + dev_scores[i]["pointed"],
    )
    weight, minimum = SETTINGS[chosen]
    print("Ruth", dev_scores, "selected", dev_scores[chosen], flush=True)
    records = {}
    for book in PANELS[1:]:
        rows = prepare(Path(f"he.clitics-{book}.jsonl"), partitions[book])
        for col, style, counts in zip((1, 2), ("bare", "pointed"), lex, strict=True):
            panel = native(rows, col, args.model, vocabulary, counts)
            pred = shifted(panel, vocabulary, weight, minimum)
            scores = compare(panel[0], panel[1], pred)
            records[f"{book}-{style}"] = scores
            print(
                book,
                style,
                scores["candidate_correct"],
                scores["baseline_correct"],
                flush=True,
            )
    args.output.write_text(
        json.dumps(
            {
                "model": model_receipt["sha256"],
                "selected": chosen,
                "dev": dev_scores,
                "books": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
