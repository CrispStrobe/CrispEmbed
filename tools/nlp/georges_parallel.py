"""Measure reciprocal German verse links against frozen Georges labels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from georges import clean, compatible_ids, inventory, load, rank
from georges_passages import challenge, excluded_contexts, verses
from georges_rerank import multilingual
from latin_wsd import encode, target

EDITIONS = ("luther", "elberfelder")


def labels(trial=False):
    if trial:
        yield from (
            Path(__file__)
            .with_name("georges_parallel_trial.tsv")
            .read_text()
            .splitlines()
        )
        return
    for suite in ("passages", "challenge", "affection"):
        for line in (
            Path(__file__).with_name(f"georges_{suite}.tsv").read_text().splitlines()
        ):
            if re.match(r"^[A-Z0-9]{3}\.\d+\.\d+\t", line):
                yield line


def paired(link):
    if set(link) != set(EDITIONS):
        raise ValueError("Expected both edition fields")
    for edition in EDITIONS:
        item = link[edition]
        if item is not None and (
            not re.fullmatch(r"[A-Z0-9]{3}\.\d+\.\d+", item["ref"])
            or not item["text"].strip()
        ):
            raise ValueError("Invalid German link")
    return all(link.values())


def dataset(archive, links, rows, trial=False):
    keys = inventory(rows)
    lines = list(labels(trial))
    if set(links) != {
        line.split("\t")[0] for group in (False, True) for line in labels(group)
    }:
        raise ValueError("Different reference set")
    data = challenge(
        [verses(archive)],
        lines,
        excluded_contexts() | {r["group"] for r in rows},
        keys=keys,
    )
    counts = Counter()
    used = set()
    examples = []
    for (ref, text, t), line in zip(data, lines, strict=True):
        _, _, lemma, digest, label = line.split("\t")
        if hashlib.sha256(text.encode()).hexdigest() != digest:
            raise ValueError(f"Changed text at {ref}")
        counts["verses"] += 1
        link = links[ref]
        both = paired(link)
        for key in EDITIONS:
            item = link[key]
            if item is not None:
                if (key, item["ref"]) in used:
                    raise ValueError("Reused translation")
                used.add((key, item["ref"]))
                counts[key] += 1
        if label in ("ambiguous", "missing", "mismatch") or "|" in label:
            counts["excluded_labels"] += 1
            continue
        if not both:
            counts["unpaired_labelled"] += 1
            continue
        ctx = clean(target(text, t))
        ids = compatible_ids(rows, keys[lemma, t["pos"]], ctx[1])
        choices = {rows[i]["id"] for i in ids}
        expected = [key for key in choices if key.endswith(".tl" + label)]
        if len(expected) != 1 or len(choices) < 2:
            raise ValueError(f"Missing sense or competitor at {ref}")
        examples.append((ref, lemma, ctx, ids, expected[0]))
    return counts, examples


def score(cases, rows, latin, queries, definitions, translations):
    counts = Counter()
    by_lemma = defaultdict(Counter)
    control = 0.0
    for j, ((ref, lemma, ctx, ids, expected), query) in enumerate(
        zip(cases, queries, strict=True)
    ):
        senses = list(dict.fromkeys(rows[i]["id"] for i in ids))
        gloss = np.stack([definitions[s] for s in senses])

        def pick(vector):
            values = gloss @ vector
            best = np.flatnonzero(values == values.max())
            return senses[best[0]] if len(best) == 1 else None

        ordered, _, _ = rank(rows, latin, ids, query)
        first = ordered[0]["id"]
        frequency = Counter(rows[i]["id"] for i in ids).most_common(1)[0][0]
        votes = [pick(v) for v in translations[j]]
        average = pick(translations[j].mean(axis=0))
        c = by_lemma[lemma]
        c["tested"] += 1
        for key, pred in zip(
            ("frequency", "latin", *EDITIONS, "mean"),
            (frequency, first, *votes, average),
            strict=True,
        ):
            c[key] += int(pred == expected)
        if votes[0] is not None and votes[0] == votes[1]:
            c["agree"] += 1
            c["agree_correct"] += int(votes[0] == expected)
            if votes[0] == first:
                c["unanimous"] += 1
                c["unanimous_correct"] += int(first == expected)
        # Exact expectation over all other verse pairs for this lemma.
        rivals = [k for k, case in enumerate(cases) if case[1] == lemma and k != j]
        if rivals:
            c["control_size"] += 1
            c["aligned_control_correct"] += int(average == expected)
            control += sum(
                pick(translations[k].mean(axis=0)) == expected for k in rivals
            ) / len(rivals)
    for c in by_lemma.values():
        counts.update(c)
    return dict(
        total=counts, other_verse_expected_correct=round(control, 3), lemmas=by_lemma
    )


def run(root, archive, export, model, trial_index=None):
    rows, latin = load(trial_index or root / "georges.npz")
    if not all(row["reviewed"] for row in rows):
        raise ValueError("Use the reviewed index")
    links = json.loads(export.read_text())
    coverage, cases = dataset(archive, links, rows, trial_index is not None)
    if not cases:
        raise ValueError("No paired examples")
    gloss = {row["id"]: row["definition"] for row in rows}
    texts = list(gloss.values()) + [
        links[c[0]][key]["text"] for c in cases for key in EDITIONS
    ]
    vectors = multilingual(model, [("", text, "") for text in texts])
    definitions = dict(zip(gloss, vectors[: len(gloss)], strict=True))
    translations = vectors[len(gloss) :].reshape(len(cases), 2, -1)
    queries = encode(root, [c[2] for c in cases])
    return dict(
        coverage=coverage,
        **score(cases, rows, latin, queries, definitions, translations),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "export", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trial-index", type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
