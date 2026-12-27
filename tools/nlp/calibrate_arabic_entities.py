"""Fit entity decision margins on IAHLT validation, then score the frozen rule on test."""

import argparse
import json
from pathlib import Path

import numpy as np

from arabic_entity_margin import MODEL, examples
from audit_parser import CLASSES
from hq_arabic import IAHLT, NER_PINS
from report_refinement import check, digest, read

# Tie breaks prefer the smallest absolute departure from the existing decoder.
GRID = sorted((i / 4 for i in range(-16, 17)), key=abs)
FAMILIES = ("unchanged", "global", "x", "class", "x_class")


def groups(name, x, best):
    if name in ("unchanged", "global"):
        return np.zeros_like(best)
    if name == "x":
        return x.astype(int)
    if name == "class":
        return best - 1
    if name == "x_class":
        return x * 3 + best - 1
    raise ValueError(name)


def fit(gold, best, margin, group):
    # Maximize micro F1 by optimizing 2*hits - F1*(predictions + gold).
    # At a fixed F1, each group can choose its own threshold independently.
    count = int((gold != 0).sum())
    check(count > 0, "missing gold entities")
    options = []
    for i in range(int(group.max()) + 1):
        keep = group == i
        correct = best[keep] == gold[keep]
        accepted = margin[keep, None] > GRID
        options.append(np.stack(((correct[:, None] & accepted).sum(0), accepted.sum(0))))
    hits, predicted = np.stack(options, axis=1)
    numerator, denominator = 0, 1
    for _ in range(100):
        indices = (2 * denominator * hits - numerator * predicted).argmax(1)
        selection = np.arange(len(indices)), indices
        n = 2 * int(hits[selection].sum())
        d = count + int(predicted[selection].sum())
        if n * denominator == numerator * d:
            return [GRID[i] for i in indices]
        numerator, denominator = n, d
    raise ValueError("margin grid failed to converge")


def metrics(gold, guesses):
    hits = int(((gold == guesses) & (gold != 0)).sum())
    n, m = int((gold != 0).sum()), int((guesses != 0).sum())
    return dict(gold=n, predicted=m, hits=hits, precision=hits / max(1, m),
                recall=hits / max(1, n), f1=2 * hits / max(1, n + m))


def decisions(part):
    counts, records = examples(part)
    expected = ((doc, tag) for doc, _, labels in records for tag in labels)
    docs, gold, is_x, names, margins = [], [], [], [], []
    with Path(part + ".decisions").open() as stream:
        for line, (doc, tag) in zip(stream, expected, strict=True):
            actual, label, pos, best, margin = line.split()
            check(actual == doc and int(label) == tag, "entity records changed")
            docs.append(doc)
            gold.append(tag)
            is_x.append(pos == "X")
            names.append(int(best))
            margins.append(float(margin) if pos != "PUNCT" else -np.inf)
    _, ids = np.unique(docs, return_inverse=True)
    counts["documents"] = int(ids.max()) + 1
    return counts, ids, np.array(gold), np.array(is_x), np.array(names), np.array(margins)


def predict(name, thresholds, x, best, margins):
    ids = groups(name, x, best)
    return np.where(margins > np.asarray(thresholds)[ids], best, 0)


def paired(ids, gold, old, new, draws=10000, seed=271235):
    rng = np.random.default_rng(seed)
    n = ids.max() + 1
    columns = [gold != 0]
    for pred in (old, new):
        columns.extend([(gold == pred) & (gold != 0), pred != 0])
    rows = np.stack([np.bincount(ids[mask], minlength=n) for mask in columns], axis=1)
    values = []
    for start in range(0, draws, 128):
        indices = rng.integers(n, size=(min(128, draws - start), n))
        total, h0, p0, h1, p1 = rows[indices].sum(1).T
        values.extend(200 * (h1 / np.maximum(total + p1, 1) - h0 / np.maximum(total + p0, 1)))
    return dict(draws=draws, seed=seed, changed=int((old != new).sum()),
                document_percentile_95=np.percentile(values, [2.5, 97.5]).tolist())


def validation():
    counts, _, gold, x, best, margins = decisions("val")
    sweep = {}
    for family in FAMILIES:
        limits = ([0.0] if family == "unchanged" else
                  fit(gold, best, margins, groups(family, x, best)))
        result = predict(family, limits, x, best, margins)
        sweep[family] = dict(thresholds=limits, **metrics(gold, result))
    top = max(row["f1"] for row in sweep.values())
    chosen = next(name for name, row in sweep.items() if row["f1"] >= top - .001)
    record = dict(model=digest(MODEL), credit="Israeli Association of Human Language Technologies",
                  license="CC-BY-4.0", url=IAHLT + "val.jsonl", sha256=NER_PINS["val"],
                  counts=counts, candidates=sweep, selected=chosen)
    Path("calibration.json").write_text(json.dumps(record, indent=2) + "\n")
    print(chosen, sweep[chosen], flush=True)


def test():
    fitted = read(Path("calibration.json"))
    check(fitted["model"] == digest(MODEL) and fitted["sha256"] == NER_PINS["val"],
          "wrong calibration")
    counts, ids, gold, x, best, margins = decisions("test")
    old = predict("unchanged", [0.0], x, best, margins)
    name = fitted["selected"]
    new = predict(name, fitted["candidates"][name]["thresholds"], x, best, margins)
    results = dict(url=IAHLT + "test.jsonl", sha256=NER_PINS["test"], counts=counts,
                   validation=digest(Path("calibration.json")), paired=paired(ids, gold, old, new))
    for label, guesses in (("original", old), ("calibrated", new)):
        classes = {tag: metrics(gold == i, guesses == i) for i, tag in enumerate(CLASSES) if i}
        results[label] = dict(**metrics(gold, guesses), by_class=classes)
        print(label, metrics(gold, guesses), flush=True)
    Path("entities.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["val", "test"])
    options = parser.parse_args()
    validation() if options.part == "val" else test()
