"""Estimate paired changes in POS accuracy by resampling complete sentences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_v3 import LANGUAGES, predict, read_test


def compare(gold, base, candidate, seed=261226, draws=10000):
    rows = []
    for labels, before, after in zip(gold, base, candidate, strict=True):
        count = gains = losses = correct = 0
        for tag, old, new in zip(labels, before, after, strict=True):
            if tag is None:
                continue
            count += 1
            correct += old == tag
            gains += old != tag and new == tag
            losses += old == tag and new != tag
        if count:
            rows.append((count, gains, losses, correct))
    if not rows:
        raise ValueError("no scored sentences")
    data = np.asarray(rows, dtype=np.int64)
    total, plus, minus, hits = map(int, data.sum(axis=0))
    rng = np.random.default_rng(seed)
    samples = []
    for first in range(0, draws, 128):
        indices = rng.integers(len(data), size=(min(128, draws - first), len(data)))
        n, up, down, _ = data[indices].sum(axis=1).T
        samples.extend((up - down) * 100.0 / n)
    return dict(
        scored_sentences=len(rows),
        tokens=total,
        fixed=plus,
        broken=minus,
        baseline_correct=hits,
        candidate_correct=hits + plus - minus,
        delta_points=(plus - minus) * 100 / total,
        seed=seed,
        draws=draws,
        sentence_percentile_95=np.percentile(samples, [2.5, 97.5]).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=LANGUAGES)
    for name in ("binary", "data", "baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    payload, gold = read_test(args.data)
    results = [
        predict(args.binary, p, args.language, payload, gold)[0]
        for p in (args.baseline, args.candidate)
    ]
    report = compare(gold, *results)
    report["language"] = args.language
    report["sha256"] = {
        name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
        for name in ("data", "baseline", "candidate")
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.language, report["delta_points"], report["sentence_percentile_95"])


if __name__ == "__main__":
    main()
