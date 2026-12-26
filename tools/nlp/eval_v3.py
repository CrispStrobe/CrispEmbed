"""Measure native POS accuracy and agreement on held-out surface tokens."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
from time import perf_counter

from prepare_ud import POS


MASK = -100
LANGUAGES = ("ar", "he", "fa", "grc", "la")


def read_test(path):
    sentences, gold = [], []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            split, _, words, labels = json.loads(line)
            if split != "test":
                continue
            if (
                not words
                or len(words) != len(labels)
                or any(word.split() != [word] or "\0" in word for word in words)
            ):
                raise ValueError(f"{path}:{line_no}: invalid token boundaries")
            sentence_tags = []
            for pos, *_ in labels:
                if type(pos) is not int or (pos != MASK and not 0 <= pos < len(POS)):
                    raise ValueError(f"{path}:{line_no}: invalid POS index {pos!r}")
                sentence_tags.append(None if pos == MASK else POS[pos])
            sentences.append(" ".join(words))
            gold.append(sentence_tags)
    if not any(tag is not None for row in gold for tag in row):
        raise ValueError(f"{path}: no scored test tokens")
    payload = ("\n".join(sentences) + "\n").encode("utf-8")
    return payload, gold


def predict(binary, model, language, payload, gold):
    start = perf_counter()
    result = subprocess.run(
        [binary, model, language], input=payload, stdout=subprocess.PIPE, check=True
    )
    seconds = perf_counter() - start
    lines = result.stdout.decode("utf-8").splitlines()
    if len(lines) != len(gold):
        raise ValueError(
            f"{model}: expected {len(gold)} output lines, got {len(lines)}"
        )
    output = []
    for line_no, (line, labels) in enumerate(zip(lines, gold), 1):
        tokens = line.split()
        if len(tokens) != len(labels):
            raise ValueError(
                f"{model}: line {line_no} has {len(tokens)} tokens, expected {len(labels)}"
            )
        tags = [token.partition("/")[0] for token in tokens]
        if not all(tags):
            raise ValueError(f"{model}: line {line_no} has an empty predicted POS tag")
        output.append(tags)
    return output, seconds


def score(gold, predictions):
    totals, hits = Counter(), Counter()
    errors = defaultdict(Counter)
    for targets, guesses in zip(gold, predictions):
        for target, guess in zip(targets, guesses):
            if target is None:
                continue
            totals[target] += 1
            if target == guess:
                hits[target] += 1
            else:
                errors[target][guess] += 1
    total, correct = sum(totals.values()), sum(hits.values())
    return {
        "pos_accuracy": correct / total,
        "pos_correct": correct,
        "pos_tokens": total,
        "per_tag": {
            tag: {
                "total": totals[tag],
                "correct": hits[tag],
                "accuracy": hits[tag] / totals[tag],
                "errors": dict(errors[tag].most_common()),
            }
            for tag in sorted(totals)
        },
    }


def compare(gold, baseline, predictions):
    changes = Counter(
        changed_tokens=0,
        changed_scored_tokens=0,
        corrected_tokens=0,
        regressed_tokens=0,
    )
    for targets, before, after in zip(gold, baseline, predictions):
        for target, old, new in zip(targets, before, after):
            if old == new:
                continue
            changes["changed_tokens"] += 1
            if target is not None:
                changes["changed_scored_tokens"] += 1
                changes["corrected_tokens"] += new == target
                changes["regressed_tokens"] += old == target
    return dict(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("language", choices=LANGUAGES)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    payload, gold = read_test(args.data)
    report = {
        "language": args.language,
        "data": str(args.data),
        "sentences": len(gold),
        "tokens": sum(map(len, gold)),
        "baseline": str(args.models[0]),
        "models": {},
    }
    baseline = None
    for model in args.models:
        path = str(model)
        if path in report["models"]:
            raise ValueError(f"Duplicate model path: {path}")
        predictions, seconds = predict(
            args.binary.resolve(), model, args.language, payload, gold
        )
        if baseline is None:
            baseline = predictions
        scores = score(gold, predictions)
        report["models"][path] = {
            **scores,
            "seconds": seconds,
            "comparison": compare(gold, baseline, predictions),
        }
        print(f"{model}: POS {scores['pos_accuracy']:.4f}, {seconds:.3f}s", flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
