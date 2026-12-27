"""Measure compact POS agreement by domain, including words unseen in training."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from eval_v3 import predict
from train_pos import lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("language")
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    vocab = set()
    rows = []
    with Path(args.language + ".expand.jsonl").open(encoding="utf-8") as data:
        for line in data:
            part, domain, words, _, _, tags = json.loads(line)
            if part == "train":
                vocab.update(map(lower, words))
            elif part == "test":
                rows.append((domain, words, tags))
    if not rows:
        raise ValueError("No held-out domains")
    payload = "".join(" ".join(words) + "\n" for _, words, _ in rows).encode()
    guesses, seconds = predict(
        args.build / "eval-crisp-ar",
        args.model,
        args.language,
        payload,
        [tags for _, _, tags in rows],
    )
    counts = defaultdict(Counter)
    for (domain, words, tags), predicted in zip(rows, guesses, strict=True):
        c = counts[domain]
        for word, tag, pred in zip(words, tags, predicted, strict=True):
            c["tokens"] += 1
            c["correct"] += tag == pred
            if lower(word) not in vocab:
                c["unseen"] += 1
                c["correct_unseen"] += tag == pred
    report = dict(
        language=args.language, model=str(args.model), seconds=seconds, domains=counts
    )
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
