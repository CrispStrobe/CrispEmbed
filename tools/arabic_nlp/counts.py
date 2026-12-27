"""Audit split disjointness and count available supervision before release."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from train import norm


def report(path):
    counts = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            part, domain, words, labels = json.loads(line)
            key = tuple(map(norm, words))
            if (
                key in seen
                or len(labels) != len(words)
                or " ".join(words).split() != words
            ):
                raise ValueError(f"check token boundaries and duplicates at {i}")
            seen.add(key)
            if part != "test":
                digest.update(line)
            c = counts[part][domain]
            c["sentences"] += 1
            c["tokens"] += len(words)
            for tag, column in zip(
                ("pos", "relations", "entities", "nonroot_heads"),
                zip(*labels, strict=True),
            ):
                c[tag] += sum(x != -100 for x in column)
    return dict(train_dev_sha256=digest.hexdigest(), splits=counts)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
