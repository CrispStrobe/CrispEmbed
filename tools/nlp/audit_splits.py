"""Count exact normalized sentence overlap without exporting the sentences."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

from fit import normalized


def audit(lang, fit_file, eval_file, unseen=None):
    splits = {s: Counter() for s in ("train", "dev", "test", "external")}
    for path in (fit_file, eval_file):
        with path.open() as stream:
            for split, _, words, _ in map(json.loads, stream):
                if path == eval_file:
                    if split != "test":
                        raise ValueError(f"{path} contains a non-test split")
                    split = "external"
                signature = tuple(normalized(w, lang) for w in words)
                splits[split][signature] += 1
    if unseen is not None:
        if unseen.resolve() in (fit_file.resolve(), eval_file.resolve()):
            raise ValueError("Cannot overwrite source files")
        with eval_file.open() as stream, unseen.open("w") as out:
            for line in stream:
                sig = tuple(normalized(w, lang) for w in json.loads(line)[2])
                if sig not in splits["train"] and sig not in splits["dev"]:
                    out.write(line)
    return {
        "sentences": {s: sum(c.values()) for s, c in splits.items()},
        "unique": {s: len(c) for s, c in splits.items()},
        "shared_unique": {
            a + "-" + b: len(splits[a].keys() & splits[b].keys())
            for a, b in itertools.combinations(splits, 2)
        },
        "external_seen_in_fit": sum(
            n
            for key, n in splits["external"].items()
            if key in splits["train"] or key in splits["dev"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["he", "la", "fa", "grc", "ar"])
    parser.add_argument("fit_file", type=Path)
    parser.add_argument("eval_file", type=Path)
    parser.add_argument("--unseen", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.language, args.fit_file, args.eval_file, args.unseen), indent=2
        )
    )
