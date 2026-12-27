"""Select checkpoints by summed development loss only, before looking at test scores."""

import argparse
import json
import math
from pathlib import Path
import shutil


def select(candidates, output):
    result = {}
    output.mkdir(parents=True, exist_ok=True)
    identity = None
    for size in ("sm", "md", "lg"):
        trials = []
        for source in candidates:
            log = json.loads((source / (size + ".json")).read_text())
            current = (log["language"], log["train_dev_sha256"], log["ner"])
            if identity is None:
                identity = current
            if identity != current or size != log["size"]:
                raise ValueError(f"{source}: inconsistent training configuration")
            scores = [sum(epoch["dev_ce"]) for epoch in log["epochs"]]
            if (
                not all(map(math.isfinite, scores))
                or scores.index(min(scores)) + 1 != log["best_epoch"]
            ):
                raise ValueError(f"{source}: inconsistent development history")
            trials.append(
                dict(lr=log["lr"], best_epoch=log["best_epoch"], dev_loss=min(scores))
            )
        winner = min(range(len(candidates)), key=lambda i: trials[i]["dev_loss"])
        for ext in (".json", ".gguf"):
            name = size + ext
            shutil.copyfile(candidates[winner] / name, output / name)
        result[size] = dict(trials=trials, winner=winner)
    (output / "selection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    select(args.candidates, args.output)
