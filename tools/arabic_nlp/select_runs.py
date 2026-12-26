"""Choose per-width runs using development losses, before reading any test metrics."""

import argparse
import json
from pathlib import Path
import shutil


def choose(sources, output):
    output.mkdir(parents=True, exist_ok=True)
    checksum = None
    for size in ("sm", "md", "lg"):
        runs = []
        for source in sources:
            log = source / (size + ".json")
            if not log.exists():
                continue
            record = json.loads(log.read_text())
            if checksum is None:
                checksum = record["train_dev_sha256"]
            if (
                record["train_dev_sha256"] != checksum
                or record.get("language") != "ar"
                or record["size"] != size
            ):
                raise ValueError(log)
            loss = sum(record["epochs"][record["best_epoch"] - 1]["dev_ce"])
            runs.append((loss, source, record))
        if not runs:
            raise ValueError(f"no run for {size}")
        loss, src, best = min(runs, key=lambda r: r[0])
        best["selection"] = [
            dict(lr=r.get("lr", 0.004), epoch=r["best_epoch"], dev_ce_sum=v)
            for v, _, r in runs
        ]
        best.setdefault("lr", 0.004)
        (output / (size + ".json")).write_text(json.dumps(best, indent=2) + "\n")
        shutil.copyfile(src / (size + ".gguf"), output / (size + ".gguf"))
        print(size, best["lr"], loss)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    choose(a.runs, a.output)
