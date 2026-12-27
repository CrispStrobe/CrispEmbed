"""Resample each Hebrew test sentence once per draw across all paired seeds."""

import argparse
import json
from pathlib import Path

from eval_v3 import predict, read_test
from paired_pos import compare
from report_refinement import check, digest, read


def stability(gold, controls, candidates):
    if not controls or len(controls) != len(candidates):
        raise ValueError("unmatched runs")

    def join(runs):
        return [[tag for row in rows for tag in row] for rows in zip(*runs, strict=True)]

    # Keep every version of one sentence in one bootstrap unit.
    n = len(controls)
    result = compare(join([gold] * n), join(controls), join(candidates))
    fixes = losses = 0
    for target, *runs in zip(gold, *controls, *candidates, strict=True):
        for label, *tags in zip(target, *runs, strict=True):
            if label is None:
                continue
            before, after = tags[:n], tags[n:]
            fixes += label not in before and after.count(label) == n
            losses += label not in after and before.count(label) == n
    return dict(result, runs=n, unique_positions=result["tokens"] // n,
                fixed_every_seed=fixes, broken_every_seed=losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = Path("iahlt-knesset.jsonl")
    payload, gold = read_test(data)
    runs = {**read(Path("replay.json")), **read(Path("repeats.json"))}
    predictions = {}
    seeds = [271229, 271230, 271231]
    for arm in ("control", "benyehuda7", "benyehuda12"):
        predictions[arm] = []
        for seed in seeds:
            suffix = "" if seed == seeds[0] else f"-{seed}"
            folder = f"{arm}{suffix}/context/he"
            run = runs[folder]
            model = Path(folder) / "he-q8.gguf"
            pins = run["evaluation"]["paired"]["sha256"]
            check(run["seed"] == seed and pins["data"] == digest(data) and
                  pins["candidate"] == digest(model), "unexpected run or input")
            predictions[arm].append(predict(Path("build/eval-crisp-ar"), model, "he", payload, gold)[0])
    report = dict(seeds=seeds, data=digest(data))
    for arm in ("benyehuda7", "benyehuda12"):
        combined = stability(gold, predictions["control"], predictions[arm])
        pairs = [read(Path(f"{arm}{suffix}-paired.json")) for suffix in ("", "-271230", "-271231")]
        for key in ("fixed", "broken", "baseline_correct", "candidate_correct", "tokens"):
            check(combined[key] == sum(row[key] for row in pairs), "paired totals changed")
        report[arm] = combined
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
