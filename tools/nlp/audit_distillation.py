"""Re-score Arabic after removing evaluation sentences with training phrase matches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from eval_v3 import read_test, predict
from hq_arabic import normalized
from paired_pos import compare
from report_refinement import check, digest, read


def phrases(words):
    words = [normalized(word) for word in words]
    words = [word for word in words if any(c.isalnum() for c in word)]
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if args.followup:
        report = read(Path("followup.json"))["ar_refined"]
    else:
        report = read(Path("distillation.json"))["ar"]
    rows = Path("ar.soft.jsonl")
    test = Path("padt.jsonl")
    pair = report["evaluation"]["paired"]
    check(digest(rows) == report["input"], "wrong input")
    check(digest(test) == pair["sha256"]["data"], "wrong test")
    payload, gold = read_test(test)
    index = defaultdict(set)
    eligible = set()
    for i, line in enumerate(payload.decode().splitlines()):
        for phrase in phrases(line.split()):
            eligible.add(i)
            index[phrase].add(i)
    shared = set()
    with rows.open() as stream:
        for line in stream:
            split, _, words, *_ = json.loads(line)
            if split == "train":
                for phrase in phrases(words):
                    shared.update(index.get(phrase, ()))
    scores = [gold]
    for key, file in (
        ("baseline", "baseline/ar.gguf"),
        ("candidate", report["evaluation"]["q8"]),
    ):
        path = Path(file)
        check(digest(path) == pair["sha256"][key], "wrong model")
        scores.append(
            predict(Path("build/eval-crisp-ar"), path, "ar", payload, gold)[0]
        )
    all_rows = compare(*scores)
    for key in ("tokens", "candidate_correct", "baseline_correct", "fixed", "broken"):
        check(all_rows[key] == pair[key], "failed to reproduce comparison")
    keep = sorted(eligible - shared)
    result = compare(*[[row[i] for i in keep] for row in scores])
    report = dict(
        sentences=len(gold),
        too_short=len(gold) - len(eligible),
        shared_five_gram=len(shared),
        retained=len(keep),
        paired=result,
    )
    Path("overlap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
