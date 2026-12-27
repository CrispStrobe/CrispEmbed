"""Explain the effect of replacing a splitter, without giving gold segments to inference."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from eval_v3 import read_test, predict
from prepare_ud import MANIFEST, blocks, read_pinned, surface
from refine_pos import digest
from report_refinement import check, read
from train_split import Classifier, decisions, decode, features


def reference_groups(rows):
    group = {}
    groups = []
    for row in rows:
        key = row[0]
        if "-" in key:
            first, last = map(int, key.split("-"))
            for k in range(first, last + 1):
                group[k] = len(groups)
            groups.append([])
        elif key.isdecimal():
            k = int(key)
            if k not in group:
                group[k] = len(groups)
                groups.append([])
            groups[group[k]].append((row[1], int(row[6])))
    result = []
    for i, words in enumerate(groups):
        reps = [j for j, (_, head) in enumerate(words) if group.get(head) != i]
        result.append(([word for word, _ in words], reps[0] if len(reps) == 1 else None))
    return result


def splitter(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    rules = weights["rules"]
    model = Classifier(len(rules))
    model.load_state_dict(weights["model"])
    model.eval()

    def segment(words):
        x = torch.tensor([features(words, i) for i in range(len(words))])
        return list(decode(words, decisions(model, x), rules, weights["margin"]))

    return segment


def category(ref, a, b):
    if a == b:
        return "unchanged_exact" if a == ref else "unchanged_mismatch"
    if a == ref:
        return "lost_exact"
    if b == ref:
        return "gained_exact"
    return "changed_both_mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = Path("context/ar")
    run = read(directory / "dev.json")
    check(run["selected"] > 0 and run["parent"] == run["weights"], "require fixed POS")
    scores = read(directory / "paired.json")
    paths = [Path("baseline/ar.gguf"), directory / "ar-q8.gguf"]
    test = Path("padt.jsonl")
    check([digest(p) for p in (test, *paths)] ==
          [scores["sha256"][k] for k in ("data", "baseline", "candidate")], "wrong inputs")
    checkpoints = [Path("ar.split.pt"), directory / "split.pt"]
    check([digest(p) for p in checkpoints] == [run["candidates"][0]["sha256"], run["splitter"]],
          "splitter checkpoint mismatch")
    payload, gold = read_test(test)
    binary = Path("build/eval-crisp-ar")
    before, after = [predict(binary, model, "ar", payload, gold)[0] for model in paths]
    old, new = map(splitter, checkpoints)
    data = read_pinned(Path("data"), read(MANIFEST)["padt"]["splits"]["test"])[".conllu"]
    rows = (r for r in blocks(data) if surface(r, None, Counter()) is not None)
    counts = defaultdict(Counter)
    for r, text, tags, left, right in zip(rows, payload.decode().splitlines(), gold, before, after, strict=True):
        words = text.split()
        check(surface(r, None, Counter())[0] == words, "token alignment changed")
        for ref, a, b, label, y, z in zip(reference_groups(r), old(words), new(words),
                                           tags, left, right, strict=True):
            if label is None:
                continue
            check(ref[1] is not None, "ambiguous gold representative")
            c = counts[category(ref, a, b)]
            c["tokens"] += 1
            c["multiword"] += len(ref[0]) > 1
            c["baseline_correct"] += y == label
            c["candidate_correct"] += z == label
            c["fixed"] += y != label and z == label
            c["broken"] += y == label and z != label
    for field in ("tokens", "fixed", "broken", "baseline_correct", "candidate_correct"):
        check(sum(c[field] for c in counts.values()) == scores[field], "native scores differ")
    args.out.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
