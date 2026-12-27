"""Recompute native Latin comparisons on ITTB and the four test-only treebanks."""

import argparse
from collections import Counter
import json
from pathlib import Path

from eval_v3 import predict
from latin_continue import ANNOTATED, ARMS, EPOCHS, RAW
from paired_pos import compare
from pos_audit import inputs
from prepare_ud import MANIFEST
from report_context import baseline
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, overlaps


def read_arm(arm):
    folder = Path(arm)
    train = read(folder / "training.json")
    check(train["arm"] == arm and train["weights"] == digest(folder / "final.pt"),
          "unexpected checkpoint")
    check(train["epochs"] == EPOCHS and train["updates"] == train["steps"] * EPOCHS
          and len(train["dev"]) == EPOCHS + 1, "wrong budget")
    check(train["supplement"] == (None if arm == "control" else ANNOTATED), "wrong input")
    panel = read(folder / "parity.json")
    hashes = dict(row.split()[::-1] for row in (folder / "sha256.txt").read_text().splitlines())
    train["precision"] = {}
    for kind in ("f32", "q8"):
        path = folder / f"la-{kind}.gguf"
        scores = panel["models"][str(path)]
        check(len(panel["diff"][str(path)]) == scores["sentences"], "missing native diff")
        check(digest(path) == hashes[str(path)], "model changed")
        train["precision"][kind] = dict(scores, sha256=hashes[str(path)], bytes=path.stat().st_size)
    if (folder / "q8-sweep.json").exists():
        train["sweep"] = read(folder / "q8-sweep.json")
    return train


def score(labels, predicted):
    c = Counter()
    for gold, actual in zip(labels, predicted, strict=True):
        for target, guess in zip(gold, actual, strict=True):
            if target is None:
                continue
            c["tokens"] += 1
            c["correct"] += target == guess
            c["proper"] += target == "PROPN"
            c["called_proper"] += guess == "PROPN"
            c["proper_correct"] += target == guess == "PROPN"
            c["nonpunct"] += target != "PUNCT"
            c["nonpunct_correct"] += target == guess != "PUNCT"
    denom = c["proper"] + c["called_proper"]
    return dict(c, pos=c["correct"] / c["tokens"],
                proper_f1=2 * c["proper_correct"] / denom if denom else None)


def measure(ys, predictions):
    scores = {arm: score(ys, tags) for arm, tags in predictions.items()}
    paired = {}
    for a, b in (("released", "control"), ("control", "editions"), ("editions", "names"),
                 ("released", "editions"), ("released", "names")):
        row = compare(ys, predictions[a], predictions[b])
        check(row["baseline_correct"] == scores[a]["correct"] and
              row["candidate_correct"] == scores[b]["correct"], "pair counts differ")
        paired[a + "_to_" + b] = row
    return dict(scores=scores, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    shipped = baseline("la")["paired"]
    paths = dict(released=Path("baseline/la.gguf"))
    check(digest(paths["released"]) == shipped["sha256"]["candidate"], "wrong release")
    original = Path("la.soft.jsonl")
    check(digest(original) == read(V3.parent / "distilled/distillation.json")["la"]["input"],
          "wrong training rows")
    check(digest(Path("latin/la.raw")) == RAW and digest(Path("latin/la.expand.jsonl")) == ANNOTATED,
          "supplement changed")
    runs = {arm: read_arm(arm) for arm in ARMS}
    for arm, run in runs.items():
        paths[arm] = Path(arm) / "la-q8.gguf"
        check(run["original"] == digest(original), "training source mismatch")
        for key in ("parent", "seed", "steps", "total"):
            check(run[key] == runs["control"][key], "unmatched training")
        check(run["dev"][0] == runs["control"]["dev"][0], "initial decisions differ")
    check(runs["names"]["surface_exposures"] == runs["editions"]["surface_exposures"],
          "changed supplemental batch counts")
    sources = {**read(MANIFEST), **read(SOURCES)}
    references = read(V3.parent / "transfer/transfer.json")
    report = dict(released=digest(paths["released"]), training=runs, tests={})
    for name in ("ittb", "la_llct", "la_udante", "la_perseus", "la_proiel"):
        rows = list(inputs(sources[name], Path("data")))
        payload = "".join(" ".join(row[0]) + "\n" for row in rows).encode()
        ys = [[tag for tag, _ in row[1]] for row in rows]
        predictions = {arm: predict(Path("build/eval-crisp-ar"), path, "la", payload, ys)[0]
                       for arm, path in paths.items()}
        result = measure(ys, predictions)
        ref = references.get(name)
        released = result["scores"]["released"]
        check(released["correct"] == (ref["all"]["correct"] if ref else shipped["candidate_correct"])
              and released["tokens"] == (ref["all"]["tokens"] if ref else shipped["tokens"]),
              "release score drift")
        with original.open(encoding="utf-8") as f:
            marks = overlaps((row[0] for row in rows), f)
        excluded = marks["sentence"] | marks["phrase"]
        if excluded:
            keep = [i for i in range(len(rows)) if i not in excluded]
            result["screened"] = measure([ys[i] for i in keep],
                                         {k: [v[i] for i in keep] for k, v in predictions.items()})
        if ref:
            check(len(excluded) == ref["excluded_sentences"], "screen changed")
        result["excluded"] = len(excluded)
        result["test"] = sources[name]["splits"]["test"]
        report["tests"][name] = result
        print(name, *(s["correct"] for s in result["scores"].values()), released["tokens"], flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
