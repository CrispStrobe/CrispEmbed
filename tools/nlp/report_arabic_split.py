"""Measure Arabic split distillation on fixed supplied and raw-text panels."""

import argparse
import json
from pathlib import Path

from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_arabic_registers import collect, evaluate_model
from report_context import baseline
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    source = Path("ar.soft.jsonl")
    released = Path("baseline/ar.gguf")
    previous = baseline("ar")["paired"]
    check(digest(released) == previous["sha256"]["candidate"], "unexpected baseline")
    pins = read(V3.parent / "distilled/distillation.json")["ar"]
    check(digest(source) == pins["input"] and digest(Path("ar.split.pt")) == pins["splitter"],
          "unexpected Arabic training input")
    parent = read(V3.parent / "followup/followup.json")["ar_refined"]["weights"]

    training = {arm: collect(arm, args.epochs) for arm in ("split-control", "split-distill")}
    control, student = training.values()
    for arm in training.values():
        check(arm["source"] == pins["input"] and arm["splitter"] == pins["splitter"]
              and arm["parent"] == parent, "unexpected continuation inputs")
    for field in ("steps", "total", "seed", "counts"):
        check(control[field] == student[field], f"unmatched {field}")
    check(control["dev"][0] == student["dev"][0], "baseline development score differs")
    models = {"released": released, **{name: Path(name) / "ar-q8.gguf" for name in training}}
    tests = {}
    for key, spec in (("padt", read(MANIFEST)["padt"]), ("ar_pud", read(SOURCES)["ar_pud"])):
        rows, _ = inputs(spec, Path("data"))
        gold = [[tag if tag in POS else None for tag in r.tags] for r in rows]
        with source.open(encoding="utf-8") as stream:
            marks = overlaps((row.forms for row in rows), stream)
        excluded = marks["sentence"] | marks["phrase"]
        scores, predictions = {}, {}
        for role, model in models.items():
            predictions[role], scores[role] = evaluate_model(rows, gold, model, excluded)
            print(key, role, scores[role]["all"]["correct"], scores[role]["all"]["pos"], flush=True)
        prior = (previous["candidate_correct"] if key == "padt" else
                 read(V3.parent / "transfer/transfer.json")[key]["all"]["correct"])
        check(scores["released"]["all"]["correct"] == prior, "release score drift")
        comparisons = {}
        keep = [i for i in range(len(rows)) if i not in excluded]
        for before, after in (("released", "split-control"), ("released", "split-distill"),
                              ("split-control", "split-distill")):
            data = (gold, predictions[before], predictions[after])
            comparisons[before + "_to_" + after] = dict(
                all=compare(*data), screened=compare(*[[seq[i] for i in keep] for seq in data]),
            )
        tests[key] = dict(source=spec, excluded=len(excluded), scores=scores, paired=comparisons)
    report = dict(released=digest(released), training=training, tests=tests)
    Path("split-distillation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
