"""Recompute paired native scores for the fixed Greek optimizer budget."""

import argparse
from collections import Counter
import json
from pathlib import Path

from eval_v3 import predict, read_test
from paired_pos import compare
from prepare_ud import POS
from report_context import baseline
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps

ARMS = ("capped", "full", "edition")


def verify_arm(folder, recipe):
    record = read(folder / "budget.json")
    check(record["sample"] == folder.name and record["language"] == "grc", "wrong sample")
    source = V3 if folder.name == "capped" else V3.parent / "refinement"
    receipt = read(source / "grc.expand.jsonl.receipt.json")
    rows = read(V3.parent / "refinement/grc.expand.jsonl.receipt.json")["counts"]["train"]["output"]
    check(record["source"] == receipt["output_sha256"] and
          record["rows"] == receipt["counts"]["train"]["output"], "wrong input")
    check(record["seed"] == recipe["seed"] and len(record["dev"]) == len(recipe["dev"]) and
          record["steps_per_epoch"] == (rows + 47) // 48 and
          record["total_updates"] == record["steps_per_epoch"] * len(recipe["dev"]), "budget changed")
    for row, expected in zip(record["dev"], recipe["dev"], strict=True):
        check((row["epoch"], row["total"]) == (expected["epoch"], expected["total"]), "wrong dev")
    check(digest(folder / "grc.final.pt") == record["final_sha256"], "wrong checkpoint")
    panel = read(folder / "parity.json")
    record["precision"] = {}
    for kind in ("f32", "q8"):
        path = folder / f"grc-{kind}.gguf"
        stats = panel["models"][str(path)]
        check(len(panel["diff"][str(path)]) == stats["sentences"], "missing native diff")
        record["precision"][kind] = dict(stats, sha256=digest(path), size=path.stat().st_size)
    if (folder / "q8-sweep.json").exists():
        record["sweep"] = read(folder / "q8-sweep.json")
    return record


def evaluate(paths, payload, labels, excluded, pairs, *, include_tags=False):
    keep = [i for i in range(len(labels)) if i not in excluded]
    gold = [labels[i] for i in keep]
    scores = {}
    for name, path in paths.items():
        predictions, _ = predict(Path("build/eval-crisp-ar"), path, "grc", payload, labels)
        scores[name] = [predictions[i] for i in keep]
    comparisons = {}
    for before, after in pairs:
        old, new = scores[before], scores[after]
        record = compare(gold, old, new)
        if include_tags:
            totals, hits_before, hits_after = Counter(), Counter(), Counter()
            confusion_before, confusion_after = Counter(), Counter()
            for row, left, right in zip(gold, old, new, strict=True):
                for tag, b, a in zip(row, left, right, strict=True):
                    if tag is None:
                        continue
                    totals[tag] += 1
                    hits_before[tag] += b == tag
                    hits_after[tag] += a == tag
                    if b != tag:
                        confusion_before[(tag, str(b))] += 1
                    if a != tag:
                        confusion_after[(tag, str(a))] += 1
            record["by_tag"] = {
                tag: dict(total=totals[tag], before=hits_before[tag], after=hits_after[tag])
                for tag in sorted(totals)
            }
            record["confusions"] = [
                dict(expected=tag, predicted=label, before=confusion_before[tag, label],
                     after=confusion_after[tag, label])
                for tag, label in sorted(confusion_before.keys() | confusion_after.keys())
            ]
        comparisons[f"{before}_to_{after}"] = record
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--loss-study", action="store_true")
    args = parser.parse_args()
    arms = ("full", "focused", "focal") if args.loss_study else ARMS
    pairs = (("released", "full"), ("full", "focused"), ("full", "focal")) if args.loss_study else (
        ("released", "full"), ("capped", "full"), ("full", "edition"),
    )
    shipped = baseline("grc")["paired"]
    paths = dict(released=Path("baseline/grc.gguf"))
    check(digest(paths["released"]) == shipped["sha256"]["candidate"], "wrong baseline")
    recipe = read(V3.parent / "refinement/grc.pos.json")
    result = dict(released=digest(paths["released"]), arms={})
    for arm in arms:
        result["arms"][arm] = verify_arm(Path(arm), recipe)
        paths[arm] = Path(arm) / "grc-q8.gguf"
    test = Path("perseus.jsonl")
    check(digest(test) == shipped["sha256"]["data"], "wrong Perseus input")
    payload, labels = read_test(test)
    result["perseus"] = evaluate(paths, payload, labels, set(), pairs, include_tags=args.loss_study)
    check(result["perseus"]["released_to_full"]["baseline_correct"] ==
          shipped["candidate_correct"], "release count differs")
    rows = Path("grc.soft.jsonl")
    check(digest(rows) == recipe["source"], "wrong exclusion file")
    sentences, _ = inputs(read(SOURCES)["grc_proiel"], Path("data"))
    with rows.open(encoding="utf-8") as f:
        marks = overlaps((s.forms for s in sentences), f)
    payload = "".join(" ".join(s.forms) + "\n" for s in sentences).encode()
    labels = [[t if t in POS else None for t in s.tags] for s in sentences]
    result["proiel_screened"] = evaluate(
        paths, payload, labels, marks["sentence"] | marks["phrase"], pairs,
        include_tags=args.loss_study,
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for key in ("perseus", "proiel_screened"):
        for pair, row in result[key].items():
            print(key, pair, row["baseline_correct"], row["candidate_correct"], row["tokens"], flush=True)


if __name__ == "__main__":
    main()
