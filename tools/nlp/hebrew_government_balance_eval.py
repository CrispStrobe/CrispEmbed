"""Measure class-weighted Hebrew POS on reserved government publishers."""

import json
from pathlib import Path

from eval_v3 import compare as changes
from eval_v3 import predict, score
from hebrew_clitic_prior import prepare
from hebrew_government_eval import changed_tensors
from hebrew_split_ceiling import BINARY, oracle_panels, payload
from paired_pos import compare
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-government"


def macro_f1(per_tag, labels):
    values = {}
    predicted = {label: row["correct"] for label, row in per_tag.items()}
    for row in per_tag.values():
        for label, n in row["errors"].items():
            predicted[label] = predicted.get(label, 0) + n
    for label in labels:
        if label in per_tag:
            entry = per_tag[label]
            values[label] = 2 * entry["correct"] / (entry["total"] + predicted[label])
    return dict(average=sum(values.values()) / len(values), per_tag=values)


def main():
    earlier = read(DOCS / "validation.json")
    published = Path("modern.gguf")
    previous_government = Path("government-head-government/he-q8.gguf")
    check(
        digest(published) == earlier["native"]["reference_sha256"],
        "wrong published model",
    )
    check(
        digest(previous_government) == earlier["native"]["models"]["government"],
        "wrong earlier government model",
    )
    partitions = read(Path("he.government-partitions.json"))["partitions"]
    fresh = read(Path("he.government-reservation.json"))
    original = oracle_panels()
    panels = {
        "government-reservation": prepare(
            Path("he.government-fresh-test.jsonl"), fresh
        ),
        "previous-government-test": prepare(
            Path("he.government-test.jsonl"), partitions["test"]
        ),
        **{
            name: original[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    models = {
        "published": published,
        "previous-government": previous_government,
        "unweighted-macro": Path("government-head-unweighted-macro/he-q8.gguf"),
        "balanced": Path("government-head-balanced/he-q8.gguf"),
    }
    fit = read(Path("government-head-balanced/training.json"))
    macro_tags = fit["source"]["dev_macro_tags"]
    report = dict(
        reservation=fresh,
        macro_tags_selected_on_government_development=macro_tags,
        models={name: digest(path) for name, path in models.items()},
        tensors=changed_tensors(models["unweighted-macro"], models["balanced"]),
        panels={},
    )
    for name, rows in panels.items():
        labels = [r[4] for r in rows]
        text = payload([r[1] for r in rows])
        predictions = {
            label: predict(BINARY, model, "he", text, labels)[0]
            for label, model in models.items()
        }
        published_tags = predictions["published"]
        pair = {
            label: compare(labels, published_tags, predicted)
            for label, predicted in predictions.items()
        }
        pair["balanced-vs-unweighted"] = compare(
            labels, predictions["unweighted-macro"], predictions["balanced"]
        )
        pair["balanced-vs-previous-government"] = compare(
            labels, predictions["previous-government"], predictions["balanced"]
        )
        by_tag = {
            label: score(labels, predicted)["per_tag"]
            for label, predicted in predictions.items()
        }
        macro = {label: macro_f1(tags, macro_tags) for label, tags in by_tag.items()}
        precision = {}
        for label in ("unweighted-macro", "balanced"):
            full = models[label].with_name("he-f32.gguf")
            reference = predict(BINARY, full, "he", text, labels)[0]
            precision[label] = dict(
                f32_sha256=digest(full),
                paired=compare(labels, reference, predictions[label]),
                changes=changes(labels, reference, predictions[label]),
            )
        report["panels"][name] = dict(
            paired=pair, per_tag=by_tag, macro=macro, precision=precision
        )
        print(name, {k: v["candidate_correct"] for k, v in pair.items()}, flush=True)
    Path("he.government-balance-native.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
