"""Score government head continuation with native Q8 and the published model."""

import json
from pathlib import Path

import gguf
import numpy as np

from eval_v3 import compare as decision_changes
from eval_v3 import predict, score
from hebrew_clitic_prior import prepare
from hebrew_split_ceiling import BINARY, oracle_panels, payload
from paired_pos import compare
from report_refinement import V3, check, digest, read


def changed_tensors(control, government):
    a = gguf.GGUFReader(control)
    b = gguf.GGUFReader(government)
    changed = []
    for before, after in zip(a.tensors, b.tensors, strict=True):
        check(
            before.name == after.name
            and before.tensor_type == after.tensor_type
            and tuple(before.shape) == tuple(after.shape),
            "government export changed tensor layout",
        )
        if not np.array_equal(before.data.view(np.uint8), after.data.view(np.uint8)):
            changed.append(before.name)
    check(
        all(name.startswith("pos.upos_clf.") for name in changed),
        "non-POS tensor changed",
    )
    return dict(changed=changed, preserved=len(a.tensors) - len(changed))


def main():
    report = read(Path("he.government-partitions.json"))
    public = Path("modern.gguf")
    manifest = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    check(digest(public) == manifest["sha256"], "wrong published general Hebrew model")
    cohorts = oracle_panels()
    gov = prepare(Path("he.government-test.jsonl"), report["partitions"]["test"])
    models = {
        label: Path(f"government-head-{label}/he-q8.gguf")
        for label in ("control", "government")
    }
    result = dict(
        source=report,
        reference_sha256=digest(public),
        models={key: digest(path) for key, path in models.items()},
        tensors=changed_tensors(models["control"], models["government"]),
        panels={},
        per_tag={},
        precision={},
    )
    for name, rows in (
        ("government-document-test", gov),
        ("modern-knesset", cohorts["modern-knesset"]),
        ("rashi-maharil", cohorts["rashi-maharil"]),
        ("postrab-misc", cohorts["postrab-misc"]),
    ):
        words = payload([r[1] for r in rows])
        gold = [r[4] for r in rows]
        baseline = predict(BINARY, public, "he", words, gold)[0]
        guesses = {
            label: predict(BINARY, path, "he", words, gold)[0]
            for label, path in models.items()
        }
        scores = {
            key: compare(gold, baseline, value)
            for key, value in {"published": baseline, **guesses}.items()
        }
        scores["government-vs-control"] = compare(
            gold, guesses["control"], guesses["government"]
        )
        print(name, {k: v["candidate_correct"] for k, v in scores.items()}, flush=True)
        result["panels"][name] = scores
        result["per_tag"][name] = {
            key: score(gold, value)["per_tag"]
            for key, value in {"published": baseline, **guesses}.items()
        }
        precision = {}
        for label, model in models.items():
            full = model.with_name("he-f32.gguf")
            reference = predict(BINARY, full, "he", words, gold)[0]
            precision[label] = dict(
                f32_sha256=digest(full),
                paired=compare(gold, reference, guesses[label]),
                changes=decision_changes(gold, reference, guesses[label]),
            )
        result["precision"][name] = precision
    Path("he.government-native.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
