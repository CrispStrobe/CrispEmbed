"""Measure the matched Hebrew POS fits on Biblical and held-out historical text."""

from collections import Counter
import json
from pathlib import Path

from eval_v3 import predict
from hebrew_clitic_eval import BINARY
from hebrew_clitic_prior import prepare
from hebrew_vowel_compare import compare_models
from paired_pos import compare
from report_refinement import V3, read

ARMS = ("historical-control", "historical-biblical", "historical-postrab")


def historical_panels():
    source = read(Path("he.historical-source.json"))["partitions"]
    test = prepare(Path("he.historical-test.jsonl"), source["test"])
    new = prepare(Path("he.historical-train.jsonl"), source["train"])
    clitic = read(V3.parent / "hebrew-clitics/source.json")["partitions"]["train"]
    biblical = prepare(Path("he.clitics-train.jsonl"), clitic)
    known = {w for r in biblical for w in r[1]}
    additional = Counter(
        tag
        for r in new
        for w, tag in zip(r[1], r[4], strict=True)
        if w not in known and tag
    )
    forms = [r[1] for r in test]
    payload = "".join(" ".join(row) + "\n" for row in forms).encode("utf-8")
    raw_gold = [r[3] for r in test]
    mapped_gold = [r[4] for r in test]
    models = {
        "released": Path("released.gguf"),
        **{a: Path(a, "release.gguf") for a in ARMS},
    }
    guesses = {
        name: predict(BINARY, model, "he", payload, mapped_gold)[0]
        for name, model in models.items()
    }
    parts = {
        work: [i for i, row in enumerate(test) if row[0].startswith(work + "/")]
        for work in ("רשי_לתורה", "ספר_מהריל")
    }
    parts["all"] = list(range(len(test)))
    report = {"new_bare_form_train_targets": dict(additional), "panels": {}}
    for panel, indices in parts.items():
        subset = lambda rows: [rows[i] for i in indices]
        reports = {}
        for tagset, gold in (("original", raw_gold), ("aux_as_verb", mapped_gold)):
            reports[tagset] = {
                name: compare(subset(gold), subset(guesses["released"]), subset(pred))
                for name, pred in guesses.items()
            }
        report["panels"][panel] = reports
    Path("historical-holdout.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "New source targets on forms unseen in Biblical training:",
        dict(additional),
        flush=True,
    )


if __name__ == "__main__":
    compare_models(ARMS, Path("historical-paired.json"), [(ARMS[1], ARMS[2])])
    historical_panels()
