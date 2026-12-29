"""Measure the modern and historical Hebrew POS models on frozen panels."""

from collections import Counter
import json
from pathlib import Path

from eval_v3 import predict
from hebrew_clitic_eval import BINARY
from hebrew_clitic_prior import prepare
from hebrew_expanded_eval import modern_panels
from paired_pos import compare
from report_refinement import V3, check, digest, read

ARMS = (
    "specialist-control",
    "specialist-gold",
    "specialist-lexical",
    "specialist-silver",
)
REFERENCE = "biblical-clitics"


def development_choice(arms):
    def score(arm):
        report = read(Path(arm, "training.json"))
        dev = report["history"][report["selected_epoch"]]
        return dev["word_correct"], dev["clitic_correct"]

    return max(arms[1:], key=score)


def paired_panel(rows, guesses, known):
    gold = [r[4] for r in rows]
    outcomes = {}
    for model, got in guesses.items():
        score = compare(gold, guesses[REFERENCE], got)
        counts = Counter()
        for row, labels, pred in zip(rows, gold, got, strict=True):
            for word, tag, label in zip(row[1], labels, pred, strict=True):
                if tag:
                    key = "seen" if word in known else "unseen"
                    counts[key + "_total"] += 1
                    counts[key + "_correct"] += label == tag
        score["strata"] = dict(counts)
        outcomes[model] = score
    return outcomes


def eval_main():
    base = V3.parent / "hebrew-clitics"
    model_card = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    models = {REFERENCE: Path("released.gguf"), "modern": Path("modern.gguf")}
    check(
        digest(models[REFERENCE]) == read(base / "pack.json")["sha256"]
        and digest(models["modern"]) == model_card["sha256"],
        "wrong published checkpoints",
    )
    arms = [a for a in ARMS if Path(a, "training.json").is_file()]
    check(arms[:3] == list(ARMS[:3]), "missing matched fits")
    selected = development_choice(arms)
    for arm in arms:
        models[arm] = Path(arm, "he-q8.gguf")
    receipt = read(Path("he.specialist-source.json"))
    rows = {
        k: prepare(Path(f"he.specialist-{k}.jsonl"), receipt["partitions"][k])
        for k in ("train", "dev", "test")
    }
    known = {w for row in rows["train"] for w in row[1]}
    reports = {
        "selected_on_hachinuch": selected,
        "panels": {},
        "models": {k: digest(v) for k, v in models.items()},
    }
    for part in ("dev", "test"):
        source = rows[part]
        gold = [r[4] for r in source]
        payload = "".join(" ".join(row[1]) + "\n" for row in source).encode()
        guesses = {
            k: predict(BINARY, p, "he", payload, gold)[0] for k, p in models.items()
        }
        members = {part: list(range(len(source)))}
        if part == "test":
            for work in ("רשי_לתורה", "ספר_מהריל"):
                members[work] = [
                    i for i, row in enumerate(source) if row[0].startswith(work + "/")
                ]
        for subset, indices in members.items():
            results = paired_panel(
                [source[i] for i in indices],
                {k: [r[i] for i in indices] for k, r in guesses.items()},
                known,
            )
            reports["panels"][subset] = results
            print(
                subset,
                [(k, v["candidate_correct"], v["tokens"]) for k, v in results.items()],
                flush=True,
            )
    controls = modern_panels(
        {
            "names": models["modern"],
            "biblical-clitics": models[REFERENCE],
            "control": models["specialist-control"],
            "specialist": models[selected],
        }
    )
    for panel in controls.values():
        panel["modern"] = panel.pop("names")
    reports["modern_controls"] = controls
    Path("he.specialist-native.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n"
    )
    print("Selected specialist", selected, flush=True)


if __name__ == "__main__":
    eval_main()
