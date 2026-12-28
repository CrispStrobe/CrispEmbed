"""Measure four Arabic POS continuations against the frozen Q8 on PADT and PUD."""

from collections import Counter
import json
from pathlib import Path
import time

from arabic_registers import ARMS, EPOCHS
from component_boundaries import evaluate
from eval_v3 import predict
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_context import baseline
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps, summarize

BINARY = Path("build/eval-crisp-ar")


def collect(arm, epochs=EPOCHS):
    path = Path(arm)
    train = read(path / "training.json")
    check(train["arm"] == arm and train["weights"] == digest(path / "final.pt"),
          "unexpected checkpoint")
    check(train["epochs"] == epochs and len(train["dev"]) == epochs + 1,
          "unexpected epoch count")
    panel = read(path / "parity.json")
    hashes = dict(row.split()[::-1] for row in (path / "sha256.txt").read_text().splitlines())
    train["precision"] = {}
    for kind in ("f32", "q8"):
        filename = path / f"ar-{kind}.gguf"
        scores = panel["models"][str(filename)]
        check(len(panel["diff"][str(filename)]) == scores["sentences"], "missing native diff")
        check(digest(filename) == hashes[str(filename)], "model changed")
        train["precision"][kind] = dict(scores, sha256=hashes[str(filename)],
                                        bytes=filename.stat().st_size)
    if (path / "q8-sweep.json").exists():
        train["sweep"] = read(path / "q8-sweep.json")
    return train


def confusions(ys, predictions):
    errors = Counter()
    for gold, actual in zip(ys, predictions, strict=True):
        for tag, guess in zip(gold, actual, strict=True):
            if tag is not None and tag != guess:
                errors[tag, guess] += 1
    return {a + "_to_" + b: errors[a, b] for a, b in (
        ("X", "NOUN"), ("NOUN", "X"), ("NOUN", "ADJ"), ("ADJ", "NOUN"),
        ("PROPN", "NOUN"), ("PROPN", "X"), ("NOUN", "PROPN"))}


def evaluate_model(rows, gold, model, excluded):
    payload = "".join(" ".join(row.forms) + "\n" for row in rows).encode()
    guesses = predict(BINARY, model, "ar", payload, gold)[0]
    result = dict(all=summarize(rows, guesses, set()), screened=summarize(rows, guesses, excluded),
                  errors=confusions(gold, guesses), raw=evaluate(BINARY, "ar", model, rows))
    return guesses, result


def main():
    released = Path("baseline/ar.gguf")
    previous = baseline("ar")["paired"]
    check(digest(released) == previous["sha256"]["candidate"], "unexpected baseline")
    source = Path("ar.soft.jsonl")
    alignment = read(Path("alignment.json"))
    check(digest(source) == alignment["pos"] and digest(Path("ar.split.pt")) ==
          read(V3.parent / "distilled/distillation.json")["ar"]["splitter"], "input mismatch")
    sources = {"padt": read(MANIFEST)["padt"], "ar_pud": read(SOURCES)["ar_pud"]}
    report = dict(released=digest(released), training={}, tests={})
    panels = {}
    for key, spec in sources.items():
        rows, _ = inputs(spec, Path("data"))
        gold = [[tag if tag in POS else None for tag in r.tags] for r in rows]
        with source.open() as stream:
            marks = overlaps((row.forms for row in rows), stream)
        excluded = marks["sentence"] | marks["phrase"]
        guesses, result = evaluate_model(rows, gold, released, excluded)
        prior = (previous["candidate_correct"] if key == "padt" else
                 read(V3.parent / "transfer/transfer.json")[key]["all"]["correct"])
        check(result["all"]["correct"] == prior, "release score drift")
        panels[key] = (rows, gold, excluded, {"released": guesses})
        report["tests"][key] = dict(source=spec, excluded=len(excluded),
                                    scores={"released": result}, paired={})
        print(key, "released", prior, flush=True)
    for arm in ARMS:
        end = time.monotonic() + 3600
        while not (Path(arm) / "sha256.txt").is_file():
            check(time.monotonic() < end, f"missing export for {arm}")
            time.sleep(3)
        run = collect(arm)
        check(run["alignment"] == alignment["aligned"] and run["original"] == digest(source)
              and run["splitter"] == digest(Path("ar.split.pt")), "training source mismatch")
        report["training"][arm] = run
        control = report["training"]["control"]
        for field in ("parent", "seed", "total", "counts"):
            check(run[field] == control[field], "unmatched runs")
        check(run["dev"][0] == control["dev"][0] and run["modern_updates"] + run["book_updates"] ==
              control["modern_updates"] + control["book_updates"], "unmatched budgets")
        for key, (rows, gold, excluded, predictions) in panels.items():
            current, metrics = evaluate_model(rows, gold, Path(arm) / "ar-q8.gguf", excluded)
            record = report["tests"][key]
            record["scores"][arm] = metrics
            predictions[arm] = current
            for other in ("released", *{"entities": ("control",), "modern": ("control",),
                                          "joint": ("modern", "entities")}.get(arm, ())):
                def keep(data):
                    return [values for i, values in enumerate(data) if i not in excluded]
                pair = compare(gold, predictions[other], current)
                check(pair["candidate_correct"] == metrics["all"]["correct"], "pair count mismatch")
                record["paired"][other + "_to_" + arm] = dict(
                    all=pair, screened=compare(keep(gold), keep(predictions[other]), keep(current)))
            print(key, arm, metrics["all"]["correct"], metrics["all"]["pos"], flush=True)
        Path("registers.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
