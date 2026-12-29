"""Evaluate Hebrew rare-word training in native GGML on frozen splits."""
import argparse
from collections import Counter
import json
from pathlib import Path

from eval_spans import dataset
from eval_v3 import predict
from hebrew_biblical_source import SOURCE, exclusions
from hebrew_library_source import BOOKS, UNUSED, chapters
from paired_pos import compare
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import check, digest, read
from transfer_pos import ROOT, SOURCES, inputs, keys


def retained(path, pin):
    check(digest(path) == pin, "unexpected Hebrew partition")
    return [json.loads(line) for line in path.read_text().splitlines()]


def evaluate(models, words, labels, vocabulary):
    payload = "".join(" ".join(row) + "\n" for row in words).encode()
    binary = Path("build/eval-crisp-ar")
    baseline = predict(binary, models["library"], "he", payload, labels)[0]
    masks = {
        "all": labels,
        "unseen": [[t if w not in vocabulary else None for w, t in zip(forms, tags, strict=True)]
                   for forms, tags in zip(words, labels, strict=True)],
        "proper": [[t if t == "PROPN" else None for t in tags] for tags in labels],
    }
    result = {}
    for name, model in models.items():
        prediction = baseline if name == "library" else predict(binary, model, "he", payload, labels)[0]
        scores = {key: compare(mask, baseline, prediction)
                  for key, mask in masks.items() if any(any(row) for row in mask)}
        errors = Counter((gold, guess) for tags, guesses in zip(labels, prediction, strict=True)
                         for gold, guess in zip(tags, guesses, strict=True)
                         if gold is not None and gold != guess)
        scores["errors"] = [[gold, guess, count] for (gold, guess), count in errors.most_common(12)]
        result[name] = scores
    print({name: {s: (v["candidate_correct"], v["tokens"]) for s, v in report.items()
                  if s != "errors"} for name, report in result.items()}, flush=True)
    return result


def candidate(name, sha):
    folder = Path(name)
    training = read(folder / "training.json")
    check(training["checkpoint"] == sha and training["weights"] == digest(folder / "final.pt"),
          "unexpected checkpoint or final weights")
    ranks = [r["pointed"]["correct"] + r["bare"]["correct"] for r in training["history"]]
    check(training["selected_epoch"] == ranks.index(max(ranks)) + 1
          and len(ranks) == training["epochs"], "wrong development choice")
    parity = read(folder / "parity.json")
    file = folder / "he-q8.gguf"
    stats = parity["models"][str(file)]
    if stats["exact_tokens"] != stats["total_tokens"]:
        choices = [item for item in read(folder / "q8-sweep.json").values()
                   if item["exact_tokens"] == item["total_tokens"]]
        check(bool(choices), "no matching precision recipe")
        stats = min(choices, key=lambda x: x["bytes"])
        file = folder / "he_v3_md-mixed.gguf"
        check(file.stat().st_size == stats["bytes"], "mixed precision export mismatch")
    training["precision"] = dict(stats, sha256=digest(file), file=str(file), bytes=file.stat().st_size)
    return training, file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    source = read(Path("he.library-source.json"))
    partitions = {key: retained(Path(f"he.library-{key}.jsonl"), sha)
                  for key, sha in source["sha256"].items()}
    catalogue = ROOT / "examples/wasm-nlp"
    sha = read(catalogue / "variants.json")["he-biblical-library"]["sha256"]
    models = {"library": Path("baseline/library.gguf")}
    check(digest(models["library"]) == sha, "unexpected library release")
    report = dict(biblical={}, fresh={}, modern={}, training={},
                  released=sha, source=source["source"])
    if not args.baseline_only:
        for name in ("control", "rare"):
            report["training"][name], models[name] = candidate(name, sha)
        # Freeze the candidate choice on Ruth before opening the two unused books.
        scores = {name: max(row["pointed"]["correct"] + row["bare"]["correct"]
                            for row in run["history"])
                  for name, run in report["training"].items()}
        report["development_choice"] = max(scores, key=scores.get)
        report["development_correct"] = scores
    train = partitions["train"]
    vocabulary = {w for row in train for col in (1, 2) for w in row[col]}
    for part in BOOKS.values():
        for style, col in (("bare", 1), ("pointed", 2)):
            print(part, style, flush=True)
            rows = partitions[part]
            report["biblical"][part + "-" + style] = evaluate(
                models, [r[col] for r in rows], [r[3] for r in rows], vocabulary)
    if not args.baseline_only:
        references = {k for forms in exclusions() for k in keys(forms)}
        references.update(k for rows in partitions.values() for row in rows for k in keys(row[1]))
        frozen = chapters(read(SOURCE), only_unused=True)
        for group, part in zip(sorted(UNUSED), ("judges", "malachi"), strict=True):
            rows = [r for chapter, rows in frozen.items() if int(chapter[:2]) == group for r in rows]
            screened = [row for row in rows if references.isdisjoint(keys(row[1]))]
            check(bool(screened), "empty fresh book")
            fresh = report["fresh"][part] = dict(total_verses=len(rows), retained_verses=len(screened))
            for style, col in (("bare", 1), ("pointed", 2)):
                print(part, style, flush=True)
                fresh[style] = evaluate(models, [r[col] for r in screened],
                                        [r[3] for r in screened], vocabulary)
    knesset = read(MANIFEST)["iahlt-knesset"]
    rows = dataset(read_pinned(Path("data"), knesset["splits"]["test"])[".conllu"])[0]
    for name, sample in (("iahlt-knesset", rows),
                         ("he_htb", inputs(read(SOURCES)["he_htb"], Path("data"))[0])):
        labels = [[t if t in POS else None for t in row.tags] for row in sample]
        print(name, flush=True)
        report["modern"][name] = evaluate(models, [row.forms for row in sample], labels, vocabulary)
    file = "hebrew-oov-baseline.json" if args.baseline_only else "hebrew-oov.json"
    Path(file).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
