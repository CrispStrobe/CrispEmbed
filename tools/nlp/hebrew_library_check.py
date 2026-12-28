"""Measure library checkpoints on held-out books and modern controls in GGML."""

from collections import Counter
import json
from pathlib import Path

from eval_spans import dataset
from eval_v3 import predict
from hebrew_library_fit import BOOKS, EPOCHS, SEEDS
from paired_pos import compare
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import check, digest, read
from transfer_pos import ROOT, SOURCES, inputs


def exported(folder, parent, source):
    run = read(folder / "training.json")
    check(run["epochs"] == len(run["history"]) == EPOCHS and run["seed"] == int(folder.name)
          and run["weights"] == digest(folder / "final.pt") and run["parent"] == digest(parent)
          and run["sources"] == source["sha256"], "unexpected training run")
    scores = [r["pointed"]["correct"] + r["bare"]["correct"] for r in run["history"]]
    check(run["selected_epoch"] == scores.index(max(scores)) + 1, "wrong development choice")
    parity = read(folder / "parity.json")
    for suffix in ("f32", "q8"):
        file = folder / f"he-{suffix}.gguf"
        stats = parity["models"][str(file)]
        check(len(parity["diff"][str(file)]) == stats["sentences"], "missing native diff")
        run[suffix] = dict(stats, sha256=digest(file), bytes=file.stat().st_size)
    check(run["f32"]["exact_tokens"] == run["f32"]["total_tokens"], "F32 mismatch")
    if stats["exact_tokens"] != stats["total_tokens"]:
        sweep = read(folder / "q8-sweep.json")
        valid = [item for item in sweep.values() if item["exact_tokens"] == item["total_tokens"]]
        check(bool(valid), "no matching precision recipe")
        file = folder / "he_v3_md-mixed.gguf"
        best = min(valid, key=lambda x: x["bytes"])
        check(file.stat().st_size == best["bytes"], "mixed precision export mismatch")
        run["selected_precision"] = dict(best, sha256=digest(file))
    else:
        run["selected_precision"] = run["q8"]
    return run, file


def assess(models, words, labels, expected=None, seen=None):
    payload = "".join(" ".join(row) + "\n" for row in words).encode("utf-8")
    outputs = {role: predict(Path("build/eval-crisp-ar"), model, "he", payload, labels)[0]
               for role, model in models.items()}
    if expected:
        ref = compare(labels, outputs["general"], outputs["general"])
        check((ref["baseline_correct"], ref["tokens"]) == expected, "modern baseline changed")
    result = {}
    for role, predictions in outputs.items():
        stats = compare(labels, outputs["broader"], predictions)
        if seen is not None:
            tags, correct, errors = Counter(), Counter(), Counter()
            unseen = hits = 0
            for forms, gold, predicted in zip(words, labels, predictions, strict=True):
                for form, tag, guess in zip(forms, gold, predicted, strict=True):
                    if tag is None:
                        continue
                    tags[tag] += 1
                    correct[tag] += tag == guess
                    if tag != guess:
                        errors[tag, guess] += 1
                    if form not in seen:
                        unseen += 1
                        hits += tag == guess
            stats.update(unseen_tokens=unseen, unseen_correct=hits, correct_by_tag=dict(correct),
                         counts=dict(tags), errors=[[a, b, n] for (a, b), n in errors.most_common(5)])
        result[role] = stats
    print({k: (v["candidate_correct"], v["tokens"]) for k, v in result.items()}, flush=True)
    return result


def main():
    source = read(Path("he.library-source.json"))
    report = dict(sources=source, training={}, biblical={}, modern={})
    models = {"general": Path("baseline/he.gguf"), "broader": Path("baseline/broader.gguf")}
    for role, name, key in (("general", "models", "he"),
                            ("broader", "variants", "he-biblical-broader")):
        card = read(ROOT / f"examples/wasm-nlp/{name}.json")[key]
        check(digest(models[role]) == card["sha256"], "published checkpoint changed")
    for seed in SEEDS:
        role = str(seed)
        report["training"][role], models[role] = exported(Path(role), models["general"], source)

    def partition(part):
        file = Path(f"he.library-{part}.jsonl")
        check(digest(file) == source["sha256"][part], "wrong book partition")
        return list(map(json.loads, file.read_text(encoding="utf-8").splitlines()))

    seen = {word for row in partition("train") for col in (1, 2) for word in row[col]}
    for part in BOOKS.values():
        if part == "dev":
            continue
        rows = partition(part)
        for style, col in (("bare", 1), ("pointed", 2)):
            print(part, style, flush=True)
            result = assess(models, [r[col] for r in rows], [r[3] for r in rows], seen=seen)
            if part in ("jonah", "esther"):
                known = {"jonah": (449, 418), "esther": (1771, 1709)}
                check(result["broader"]["candidate_correct"] == known[part][col - 1],
                      "earlier biblical control changed")
            report["biblical"][part + "-" + style] = result
    for name in ("iahlt-knesset", "he_htb"):
        if name == "iahlt-knesset":
            spec = read(MANIFEST)[name]
            rows = dataset(read_pinned(Path("data"), spec["splits"]["test"])[".conllu"])[0]
            expected = (1693, 1844)
        else:
            spec = read(SOURCES)[name]
            rows = inputs(spec, Path("data"))[0]
            expected = (6921, 8494)
        labels = [[tag if tag in POS else None for tag in row.tags] for row in rows]
        result = assess(models, [row.forms for row in rows], labels, expected)
        report["modern"][name] = dict(source=spec["splits"]["test"], comparisons=result)
    Path("hebrew-library.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
