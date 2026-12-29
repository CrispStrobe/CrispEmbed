"""Measure legacy and expanded Hebrew labels with the native runtime."""

from collections import Counter
import json
from pathlib import Path

from eval_spans import dataset
from eval_v3 import predict
from hebrew_expanded_fit import ARMS, EPOCHS, SEED
from hebrew_oov_check import retained
from paired_pos import compare
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import check, digest, read
from transfer_pos import ROOT, SOURCES, inputs


def exported(name, model_sha, source):
    folder = Path(name)
    run = read(folder / "training.json")
    check(
        run["epochs"] == len(run["history"]) == EPOCHS
        and run["seed"] == SEED
        and run["arm"] == name
        and run["partitions"] == source["partitions"]
        and run["parent"] == model_sha
        and digest(folder / "final.pt") == run["weights"],
        "unexpected run or checkpoint",
    )
    scores = [
        r["expanded_pointed"]["correct"] + r["expanded_bare"]["correct"]
        for r in run["history"]
    ]
    check(
        run["selected_epoch"] == scores.index(max(scores)) + 1,
        "wrong development choice",
    )
    parity = read(folder / "parity.json")
    f32 = parity["models"][str(folder / "he-f32.gguf")]
    check(f32["exact_tokens"] == f32["total_tokens"], "F32 mismatch")
    selected = folder / "he-q8.gguf"
    precision = parity["models"][str(selected)]
    if precision["exact_tokens"] != precision["total_tokens"]:
        options = [
            v
            for v in read(folder / "q8-sweep.json").values()
            if v["exact_tokens"] == v["total_tokens"]
        ]
        check(options, "no verified Q8 recipe")
        precision = min(options, key=lambda x: x["bytes"])
        selected = folder / "he_v3_md-mixed.gguf"
        check(
            selected.stat().st_size == precision["bytes"],
            "mixed precision export mismatch",
        )
    run["full_precision"] = dict(f32, sha256=digest(folder / "he-f32.gguf"))
    run["precision"] = dict(
        precision,
        file=str(selected),
        sha256=digest(selected),
        bytes=selected.stat().st_size,
    )
    return run, selected


def audit_panels(parts, models):
    binary = Path("build/eval-crisp-ar")
    report = {}
    for book, rows in parts.items():
        for col, style in ((1, "bare"), (2, "pointed")):
            payload = "".join(" ".join(row[col]) + "\n" for row in rows).encode()
            gold = {
                "original": [row[3] for row in rows],
                "expanded": [row[4] for row in rows],
                "added": [
                    [
                        b if a is None else None
                        for a, b in zip(row[3], row[4], strict=True)
                    ]
                    for row in rows
                ],
            }
            outputs = {
                key: predict(binary, model, "he", payload, gold["expanded"])[0]
                for key, model in models.items()
            }
            scores = {}
            for key, pred in outputs.items():
                scores[key] = {
                    mask: compare(labels, outputs["names"], pred)
                    for mask, labels in gold.items()
                    if any(any(row) for row in labels)
                }
                counts, hits = Counter(), Counter()
                for labels, guesses in zip(gold["added"], pred, strict=True):
                    for tag, guess in zip(labels, guesses, strict=True):
                        if tag:
                            counts[tag] += 1
                            hits[tag] += tag == guess
                scores[key]["added_by_tag"] = {
                    tag: [hits[tag], total] for tag, total in counts.items()
                }
            report[f"{book}-{style}"] = scores
            print(
                book,
                style,
                {
                    k: [
                        (v[mask]["candidate_correct"], v[mask]["tokens"])
                        for mask in ("original", "expanded", "added")
                    ]
                    for k, v in scores.items()
                },
                flush=True,
            )
    return report


def modern_panels(models):
    result = {}
    binary = Path("build/eval-crisp-ar")
    spec = read(MANIFEST)["iahlt-knesset"]
    knesset = dataset(read_pinned(Path("data"), spec["splits"]["test"])[".conllu"])[0]
    htb = inputs(read(SOURCES)["he_htb"], Path("data"))[0]
    for name, rows in (("iahlt-knesset", knesset), ("he_htb", htb)):
        gold = [[tag if tag in POS else None for tag in row.tags] for row in rows]
        payload = "".join(" ".join(row.forms) + "\n" for row in rows).encode()
        out = {
            k: predict(binary, model, "he", payload, gold)[0]
            for k, model in models.items()
        }
        result[name] = {k: compare(gold, out["names"], v) for k, v in out.items()}
        print(
            name,
            {k: v["candidate_correct"] for k, v in result[name].items()},
            flush=True,
        )
    return result


def main():
    source = read(Path("he.expanded-source.json"))
    partitions = {
        key: retained(Path(f"he.expanded-{key}.jsonl"), spec["sha256"])
        for key, spec in source["partitions"].items()
        if key != "train"
    }
    catalog = read(ROOT / "examples/wasm-nlp/variants.json")
    models = {
        "names": Path("baseline/names.gguf"),
        "library": Path("baseline/library.gguf"),
    }
    for label, model in models.items():
        key = "he-biblical-library" + ("-names" if label == "names" else "")
        check(digest(model) == catalog[key]["sha256"], "unexpected release file")
    report = {"source": source, "training": {}}
    for arm in ARMS:
        report["training"][arm], models[arm] = exported(
            arm, digest(models["library"]), source
        )
    report["books"] = audit_panels(partitions, models)
    report["modern"] = modern_panels(models)
    Path("hebrew-expanded-pos.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
