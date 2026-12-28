"""Measure the matched Hebrew exports on Esther, Jonah and modern controls."""

import argparse
import json
from pathlib import Path

from eval_spans import dataset
from eval_v3 import predict
from hebrew_broader_fit import BOOKS, STEPS
from paired_pos import compare
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import check, digest, read
from transfer_pos import ROOT, SOURCES, inputs


def assess(binary, models, payload, labels, expected=None):
    predictions = {
        role: predict(binary, model, "he", payload.encode("utf-8"), labels)[0]
        for role, model in models.items()
    }
    if expected is not None:
        measured = compare(labels, predictions["general"], predictions["general"])
        check((measured["baseline_correct"], measured["tokens"]) == expected, "control changed")
    return {
        role: {base: compare(labels, predictions[base], predictions[role]) for base in baselines}
        for role, baselines in (("published", ("general",)),
                                ("genesis", ("published",)),
                                ("broader", ("published", "genesis")))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = Path("build/eval-crisp-ar")
    models = {r: Path("baseline") / f for r, f in
              (("general", "he.gguf"), ("published", "he-biblical.gguf"))}
    for model, manifest, key in (
        (models["general"], "models.json", "he"),
        (models["published"], "variants.json", "he-biblical"),
    ):
        card = read(ROOT / "examples/wasm-nlp" / manifest)[key]
        check(digest(model) == card["sha256"], "wrong published checkpoint")
    source = read(Path("he.broader-source.json"))
    runs = {}
    for arm in BOOKS:
        folder = Path(arm)
        run = read(folder / "training.json")
        check(run["steps"] == STEPS and run["weights"] == digest(folder / "final.pt")
              and run["parent"] == digest(models["published"])
              and run["sources"] == source["sha256"], "unexpected training run")
        for suffix in ("f32", "q8"):
            file = folder / f"he-{suffix}.gguf"
            stats = read(folder / "parity.json")["models"][str(file)]
            if suffix == "f32":
                check(stats["exact_tokens"] == stats["total_tokens"], "F32 reference mismatch")
            else:
                run["q8"] = dict(stats, sha256=digest(file))
        models[arm] = file
        if stats["exact_tokens"] != stats["total_tokens"]:
            sweep = read(folder / "q8-sweep.json")
            valid = [item for item in sweep.values() if item["exact_tokens"] == item["total_tokens"]]
            check(bool(valid), "no quantization variant matches the native reference")
            mixed = folder / "he_v3_md-mixed.gguf"
            best = min(valid, key=lambda x: x["bytes"])
            check(mixed.stat().st_size == best["bytes"], "mixed precision export mismatch")
            models[arm] = mixed
            run["selected_precision"] = dict(best, sha256=digest(mixed))
        else:
            run["selected_precision"] = run["q8"]
        runs[arm] = run
    check(runs["genesis"]["history"][0] == runs["broader"]["history"][0]
          and runs["genesis"]["seed"] == runs["broader"]["seed"], "unmatched fits")
    report = dict(training=runs, sources=source, biblical={}, modern={})
    for part in ("test", "esther"):
        path = Path(f"he.broader-{part}.jsonl")
        check(digest(path) == source["sha256"][part], "wrong held-out partition")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for style, col in (("bare", 1), ("pointed", 2)):
            labels = [r[3] for r in rows]
            payload = "".join(" ".join(row[col]) + "\n" for row in rows)
            pairs = assess(binary, models, payload, labels)
            if part == "test" and style == "pointed":
                check(pairs["published"]["general"]["candidate_correct"] == 356,
                      "published Jonah result changed")
            report["biblical"][part + "-" + style] = pairs
            print(part, style, {k: next(iter(v.values()))["candidate_correct"]
                                for k, v in pairs.items()}, flush=True)
    for name in ("iahlt-knesset", "he_htb"):
        if name == "iahlt-knesset":
            spec = read(MANIFEST)[name]
            rows = dataset(read_pinned(Path("data"), spec["splits"]["test"])[".conllu"])[0]
            expected = (1693, 1844)
        else:
            spec = read(SOURCES)[name]
            rows = inputs(spec, Path("data"))[0]
            expected = (6921, 8494)
        payload = "".join(" ".join(row.forms) + "\n" for row in rows)
        labels = [[tag if tag in POS else None for tag in row.tags] for row in rows]
        pairs = assess(binary, models, payload, labels, expected)
        report["modern"][name] = dict(source=spec["splits"]["test"], comparisons=pairs)
        print(name, {k: next(iter(v.values()))["candidate_correct"] for k, v in pairs.items()},
              flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
