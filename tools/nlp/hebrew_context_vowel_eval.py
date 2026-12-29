"""Measure post-Rabbinic vowel-supervised heads on fixed native POS panels."""

import json
from pathlib import Path

from eval_spans import dataset
from eval_v3 import predict
from hebrew_clitic_prior import prepare
from hebrew_historical_source import bare
from paired_pos import compare
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read

DOCS = V3.parent / "hebrew-clitics"


def compare_precision(targets, reference, quantized):
    result = compare(targets, reference, quantized)
    result["agreement"] = sum(
        a == b
        for gold, original, converted in zip(targets, reference, quantized, strict=True)
        for target, a, b in zip(gold, original, converted, strict=True)
        if target is not None
    )
    return result


def main():
    source = read(Path("he.transfer-source.json"))["panels"]
    panels = {
        key: prepare(Path(f"he.transfer-{key}.jsonl"), source[key])
        for key in ("misc", "shaarei-bare")
    }
    reference = read(DOCS / "historical-validation.json")["source"]["partitions"][
        "test"
    ]
    panels["rashi-maharil"] = [
        [r[0], r[1], r[3]] for r in prepare(Path("he.historical-test.jsonl"), reference)
    ]
    modern = read(MANIFEST)["iahlt-knesset"]["splits"]["test"]
    raw = read_pinned(Path("data"), modern)[".conllu"]
    panels["modern-knesset"] = [
        [str(i), [bare(w) for w in s.forms], s.tags]
        for i, s in enumerate(dataset(raw)[0])
    ]
    models = sorted(Path.cwd().glob("context-vowel-*/he-q8.gguf"))
    check(models, "no quantized vowel trial")
    full_precision = {
        model.parent.name: model.with_name("he-f32.gguf") for model in models
    }
    base = Path("modern.gguf")
    release = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    reference_sha = digest(base)
    check(reference_sha == release["sha256"], "wrong published general Hebrew model")
    receipt = dict(
        reference_sha256=reference_sha,
        models={p.parent.name: digest(p) for p in models},
        f32_models={name: digest(path) for name, path in full_precision.items()},
        spelling="All modern and historical input uses bare spelling.",
        panels={},
        matched={},
        quantization={},
    )
    for key, rows in panels.items():
        targets = [row[2] for row in rows]
        payload = "".join(" ".join(row[1]) + "\n" for row in rows).encode("utf-8")
        original = predict(Path("build/eval-crisp-ar"), base, "he", payload, targets)[0]
        predictions = {
            path.parent.name: predict(
                Path("build/eval-crisp-ar"), path, "he", payload, targets
            )[0]
            for path in models
        }
        values = {
            name: compare(targets, original, prediction)
            for name, prediction in {base.stem: original, **predictions}.items()
        }
        matched = {}
        for name, prediction in predictions.items():
            if name.endswith("-vowels"):
                prefix = name.removesuffix("-vowels")
                matched[prefix] = {
                    arm: compare(targets, predictions[f"{prefix}-{arm}"], prediction)
                    for arm in ("control", "within-spelling-shuffle")
                }
        print(key, {k: v["candidate_correct"] for k, v in values.items()}, flush=True)
        receipt["panels"][key] = values
        receipt["matched"][key] = matched
        receipt["quantization"][key] = {
            name: compare_precision(
                targets,
                predict(Path("build/eval-crisp-ar"), path, "he", payload, targets)[0],
                predictions[name],
            )
            for name, path in full_precision.items()
        }
    Path("he.context-vowel-native.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
