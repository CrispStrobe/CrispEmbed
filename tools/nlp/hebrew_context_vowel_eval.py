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
    base = Path("modern.gguf")
    receipt = dict(
        reference_sha256=digest(base),
        models={p.parent.name: digest(p) for p in models},
        spelling="All modern and historical input uses bare spelling.",
        panels={},
    )
    for key, rows in panels.items():
        targets = [row[2] for row in rows]
        payload = "".join(" ".join(row[1]) + "\n" for row in rows).encode("utf-8")
        original = predict(Path("build/eval-crisp-ar"), base, "he", payload, targets)[0]
        values = {base.stem: compare(targets, original, original)}
        for path in models:
            candidate = predict(
                Path("build/eval-crisp-ar"), path, "he", payload, targets
            )[0]
            values[path.parent.name] = compare(targets, original, candidate)
        print(key, {k: v["candidate_correct"] for k, v in values.items()}, flush=True)
        receipt["panels"][key] = values
    Path("he.context-vowel-native.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
