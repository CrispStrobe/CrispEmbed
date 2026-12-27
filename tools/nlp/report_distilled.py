"""Audit trained checkpoints and aggregate paired comparisons without source text."""

import json
from pathlib import Path

from report_refinement import V3, check, digest, read, summarize


def held(path):
    return [
        row for row in path.read_bytes().splitlines() if json.loads(row)[0] != "train"
    ]


def main():
    report = {}
    original = read(V3 / "scorecard.json")
    previous = V3.parent / "refinement"
    variants = read(previous / "candidates.json")
    pins = dict(
        row.split()[::-1] for row in (V3 / "train.sha256").read_text().splitlines()
    )
    pins.update(
        {
            "he.best.pt": "8733673994d05339e4fd194193213b860313266192c9c4e2f0ca9a0f6f2943bf",
            "grc.best.pt": "a661993f28b982769eeff76963c352a9f6072f79b8c18a549d7440e9487892d7",
        }
    )
    for lang in ("ar", "he", "fa", "grc", "la"):
        raw = Path(f"{lang}.raw")
        source = read(V3 / f"{lang}.expand.jsonl.receipt.json")
        check(digest(raw) == source["input_sha256"], "baseline source mismatch")
        if lang in ("ar", "grc"):
            expanded = Path("extended") / raw
            check(held(raw) == held(expanded), "held-out rows changed")
            raw = expanded
        run = read(Path(f"{lang}.soft.json"))
        name = f"{lang}.best.pt" if lang in variants else f"{lang}.pos.pt"
        check(run["parent"] == pins[name], "unexpected development reference")
        check(run["splitter"] == pins.get(f"{lang}.split.pt"), "wrong splitter")
        rows = Path(f"{lang}.soft.jsonl")
        receipt = read(Path(str(rows) + ".receipt.json"))
        check(receipt["input_sha256"] == digest(raw), "wrong raw input")
        check(run["input"] == digest(rows) == receipt["output_sha256"], "wrong rows")
        if lang != "ar":
            expected = read(previous / "refinement.json")
            pin = (
                expected["expanded_greek"]["training"]["source"]
                if lang == "grc"
                else expected[lang]["input"]
            )
            check(run["input"] == pin, "training rows changed")
        run["weights"] = digest(Path(f"{lang}.soft.pt"))
        check(run["selected"] == run["dev"].index(max(run["dev"])) + 1, "wrong epoch")
        report[lang] = run
        base = original[lang]["compact"]
        if lang in variants:
            old = variants[lang]["paired"]
            base = dict(
                hits=old["candidate_correct"],
                scored=old["tokens"],
                panel={
                    f"compact/{lang}/{lang}_v3_md-q8_0.gguf": {
                        "sha256": old["sha256"]["candidate"]
                    }
                },
            )
        trials = [(Path("."), run, max(run["dev"]) > run["baseline"])]
        root = Path("replay")
        extra = root / f"{lang}.refined.json"
        if extra.exists():
            trial = read(extra)
            check(trial["input"] == run["input"], "continuation data differs")
            check(trial["parent"] == run["weights"], "continuation parent differs")
            check(trial["splitter"] == run["splitter"], "continuation splitter differs")
            steps = [v["correct"] for v in trial["dev"]]
            check(steps[0] == max(run["dev"]), "development reference changed")
            check(
                steps.index(max(steps)) == trial["selected"],
                "continuation epoch mismatch",
            )
            run["continuation"] = trial
            trials.append((root, trial, max(steps) > max(steps[0], run["baseline"])))
        for location, record, accepted in trials:
            if not accepted:
                continue
            folder = location / "distilled" / lang
            ev = summarize(folder, lang, base)
            check(
                ev["paired"]["sha256"]["data"]
                == receipt["external_exclusions"][0]["sha256"],
                "test file differs",
            )
            if (folder / "q8-sweep.json").exists():
                ev["sweep"] = read(folder / "q8-sweep.json")
            if (folder / "original.json").exists():
                old = read(folder / "original.json")
                check(
                    old["sha256"]["candidate"] == ev["paired"]["sha256"]["candidate"]
                    and old["sha256"]["data"] == ev["paired"]["sha256"]["data"]
                    and old["candidate_correct"] == ev["paired"]["candidate_correct"]
                    and old["baseline_correct"] == original[lang]["compact"]["hits"]
                    and old["sha256"]["baseline"]
                    == variants[lang]["paired"]["sha256"]["baseline"],
                    "wrong original comparison",
                )
                ev["original"] = old
            record["evaluation"] = ev
    Path("distillation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
