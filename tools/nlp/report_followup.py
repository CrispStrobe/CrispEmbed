"""Verify continuation and hard-label evaluations against the published Q8 files."""

import json
from pathlib import Path

from report_refinement import V3, check, digest, read, summarize


def main():
    published = read(V3.parent / "distilled/distillation.json")
    report = {}
    for trial, lang in (("refined", "ar"), ("refined", "fa"), ("hard", "ar")):
        base = published[lang]
        run = read(Path(f"{lang}.{trial}.json"))
        check(run["parent"] == base["weights"], "wrong development baseline")
        check(run["input"] == base["input"], "training rows differ")
        check(run["splitter"] == base["splitter"], "splitter differs")
        if trial == "hard":
            for key in ("seed", "train_tokens", "total"):
                check(run[key] == base[key], f"unmatched control {key}")
            check(len(run["dev"]) == len(base["dev"]), "epoch budget differs")
            check(run["temperature"] is None, "control used soft targets")
        else:
            check(all(d["total"] == base["total"] for d in run["dev"]), "dev size")
        directory = Path("followup") / trial / lang
        original = base["evaluation"]
        result = summarize_against(directory, lang, original)
        run["weights"] = digest(Path(f"{lang}.{trial}.pt"))
        run["evaluation"] = result
        sweep = directory / "q8-sweep.json"
        if sweep.exists():
            run["sweep"] = read(sweep)
        report[f"{lang}_{trial}"] = run
        paired = result["paired"]
        print(
            lang,
            trial,
            result["pos"],
            result["span_pos"]["f1"],
            paired["delta_points"],
            paired["sentence_percentile_95"],
        )
    Path("followup.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize_against(directory, lang, original):
    previous = original["paired"]
    result = summarize(
        directory,
        lang,
        dict(
            hits=previous["candidate_correct"],
            scored=previous["tokens"],
            panel=original["panel"],
        ),
        baseline_key=original["q8"],
    )
    check(
        result["paired"]["sha256"]["data"] == previous["sha256"]["data"],
        "comparison data changed",
    )
    return result


if __name__ == "__main__":
    main()
