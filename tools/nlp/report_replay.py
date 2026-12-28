"""Verify held-out native replays for the splitter and POS experiments."""

import argparse
import json
from pathlib import Path

from report_context import audit, baseline
from report_followup import summarize_against
from report_refinement import check, digest, read, V3


def collect(directory, lang):
    original = baseline(lang)
    run = read(directory / "dev.json")
    reference = read(V3.parent / "context/matched.json")[lang]["runs"][0]
    check(run["language"] == lang and run["dev"], "missing development measurements")
    for field in ("parent", "input", "total"):
        check(run[field] == reference[field], f"unexpected {field}")
    check(run["selected"] == run["dev"].index(max(run["dev"])), "wrong development winner")
    check(digest(directory / "split.pt") == run["splitter"], "splitter changed")
    if run["selected"]:
        check(digest(directory / "best.pt") == run["weights"], "weights changed")
        result = summarize_against(directory, lang, original)
        paired = result["paired"]
        check(paired["candidate_correct"] - paired["baseline_correct"] ==
              paired["fixed"] - paired["broken"], "inconsistent changes")
        run["evaluation"] = result
        run["summary"] = audit(result)
        if (directory / "q8-sweep.json").exists():
            run["sweep"] = read(directory / "q8-sweep.json")
    else:
        check(not (directory / "best.pt").exists(), "unexpected checkpoint")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", nargs="+", type=Path,
                        help="one or more context/LANG directories")
    args = parser.parse_args()
    report = {}
    for folder in args.folders:
        key = str(folder)
        check(key not in report and not folder.is_absolute() and ".." not in folder.parts,
              "use distinct paths relative to the experiment root")
        run = collect(folder, folder.name)
        report[key] = run
        print(key, run["dev"], run.get("summary", {}).get("correct", "epoch zero"))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
