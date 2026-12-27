"""Audit the shipped sentence taggers and collect hosted continuation evidence."""
import argparse
import json
from pathlib import Path

from report_followup import summarize_against
from report_refinement import V3, check, digest, read

ROOT = Path(__file__).resolve().parents[2]
LANGUAGES = ("ar", "fa", "grc", "he", "la")


def baseline(lang):
    if lang == "ar":
        run = read(V3.parent / "followup/followup.json")["ar_refined"]
    elif lang == "grc":
        run = read(V3.parent / "refinement/refinement.json")["expanded_greek"]
    else:
        run = read(V3.parent / "distilled/distillation.json")[lang]
        if lang == "la":
            run = run["continuation"]
    result = run["evaluation"]
    live = read(ROOT / "examples/wasm-nlp/models.json")[lang]
    check(result["paired"]["sha256"]["candidate"] == live["sha256"], "default changed")
    return result


def audit(result):
    tags = result["per_tag"]
    total = sum(tag["total"] for tag in tags.values())
    hits = sum(tag["correct"] for tag in tags.values())
    paired = result["paired"]
    check(total == paired["tokens"] and hits == paired["candidate_correct"], "tag totals differ")
    p = tags.get("PUNCT", dict(total=0, correct=0))
    confusions = sorted(
        ((count, tag, guess) for tag, row in tags.items() for guess, count in row["errors"].items()),
        reverse=True,
    )
    return dict(sha256=paired["sha256"]["candidate"], tokens=total, correct=hits,
                pos=hits / total, raw_f1=result["span_pos"]["f1"],
                without_punctuation=(hits - p["correct"]) / (total - p["total"]),
                gap_to_95=max(0, (95 * total + 99) // 100 - hits),
                largest_errors=confusions[:8])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="*", help="one context directory per run")
    parser.add_argument("--contrast", action="store_true", help="four preselected tag pairs")
    args = parser.parse_args()
    report = {}
    for lang in LANGUAGES:
        if args.contrast and lang == "la":
            continue
        original = baseline(lang)
        entry = report[lang] = dict(default=audit(original), runs=[])
        if lang == "grc":
            tags = original["per_tag"]
            check("PROPN" not in tags or tags["PROPN"]["total"] == 0, "Greek gold changed")
            entry["gold_noun_predicted_propn"] = tags["NOUN"]["errors"].get("PROPN", 0)
        print(lang, entry["default"], flush=True)
        for folder in args.runs:
            path = folder / lang
            dev = read(path / "dev.json")
            check(dev["language"] == lang and dev["selected"] == dev["dev"].index(max(dev["dev"])),
                  "invalid selection")
            if dev["selected"]:
                check(digest(path / "best.pt") == dev["weights"], "checkpoint changed")
                dev["evaluation"] = summarize_against(path, lang, original)
                dev["summary"] = audit(dev["evaluation"])
                if (path / "q8-sweep.json").exists():
                    dev["sweep"] = read(path / "q8-sweep.json")
            entry["runs"].append(dev)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
