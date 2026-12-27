"""Measure the Latin editions Q8 on the same raw-text inputs as the transfer study."""

import json
from pathlib import Path

from eval_spans import evaluate, metrics, total
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs


def main():
    report = read(Path("result.json"))
    model = Path("names/la-q8.gguf")
    run = report["training"]["names"]
    check(digest(model) == run["precision"]["q8"]["sha256"], "wrong candidate")
    baseline = read(V3.parent / "transfer/transfer.json")
    results = {}
    for key, source in read(SOURCES).items():
        if source["language"] != "la":
            continue
        reference = baseline[key]
        check(reference["model"] == report["released"], "wrong baseline")
        check(reference["test"] == report["tests"][key]["test"] == source["splits"]["test"],
              "test pins differ")
        sentences, counts = inputs(source, Path("data"))
        scores = evaluate(Path("build/eval-crisp-ar"), model, "la", sentences)
        candidate = metrics(total(scores.values()), total(counts.values()))
        previous = reference["full_upos"]
        check(candidate["coverage"] == previous["coverage"], "coverage changed")
        check(candidate["pretokenized"]["tokens"] == report["tests"][key]["scores"]["names"]["tokens"]
              + sum(s.tags.count("INTJ") for s in sentences), "tag inventory mismatch")
        results[key] = dict(released=previous, names=candidate, credit=source["credit"],
                            license=source["license"], revision=source["revision"],
                            test=source["splits"]["test"])
        print(key, previous["span_pos"]["f1"], candidate["span_pos"]["f1"], flush=True)
    check(set(results) == set(report["tests"]) - {"ittb"}, "incomplete Latin coverage")
    output = dict(released=report["released"], names=digest(model), tests=results)
    Path("raw-transfer.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
