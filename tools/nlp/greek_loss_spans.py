"""Score full POS and original text spans for the Greek weighted-loss study."""

import json
from pathlib import Path

from eval_spans import dataset, evaluate, total
from report_refinement import digest
from transfer_pos import SOURCES, inputs, overlaps


def main():
    data = Path("data")
    primary = data / "grc_perseus-ud-test.conllu"
    proiel = data / "grc_proiel-ud-test.conllu"
    main, _ = dataset(primary.read_text(encoding="utf-8"))
    extra, _ = inputs(json.loads(SOURCES.read_text())["grc_proiel"], data)
    with Path("grc.soft.jsonl").open(encoding="utf-8") as stream:
        marks = overlaps((sentence.forms for sentence in extra), stream)
    excluded = marks["sentence"] | marks["phrase"]
    screened = [sentence for i, sentence in enumerate(extra) if i not in excluded]
    panels = {"perseus": main, "proiel": extra, "proiel_screened": screened}
    report = {"files": {"perseus": digest(primary), "proiel": digest(proiel)}}
    for model in (Path("baseline/grc.gguf"), Path("focused/grc-q8.gguf")):
        results = {}
        for name, sentences in panels.items():
            counts = evaluate(Path("build/eval-crisp-ar"), model, "grc", sentences)
            results[name] = dict(total(counts.values()))
        report[str(model)] = dict(sha256=digest(model), counts=results)
    Path("raw.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
