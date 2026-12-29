"""Verify the shipped Hebrew model against both released and training baselines."""

import argparse
import json
from pathlib import Path
import subprocess

from eval_v3 import predict
from hebrew_expanded_eval import audit_panels, modern_panels
from hebrew_oov_check import retained
from report_refinement import check, digest, read

BINARY = Path("build/eval-crisp-ar")


def verify_spans(model, panels):
    report = {}
    for book in ("dev", "esther", "song", "jonah"):
        rows = panels[book]
        for col, style in ((1, "bare"), (2, "pointed")):
            sentences = [" ".join(r[col]) for r in rows]
            payload = ("\n".join(sentences) + "\n").encode()
            expected = predict(BINARY, model, "he", payload, [row[4] for row in rows])[
                0
            ]
            raw = subprocess.check_output(
                [BINARY, model, "he", "--spans"], input=payload
            )
            matched = 0
            for line, row, guesses in zip(
                raw.decode().splitlines(), rows, expected, strict=True
            ):
                spans = line.split()
                check(len(spans) == len(row[col]), "wrong raw token count")
                start = 0
                for span, word, tag in zip(spans, row[col], guesses, strict=True):
                    stop = start + len(word.encode())
                    check(
                        span == f"{start}:{stop}:{tag}", f"{book}: raw split disagrees"
                    )
                    matched += 1
                    start = stop + 1
            report[f"{book}-{style}"] = matched
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("training_report", type=Path)
    parser.add_argument("pack_report", type=Path)
    args = parser.parse_args()
    base = read(args.training_report)
    pack = read(args.pack_report)
    check(
        base["training"]["expanded"]["precision"]["sha256"] == pack["weights_sha256"]
        and digest(args.model) == pack["sha256"],
        "unexpected release file",
    )
    panels = {
        key: retained(Path(f"he.expanded-{key}.jsonl"), spec["sha256"])
        for key, spec in base["source"]["partitions"].items()
        if key != "train"
    }
    models = {"names": Path("baseline/names.gguf"), "new": args.model}
    compare = audit_panels(panels, models)
    modern = modern_panels(models)
    report = dict(
        model=pack, books=compare, modern=modern, spans=verify_spans(args.model, panels)
    )
    for book, score in compare.items():
        check(score["names"] == base["books"][book]["names"], "release control changed")
    for corpus, score in modern.items():
        check(
            score["names"] == base["modern"][corpus]["names"], "modern control changed"
        )
    Path("hebrew-expanded-release.json").write_text(json.dumps(report, indent=2) + "\n")
    print("verified raw spans", sum(report["spans"].values()), flush=True)


if __name__ == "__main__":
    main()
