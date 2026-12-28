"""Check native decisions against the IAHLT reference, including legacy rollback."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from arabic_entity_margin import MODEL, examples
from audit_parser import CLASSES
from calibrate_arabic_entities import decisions, metrics, predict
from report_refinement import check, digest, read


def infer(binary, records, legacy):
    env = os.environ.copy()
    env["CRISPEMBED_NLP_LEGACY_DECODE"] = str(int(legacy))
    text = "".join(" ".join(row[1]) + "\n" for row in records)
    output = subprocess.run([binary, MODEL, "ar"], input=text.encode(), env=env,
                            check=True, stdout=subprocess.PIPE).stdout.decode()
    for (_, words, _), line in zip(records, output.splitlines(), strict=True):
        for _, token in zip(words, line.split(), strict=True):
            pos, _, ent, _ = token.split("/")
            yield pos, CLASSES.index(ent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    fitted = read(Path("calibration.json"))
    check(digest(MODEL) == fitted["model"], "wrong Arabic Q8")
    counts, _, gold, x, best, margins = decisions("test")
    name = fitted["selected"]
    expected = predict(name, fitted["candidates"][name]["thresholds"], x, best, margins)
    _, records = examples("test")
    previous = [s.split()[2] for s in Path("test.decisions").read_text().splitlines()]
    native = list(infer(args.binary, records, False))
    for (pos, entity), tag, ref in zip(native, previous, expected, strict=True):
        check(pos == tag and entity == ref, "wrong POS or calibrated entity")
    # Include examples where calibration changes the emitted entity.
    old = predict("unchanged", [0.0], x, best, margins)
    selected, indices, offset = [], [], 0
    for row in records:
        end = offset + len(row[1])
        if (old[offset:end] != expected[offset:end]).any() and len(selected) < 64:
            selected.append(row)
            indices.extend(range(offset, end))
        offset = end
    check(selected, "missing rollback examples")
    for (pos, entity), index in zip(infer(args.binary, selected, True), indices, strict=True):
        check(pos == previous[index] and entity == old[index], "wrong rollback")
    result = dict(model=fitted["model"], calibration=digest(Path("calibration.json")),
                  test=digest(Path("entities.json")), checked=counts["tokens"],
                  legacy_sentences=len(selected), legacy_tokens=len(indices),
                  calibrated=metrics(gold, expected))
    check(result["calibrated"]["hits"] == read(Path("entities.json"))["calibrated"]["hits"],
          "calibration score changed")
    Path("native.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
