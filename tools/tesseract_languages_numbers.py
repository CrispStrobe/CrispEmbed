"""Recheck both border panels and retain only changes to the ordering rule."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from tesseract_languages_order import PANEL
from tesseract_languages_padding import run


def compare(before, after):
    """Reject missing cases, altered recognition or changed numerical metrics."""
    if len(before) != len(after):
        raise ValueError("Panel length changed")
    for old, new in zip(before, after):
        for prec in ("f32", "f16"):
            previous = old["native"][prec]
            current = new["native"][prec]
            if previous["enabled"] != current["enabled"]:
                yield old, new, prec
            previous = dict(previous, enabled=current["enabled"], enabled_exit=current["enabled_exit"])
            if previous != current:
                raise ValueError(f"Native recognition changed on {old['image']} {prec}")
        if dict(old, native=new["native"]) != new:
            raise ValueError(f"Input or reference changed on {old['image']}")


def audit(build, data, font, tmp):
    subprocess.run([build / "test-tesseract-rtl-order"], check=True)
    changes = []
    for name in ("padding", "holdout"):
        old = json.loads((PANEL / f"{name}.json").read_text())["rows"]
        new = run(build, data, font, tmp, holdout=name == "holdout", score_changes=True)["rows"]
        evidence = {}
        for row in new:
            for prec, entry in row["native"].items():
                if "scores" in entry:
                    evidence[row["sha256"], prec] = entry.pop("scores")
        for before, after, prec in compare(old, new):
            scores = evidence.pop((after["sha256"], prec))
            changes.append(dict(panel=name, sha256=after["sha256"], precision=prec,
                                enabled_exit=after["native"][prec]["enabled_exit"], **scores))
        if evidence:
            raise ValueError("Unexpected extra score vectors")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "data", "font", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        result = audit(args.build.resolve(), args.data.resolve(), args.font, Path(work))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
