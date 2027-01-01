"""Time single-pass Arabic inference and the archived three-pass consensus."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import time

import arabic_single_pass_split as trial
from report_refinement import digest, read

WINDOWS = 180
REPEATS = 3


def rank(group):
    return hashlib.sha256(" ".join(form for form, _ in group).encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", default=None)
    parser.add_argument("--wikinews", type=Path, default=Path("WikiNews.pos.ref"))
    args = parser.parse_args()
    literal = trial.literal
    groups, _ = literal.wiki.load(args.wikinews)
    groups = sorted(groups, key=rank)[:WINDOWS]
    texts = [" ".join(form for form, _ in group) for group in groups]
    seal = args.seal or digest(trial.FIT)
    fitted = trial.candidates(seal)
    archived, _ = literal.models()
    gate = read(trial.REFERENCE / "fit.json")["gate"]

    def single(model):
        return literal.trace_rows(literal.native.BINARY, model, texts, raw=True)

    def consensus():
        return literal.variants(archived, gate, texts, raw=True)

    arms = {"released": lambda: single(fitted["released"]),
            "distilled": lambda: single(fitted["distilled"]),
            "consensus": consensus}
    values = {name: [] for name in arms}
    names = list(arms)
    for index in range(REPEATS + 1):
        turn = index % len(names)
        for name in names[turn:] + names[:turn]:
            start = time.perf_counter()
            arms[name]()
            elapsed = time.perf_counter() - start
            if index:
                values[name].append(elapsed)
            print(name, round(elapsed, 3), flush=True)
    cpu = Path("/proc/cpuinfo")
    info = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                 if line.startswith("model name")), None) if cpu.exists() else None
    report = dict(seal=seal, source_sha256=literal.wiki.SHA, cpu=info, platform=platform.machine(),
                  windows=len(texts), words=sum(len(group) for group in groups),
                  times={name: dict(seconds=runs, median_seconds=median(runs)) for name, runs in values.items()})
    (trial.FOLDER / "timings.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
