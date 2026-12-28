"""Measure Hebrew transfer on biblical verses, parliamentary speech and news."""

import argparse
import json
from pathlib import Path

from component_boundaries import evaluate
from eval_spans import Sentence, align, dataset
from eval_v3 import predict
from hebrew_biblical_pos import ARMS, EPOCHS, SEED
from paired_pos import compare
from prepare_ud import MANIFEST, POS, read_pinned
from report_context import baseline
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps, summarize

BINARY = Path("build/eval-crisp-ar")


def collect(arm, release, source, seed):
    folder = Path(arm)
    record = read(folder / "training.json")
    check(record["weights"] == digest(folder / "final.pt") and record["released"] == release
          and record["sources"] == source["sha256"] and record["name"] == arm, "wrong experiment")
    check(record["epochs"] == EPOCHS and record["seed"] == seed
          and len(record["history"]) == EPOCHS+1, "wrong optimizer budget")
    parity = read(folder / "parity.json")
    record["precision"] = {}
    for kind in ("f32", "q8"):
        path = folder / f"he-{kind}.gguf"
        panel = parity["models"][str(path)]
        check(len(parity["diff"][str(path)]) == panel["sentences"], "missing native diff")
        record["precision"][kind] = dict(panel, sha256=digest(path))
    if (folder / "q8-sweep.json").exists():
        record["sweep"] = read(folder / "q8-sweep.json")
    return record


def compare_models(payload, labels, models, used):
    guesses, pairs = {}, {}
    for role, path in models.items():
        guesses[role], _ = predict(BINARY, path, "he", payload.encode("utf-8"), labels)
    for before, after in (("released", "control"), ("released", "biblical"), ("control", "biblical")):
        data = (labels, guesses[before], guesses[after])
        pairs[before + "_to_" + after] = dict(
            all=compare(*data), screened=compare(*[[seq[i] for i in used] for seq in data]))
    return guesses, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    released = Path("baseline/he.gguf")
    previous = baseline("he")["paired"]
    check(digest(released) == previous["sha256"]["candidate"], "wrong release")
    source = read(Path("he.biblical-source.json"))
    path = Path("he.biblical-test.jsonl")
    check(digest(path) == source["sha256"]["test"], "wrong Jonah split")
    models = dict(released=released, **{name: Path(name) / "he-q8.gguf" for name in ARMS})
    training = {arm: collect(arm, digest(released), source, args.seed) for arm in ARMS}
    control, biblical = training.values()
    check(control["primary_steps"] == biblical["primary_steps"] and
          control["history"][0] == biblical["history"][0] and
          control["main_batches"] == biblical["main_batches"], "unmatched primary updates")
    report = dict(released=digest(released), training=training, modern={}, biblical={})
    for key in ("iahlt-knesset", "he_htb"):
        if key == "iahlt-knesset":
            spec = read(MANIFEST)[key]
            text = read_pinned(Path("data"), spec["splits"]["test"])[".conllu"]
            rows, _ = dataset(text)
            target = previous["candidate_correct"]
        else:
            spec = read(SOURCES)[key]
            rows, _ = inputs(spec, Path("data"))
            target = read(V3.parent / "transfer/transfer.json")[key]["all"]["correct"]
        labels = [[tag if tag in POS else None for tag in row.tags] for row in rows]
        payload = "".join(" ".join(row.forms) + "\n" for row in rows)
        with Path("he.soft.jsonl").open(encoding="utf-8") as lines:
            matches = overlaps((row.forms for row in rows), lines)
        excluded = matches["sentence"] | matches["phrase"]
        used = [i for i in range(len(rows)) if i not in excluded]
        guesses, pairs = compare_models(payload, labels, models, used)
        scores = {name: dict(all=summarize(rows, guesses[name], set()),
                             screened=summarize(rows, guesses[name], excluded),
                             raw=evaluate(BINARY, "he", model, rows))
                  for name, model in models.items()}
        check(scores["released"]["all"]["correct"] == target, "modern release score changed")
        report["modern"][key] = dict(source=spec, excluded=len(excluded), scores=scores, paired=pairs)
        print(key, {arm: scores[arm]["all"]["correct"] for arm in scores}, flush=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    labels = [r[3] for r in rows]
    for name, col in (("bare", 1), ("pointed", 2)):
        payload = "".join(" ".join(row[col]) + "\n" for row in rows)
        _, pairs = compare_models(payload, labels, models, list(range(len(rows))))
        aligned = []
        for ref, bare, pointed, tags in rows:
            forms = bare if name == "bare" else pointed
            text = " ".join(forms)
            spans = align(text, forms)
            check(spans is not None, "unable to align supplied Hebrew words")
            aligned.append(Sentence(forms, tags, text, spans, ref))
        raw = {role: evaluate(BINARY, "he", model, aligned) for role, model in models.items()}
        report["biblical"][name] = dict(paired=pairs, raw=raw)
        print("Jonah", name, {p: d["all"]["candidate_correct"] for p, d in pairs.items()}, flush=True)
    Path("hebrew-biblical.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
