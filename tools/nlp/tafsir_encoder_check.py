"""Score matched Arabic encoder fits in the native mixed-precision runtime."""

import argparse
import json
from pathlib import Path

import gguf

from augment_ar import plain
from eval_spans import evaluate as evaluate_spans, metrics, total
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from sequence_pos import ROOT
from tafsir_pos_audit import ALIGNED_SHA, coarse_gold, coarse_prediction, paired_by_surah
from tafsir_pos_check import evaluate
from transfer_pos import SOURCES, inputs


def held_out(path):
    rows, gold = [], []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            surah = int(item["ref"].split(".")[0])
            if surah % 5 == 0:
                rows.append((surah, [w["form"] for w in item["words"]]))
                gold.append([coarse_gold(w["morphology"]) for w in item["words"]])
    return rows, gold


def pairings(gold, results, metrics):
    report = {}
    for arm, tags in results.items():
        if arm in {"general", "published"}:
            continue
        references = ("general", "published") if arm == "head" else ("general", "published", "head")
        report[arm] = {base: metrics(gold, results[base], tags) for base in references if base in results}
    return report


def precision(folder, model):
    report = read(folder / "precision.json")
    stats = report["models"][str(model)]
    return dict(stats, sha256=digest(model), bytes=model.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=("head", "characters", "encoder"),
                        default=("head", "characters", "encoder"))
    args = parser.parse_args()
    check(digest(args.aligned) == ALIGNED_SHA, "use the pinned Tafsir Center input")
    model_path = {name: Path(name) / "ar-mixed.gguf" for name in args.arms}
    shared = {
        "general": (Path("baseline/ar.gguf"), read(ROOT / "examples/wasm-nlp/models.json")["ar"]),
        "published": (Path("baseline/ar-tafsir.gguf"),
                      read(ROOT / "examples/wasm-nlp/variants.json")["ar-tafsir"]),
    }
    for name, (path, receipt) in shared.items():
        check(digest(path) == receipt["sha256"], "unexpected baseline")
        model_path[name] = path
    syntax = Path("ar_v2_md-f32.gguf")
    syntax_sha = gguf.GGUFReader(model_path["published"]).fields["base.sha256"].contents()
    check(digest(syntax) == syntax_sha, "unexpected dependency and entity base")

    fits = {}
    for name in args.arms:
        folder = Path(name)
        fit = read(folder / "training.json")
        check(digest(folder / "final.pt") == fit["checkpoint_sha256"], "unexpected fitted checkpoint")
        fits[name] = dict(fit, quantized=precision(folder, model_path[name]))
    selected = max(
        fits,
        key=lambda name: tuple(
            fits[name]["history"][-1]["development"][panel]["correct"]
            for panel in ("pointed", "without-vowels", "modern")
        ),
    )
    report = dict(fits=fits, selected_on_development=selected, syntax_sha256=syntax_sha,
                  held_out={}, treebanks={}, raw={})
    rows, gold = held_out(args.aligned)
    for name in ("pointed", "without-vowels"):
        forms = rows if name == "pointed" else [(s, [plain(w) for w in ws]) for s, ws in rows]
        coarse = {
            k: [[coarse_prediction(p) for p in row] for row in predictions]
            for k, predictions in evaluate(model_path, forms, gold).items()
        }
        report["held_out"][name] = pairings(
            gold, coarse, lambda gold, base, candidate: paired_by_surah(
                rows, gold, base, candidate, set(range(len(rows))),
            ),
        )
        print(name, {k: v["published"]["candidate_correct"] for k, v in report["held_out"][name].items()},
              flush=True)
    manifest = {**read(MANIFEST), **read(SOURCES)}
    for name, expected in (("padt", (22310, 23537)), ("ar_pud", (16430, 20747))):
        spec = manifest[name]
        sentences, coverage = inputs({"splits": {"test": spec["splits"]["test"]}}, Path("data"))
        rows = [(0, s.forms) for s in sentences]
        gold = [[t if t in POS else None for t in s.tags] for s in sentences]
        native = evaluate(model_path, rows, gold)
        baseline = compare(gold, native["general"], native["general"], draws=1)
        check((baseline["baseline_correct"], baseline["tokens"]) == expected, "baseline did not reproduce")
        report["treebanks"][name] = pairings(gold, native, compare)
        report["raw"][name] = {
            arm: metrics(
                total(evaluate_spans(Path("build/eval-crisp-ar"), model_path[arm], "ar", sentences).values()),
                total(coverage.values()),
            )["span_pos"]
            for arm in ("general", "published", selected)
        }
        print(name, {k: v["published"]["candidate_correct"] for k, v in report["treebanks"][name].items()},
              flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
