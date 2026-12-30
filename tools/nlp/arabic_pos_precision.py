"""Measure Arabic GGUF POS precision and seal a mixed recipe on permissive data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import gguf
import numpy as np

from arabic_morph_pos import EXPECTED
from arabic_split_choice import (
    BINARY, CHECKPOINTS, MODELS, TRAINING, development, infer, load_panel, outputs,
    screen, split, validate, vocabulary,
)
from eval_spans import Sentence
from hebrew_specialist_ablation import replace_split
from paired_pos import compare
from pos_parity import compact_reference
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs


ROOT = V3.parent
OLD_FIT = ROOT / "arabic-split-choice/fit.json"
SEALED = Path("ar.pos-precision-fit.json")
BUILD = Path("build")
WORK = Path("precision-ar")
SYNTAX = Path("ar_v2_md-f32.gguf")
POS_WEIGHTS = Path("ar.refined.pt")
SPLITTERS = {"released": Path("ar.split.pt"), **CHECKPOINTS}
RECIPES = ("q8", "lexical", "character", "recurrent", "projection", "f16", "f32")
ABLATIONS = ("without-lexical", "without-character", "without-recurrent", "without-projection")
DEV_SAMPLE_PER_WORK = 96


def model_path(recipe, splitter):
    return WORK / f"{splitter}-{recipe}.gguf"


def tensor_map(path):
    return {t.name: t for t in gguf.GGUFReader(path).tensors}


def selected_type(recipe, name):
    if not name.startswith("pos.") or not name.endswith(".weight"):
        return None
    match = {
        "q8": False,
        "lexical": name in ("pos.word.weight", "pos.char.weight"),
        "character": name in ("pos.chars.weight", "pos.trans.weight"),
        "recurrent": name.startswith(("pos.l", "pos.gate", "pos.highway")),
        "projection": name.startswith("pos.upos_"),
        "f16": True,
        "f32": True,
    }
    requested = not match[recipe.removeprefix("without-")] if recipe in ABLATIONS else match[recipe]
    return ("f32" if recipe == "f32" else "f16") if requested else None


def same_payload(a, b):
    return (a.tensor_type == b.tensor_type and np.array_equal(a.shape, b.shape)
            and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)))


def pinned_inputs():
    distillation = read(ROOT / "distilled/distillation.json")["ar"]
    continuation = read(ROOT / "followup/followup.json")["ar_refined"]
    trained = read(ROOT / "replay/replay.json")["context/ar"]["candidates"]
    hashes = {
        TRAINING.name: distillation["input"],
        POS_WEIGHTS.name: continuation["weights"],
        SYNTAX.name: gguf.GGUFReader(MODELS["released"]).fields["base.sha256"].contents(),
    }
    hashes.update({p.name: candidate["sha256"]
                   for p, candidate in zip(SPLITTERS.values(), trained, strict=True)})
    for name, expected in hashes.items():
        check(digest(Path(name)) == expected, f"wrong source file {name}")
    return hashes


def export(splitter):
    path = model_path("source-f32", splitter)
    subprocess.run(
        ["python", "tools/nlp/export_v3.py", "ar", SYNTAX, path,
         "--compact", POS_WEIGHTS, "--split", SPLITTERS[splitter]],
        check=True,
    )
    return path


def quantize(recipe, splitter, source, control):
    path = model_path(recipe, splitter)
    matrices = tensor_map(source)
    overrides = {name: mode for name, tensor in matrices.items()
                 if len(tensor.shape) == 2 and (mode := selected_type(recipe, name))}
    subprocess.run(
        [BUILD / "crispembed-quantize", source, path, "q8_0", "--tensor-type", "arc.weight=f16",
         *(item for name, type_ in overrides.items()
           for item in ("--tensor-type", f"{name}={type_}"))],
        check=True, capture_output=True,
    )
    actual = tensor_map(path)
    check(actual.keys() == matrices.keys() == control.keys(), "tensor inventory changed")
    for name, tensor in actual.items():
        check(np.array_equal(tensor.shape, control[name].shape), f"changed shape {name}")
        if name in overrides:
            check(tensor.tensor_type.name.lower() == overrides[name], f"override ignored for {name}")
        else:
            check(same_payload(tensor, control[name]), f"unexpected change in {name}")
    return dict(sha256=digest(path), size_bytes=path.stat().st_size, overrides=overrides,
                kept_payloads=len(actual) - len(overrides))


def controls():
    return tensor_map(MODELS["released"])


def parity_panel(rows, models):
    selected = []
    for work in sorted({r.work for r in rows}):
        grouped = [r for r in rows if r.work == work]
        grouped.sort(key=lambda r: hashlib.sha256(" ".join(r.forms).encode()).digest())
        selected.extend(r.forms for r in grouped[:DEV_SAMPLE_PER_WORK])
    payload = "".join(" ".join(words) + "\n" for words in selected)
    reference, reference_info = compact_reference(POS_WEIGHTS, selected, SPLITTERS["released"])
    result = {}
    with tempfile.TemporaryDirectory() as work:
        ref = Path(work) / "reference.gguf"
        writer = gguf.GGUFWriter(ref, "crisp_nlp_v3")
        for i, scores in enumerate(reference):
            writer.add_tensor(f"{i}.upos", scores.copy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        for recipe, path in models.items():
            raw = subprocess.check_output(
                [BUILD / "crispembed-diff-arabic", path, ref, "ar", "--upos"],
                input=payload, encoding="utf-8",
            ).splitlines()
            check(len(raw) == len(reference), "missing precision comparison")
            values = np.asarray([list(map(float, line.split()[2:4])) for line in raw])
            result[recipe] = dict(min_cos=float(values[:, 0].min()),
                                  max_abs=float(values[:, 1].max()))
    return dict(sentences=len(selected), tokens=sum(map(len, selected)),
                sha256=hashlib.sha256(payload.encode()).hexdigest(),
                torch=reference_info["version"], diff=result)


def sweep(columns, rows, models):
    texts = [" ".join(r.forms) for r in rows]
    labels = np.asarray([tag for row in rows for tag in row.tags], dtype=object)
    works = np.asarray([row.work for row in rows for _ in row.forms])
    scored = np.fromiter((tag is not None for tag in labels), dtype=bool)
    width = len(columns) + 4
    reference, positions, _ = infer(models["f32"], texts, width, False)
    native = columns[reference.argmax(axis=1)]
    check([len(r.forms) for r in rows] == list(map(len, positions)), "token alignment changed")
    runs = {}
    for recipe, path in models.items():
        start = perf_counter()
        values, pos, _ = infer(path, texts, width, False)
        elapsed = perf_counter() - start
        check(pos == positions, "precision changed token alignment")
        guess = columns[values.argmax(axis=1)]
        errors = np.abs(values - reference).max(axis=1)
        summary = {}
        for work in sorted(set(works)):
            take = scored & (works == work)
            summary[work] = dict(tokens=int(take.sum()),
                                 correct=int((guess[take] == labels[take]).sum()),
                                 different_from_f32=int((guess[take] != native[take]).sum()),
                                 max_abs=float(errors[take].max()),
                                 p99_abs=float(np.percentile(errors[take], 99)))
        runs[recipe] = dict(works=summary, seconds=elapsed)
        print(recipe, [{k: v for k, v in x.items() if k != "p99_abs"} for x in summary.values()],
              flush=True)
    return runs


def select_recipe(report, artifacts):
    # This gate measures numeric fidelity to the source rather than fitting
    # to the external test labels. F32 is the reference, not a mixed recipe.
    return min((name for name in report if name != "f32"),
               key=lambda name: (sum(v["different_from_f32"] for v in report[name]["works"].values()),
                                 artifacts[name]["released"]["size_bytes"], name))


def export_alternates(recipes, artifacts):
    old = read(OLD_FIT)
    for name in CHECKPOINTS:
        # Keep a pinned no-override Q8 whose only difference from the release
        # is the splitter and its required metadata.
        replace_split(MODELS["released"], SPLITTERS[name], model_path("q8-reference", name))
        q8 = model_path("q8-reference", name)
        check(digest(q8) == old["model_sha256"][name], f"{name}: earlier split replay differs")
        base = export(name)
        for recipe in recipes:
            artifacts[recipe][name] = quantize(recipe, name, base, tensor_map(q8))


def fit_and_seal(columns):
    hashes = pinned_inputs()
    WORK.mkdir(exist_ok=True)
    rows = list(development())
    source = export("released")
    models = {name: model_path(name, "released") for name in RECIPES}
    artifacts = {name: {"released": quantize(name, "released", source, controls())} for name in RECIPES}
    runs = sweep(columns, rows, models)
    diagnostics = parity_panel(rows, models)
    winner = select_recipe(runs, artifacts)
    export_alternates(dict.fromkeys(("q8", winner, "f32")), artifacts)
    record = dict(winner=winner, inputs=hashes, source_model=digest(MODELS["released"]),
                  chooser_fit=digest(OLD_FIT), development=runs, probe=diagnostics, artifacts=artifacts)
    SEALED.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("sealed precision choice", winner, digest(SEALED), flush=True)


def ablate_and_seal(columns, expected):
    check(digest(SEALED) == expected, "initial precision sweep changed")
    record = read(SEALED)
    check(record["inputs"] == pinned_inputs() and record["source_model"] == digest(MODELS["released"]),
          "precision sources changed")
    artifacts = record["artifacts"]
    control = model_path("f32", "released")
    check(digest(control) == artifacts["f32"]["released"]["sha256"], "F32 reference changed")
    rows = list(development())
    source = export("released")
    models = {name: model_path(name, "released") for name in ABLATIONS}
    for name in ABLATIONS:
        artifacts[name] = {"released": quantize(name, "released", source, controls())}
    report = sweep(columns, rows, {**models, "f32": control})
    report.pop("f32")
    record["development"].update(report)
    diagnostics = parity_panel(rows, models)
    check(diagnostics["sha256"] == record["probe"]["sha256"], "precision probe changed")
    record["probe"]["diff"].update(diagnostics["diff"])
    winner = select_recipe(record["development"], artifacts)
    if "ordinary" not in artifacts[winner]:
        export_alternates((winner,), artifacts)
    record.update(winner=winner, initial_seal=expected)
    SEALED.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("sealed precision choice after ablation", winner, digest(SEALED), flush=True)


def select_by_accuracy(expected):
    check(digest(SEALED) == expected, "completed precision sweep changed")
    record = read(SEALED)
    check("initial_seal" in record and record["inputs"] == pinned_inputs(),
          "leave-one-group sweep or its sources missing")
    development = record["development"]
    baseline = development["q8"]["works"]
    artifacts = record["artifacts"]
    gains = {
        recipe: [work["correct"] - baseline[name]["correct"] for name, work in data["works"].items()]
        for recipe, data in development.items() if recipe != "f32"
    }
    candidates = [recipe for recipe, work in gains.items() if min(work) >= 0]
    winner = min(candidates, key=lambda recipe: (-sum(gains[recipe]),
                                                artifacts[recipe]["released"]["size_bytes"], recipe))
    if "ordinary" not in artifacts[winner]:
        export_alternates((winner,), artifacts)
    record.update(accuracy_winner=winner, accuracy_development_gains=gains, fidelity_seal=expected)
    SEALED.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("sealed both precision choices", record["winner"], winner, digest(SEALED), flush=True)


def figures(rows, columns, recipes, raw=False):
    chooser_fit = read(OLD_FIT)
    guesses, positions = {}, None
    for recipe in recipes:
        models = {key: model_path(recipe, key) for key in SPLITTERS}
        panel = load_panel(rows, columns, raw=raw, models=models)
        if positions is not None:
            check(positions == panel.positions, "precision changed token alignment")
        positions = panel.positions
        out = outputs(panel, chooser_fit)
        for arm in ("released", "chooser"):
            tag = "incumbent" if arm == "released" else arm
            guesses[f"{recipe}-{tag}"] = split(out[arm], panel.positions)
    return guesses, positions


def surface_metrics(rows, guesses, excluded):
    keep = [i for i in range(len(rows)) if i not in excluded]
    gold = [[tag if tag in POS else None for tag in rows[i].tags] for i in keep]
    baseline = [guesses["q8-incumbent"][i] for i in keep]
    chooser = [guesses["q8-chooser"][i] for i in keep]
    results = {name: compare(gold, baseline, [values[i] for i in keep])
               for name, values in guesses.items()}
    for name, values in guesses.items():
        if name.endswith("-chooser"):
            results[name]["vs_q8_chooser"] = compare(gold, chooser, [values[i] for i in keep])
    return results


def raw_metrics(rows, guesses, positions):
    rows = [r for r in rows if r.spans is not None]
    counts = {}
    for name, values in guesses.items():
        totals = Counter()
        for row, spans, tags in zip(rows, positions, values, strict=True):
            reference = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t}
            masked = [(a, b) for (a, b), t in zip(row.spans, row.tags, strict=True) if not t]
            native = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            totals.update(correct=len(native & reference), predicted=len(native), gold=len(reference))
        counts[name] = dict(totals, f1=2 * totals["correct"] / (totals["predicted"] + totals["gold"]))
    return counts


def evaluate(columns, expected, name):
    check(digest(SEALED) == expected, "precision choice changed after sealing")
    fit = read(SEALED)
    check(fit["chooser_fit"] == digest(OLD_FIT) and fit["inputs"][TRAINING.name] == digest(TRAINING),
          "fit input changed after sealing")
    recipes = dict.fromkeys(("q8", fit["winner"], fit["accuracy_winner"], "f32"))
    for recipe in recipes:
        for key in SPLITTERS:
            check(digest(model_path(recipe, key)) == fit["artifacts"][recipe][key]["sha256"],
                  "sealed model bytes changed")
    if name == "hindawi":
        source = None
        rows = []
        with TRAINING.open(encoding="utf-8") as stream:
            for line in stream:
                part, work, forms, _, _, tags, *_ = json.loads(line)
                if part == "test":
                    rows.append(Sentence(forms, tags, None, None, work))
    else:
        source = (read(MANIFEST) | read(SOURCES))[name]
        rows, _ = inputs(source, Path("data"))
    guesses, _ = figures(rows, columns, recipes)
    all_rows = surface_metrics(rows, guesses, set())
    exclude, overlap = screen(rows, {"train", "dev"})
    report = dict(seal=expected, source=source, all=all_rows,
                  screened=surface_metrics(rows, guesses, exclude), overlap=overlap)
    if name in EXPECTED:
        check((all_rows["q8-incumbent"]["candidate_correct"], all_rows["q8-incumbent"]["tokens"])
              == EXPECTED[name], f"{name}: released decisions differ")
        prior = read(ROOT / "arabic-split-choice/scores.json")["panels"][name]["all"]
        check(all_rows["q8-chooser"]["candidate_correct"] == prior["chooser"]["candidate_correct"],
              f"{name}: Q8 chooser replay differs")
        raw, pos = figures(rows, columns, recipes, raw=True)
        report["raw"] = raw_metrics(rows, raw, pos)
    Path(f"ar.pos-precision-{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, [(name, item["candidate_correct"]) for name, item in all_rows.items()], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-seal")
    mode.add_argument("--ablate-seal")
    mode.add_argument("--seal-accuracy")
    parser.add_argument("--panel", choices=("hindawi", "padt", "ar_pud"))
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.panel):
        parser.error("--panel and --evaluate-seal are required together")
    validate()
    columns = vocabulary()
    if args.panel:
        evaluate(columns, args.evaluate_seal, args.panel)
    elif args.ablate_seal:
        ablate_and_seal(columns, args.ablate_seal)
    elif args.seal_accuracy:
        select_by_accuracy(args.seal_accuracy)
    else:
        fit_and_seal(columns)


if __name__ == "__main__":
    main()
