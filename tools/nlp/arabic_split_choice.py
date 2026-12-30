"""Fit and seal an Arabic POS splitter chooser before reading external test labels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from gguf import GGUFReader
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from eval_spans import Sentence, invoke, parse_spans
from hebrew_specialist_ablation import replace_split
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


ROOT = V3.parents[3]
BINARY = Path("build/eval-crisp-ar")
TRAINING = Path("ar.soft.jsonl")
SEALED = Path("ar.split-choice-fit.json")
MODELS = {
    "released": Path("baseline/ar.gguf"),
    "ordinary": Path("ar.ordinary-q8.gguf"),
    "affix": Path("ar.affix-q8.gguf"),
}
CHECKPOINTS = {"ordinary": Path("ar.refresh.pt"), "affix": Path("ar.affix.pt")}
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
REGULARIZATION = 0.03


@dataclass
class Panel:
    gold: np.ndarray
    positions: list
    tags: dict
    features: dict


def vocabulary():
    columns = GGUFReader(MODELS["released"]).fields["pos.upos"].contents()
    check(len(set(columns[4:])) == len(columns) - 4, "duplicate UPOS class")
    return np.asarray(columns[4:])


def validate():
    models = read(ROOT / "examples/wasm-nlp/models.json")
    distillation = read(V3.parent / "distilled/distillation.json")["ar"]
    check(digest(MODELS["released"]) == models["ar"]["sha256"], "wrong Arabic Q8")
    check(digest(TRAINING) == distillation["input"], "wrong permissive training export")


def infer(model, texts, width, raw, *, sentence_groups=False):
    check(raw or not sentence_groups, "sentence grouping requires raw inference")
    mode = "--sentence-logits" if sentence_groups else "--span-logits" if raw else "--logits"
    result = subprocess.run(
        [BINARY, model, "ar", mode], input="\n".join(texts) + "\n",
        encoding="utf-8", stdout=subprocess.PIPE, check=True,
    )
    lines = result.stdout.splitlines()
    check(len(lines) == len(texts), "native sentence count changed")
    scores, positions, decoded, groups = [], [], [], []
    for line in lines:
        if raw:
            spans = []
            group_size = 0
            for token in line.split():
                if sentence_groups and token == "|":
                    check(group_size > 0, "empty sentence group")
                    groups.append(group_size)
                    group_size = 0
                    continue
                start, end, tag, values = token.split(":", 3)
                spans.append((int(start), int(end), tag))
                scores.append([float(x) for x in values.split(",")])
                decoded.append(tag)
                group_size += 1
            if group_size:
                groups.append(group_size)
            positions.append([(a, b) for a, b, _ in spans])
        else:
            values = np.fromstring(line, sep=" ", dtype=float)
            check(len(values) % width == 0, "native POS row width changed")
            scores.extend(values.reshape(-1, width))
            positions.append(list(range(len(values) // width)))
    scores = np.asarray(scores)
    check(scores.shape == (sum(map(len, positions)), width), "native POS shape changed")
    check(np.isfinite(scores).all(), "nonfinite POS row")
    result = scores[:, 4:], positions, np.asarray(decoded)
    return (*result, groups) if sentence_groups else result


def load_panel(rows, columns, raw=False, *, models=None):
    if raw:
        rows = [r for r in rows if r.spans is not None]
        texts = [r.text for r in rows]
    else:
        texts = [" ".join(r.forms) for r in rows]
    tags, scores = {}, {}
    positions = None
    for name, model in (MODELS if models is None else models).items():
        scores[name], current, native = infer(model, texts, len(columns) + 4, raw)
        tags[name] = columns[scores[name].argmax(axis=1)]
        if raw:
            check(np.array_equal(tags[name], native), "masked logits disagree with native POS")
        if positions is not None:
            check(current == positions, "splitter changed token boundaries")
        positions = current
    if raw:
        gold = [
            {(a, b): tag for (a, b), tag in zip(r.spans, r.tags, strict=True)}
            for r in rows
        ]
        targets = [ref.get(span) for ref, spans in zip(gold, positions, strict=True) for span in spans]
    else:
        check([len(r.tags) for r in rows] == list(map(len, positions)), "token alignment changed")
        targets = [tag for r in rows for tag in r.tags]
    base = scores["released"]
    bases = tags["released"]
    widest = np.eye(len(columns))[base.argmax(axis=1)]
    features = {}
    base_margin = margin(base)
    base_probs = base - logsumexp(base, axis=1, keepdims=True)
    offsets = np.arange(len(base))
    for name in CHECKPOINTS:
        alt = scores[name]
        alt_probs = alt - logsumexp(alt, axis=1, keepdims=True)
        a, b = base.argmax(axis=1), alt.argmax(axis=1)
        features[name] = np.column_stack((
            base_margin, margin(alt), base_probs[offsets, a], alt_probs[offsets, b],
            base_probs[offsets, b], alt_probs[offsets, a], widest,
            np.eye(len(columns))[b], np.full(len(bases), name == "affix"),
        ))
    return Panel(np.asarray(targets, dtype=object), positions, tags, features)


def margin(scores):
    best = np.partition(scores, -2, axis=1)[:, -2:]
    return best[:, 1] - best[:, 0]


def fit(panel):
    base = panel.tags["released"]
    x, y = [], []
    for name in panel.features:
        alt = panel.tags[name]
        eligible = (base != alt) & ((base == panel.gold) | (alt == panel.gold))
        x.extend(panel.features[name][eligible])
        y.extend(alt[eligible] == panel.gold[eligible])
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    check(y.sum() >= 20 and (1 - y).sum() >= 20, "too few labelled disagreements")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 0.05] = 1
    x = np.column_stack((np.ones(len(x)), (x - center) / scale))

    def loss(w):
        logits = x @ w
        penalty = REGULARIZATION * w.copy()
        penalty[0] = 0
        error = np.mean(np.logaddexp(0, logits) - y * logits)
        return error + 0.5 * (w @ penalty), x.T @ (expit(logits) - y) / len(y) + penalty

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    check(result.success, str(result.message))
    return dict(center=center.tolist(), scale=scale.tolist(),
                weights=result.x.tolist(), proposals=len(y), proposal_wins=int(y.sum()))


def choose(panel, coefficients, threshold):
    base = panel.tags["released"]
    tags = base.copy()
    best = np.full(len(base), -np.inf)
    w = np.asarray(coefficients["weights"])
    for name, x in panel.features.items():
        probability = expit(
            (x - coefficients["center"]) / coefficients["scale"] @ w[1:] + w[0]
        )
        adopt = (panel.tags[name] != base) & (probability >= threshold) & (probability > best)
        best[adopt] = probability[adopt]
        tags[adopt] = panel.tags[name][adopt]
    return tags


def development():
    """Only the permissive dev works are admitted to classifier fitting."""
    with TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "dev":
                yield Sentence(forms, tags, None, None, work)


def screen(rows, training_parts):
    with TRAINING.open(encoding="utf-8") as source:
        training = (["train", *row[1:]] for line in source
                    if (row := json.loads(line))[0] in training_parts)
        matches = overlaps((row.forms for row in rows), map(json.dumps, training))
    excluded = matches["sentence"] | matches["phrase"]
    counts = dict(excluded=len(excluded), **{key: len(ids) for key, ids in matches.items()})
    return excluded, counts


def fit_and_seal(columns):
    refresh = read(Path("context/ar/dev.json"))
    check(refresh["input"] == digest(TRAINING), "splitters used a different input")
    witnesses = {}
    for index, (name, checkpoint) in enumerate(CHECKPOINTS.items(), 1):
        check(digest(checkpoint) == refresh["candidates"][index]["sha256"], "wrong splitter")
        witnesses[name] = replace_split(MODELS["released"], checkpoint, MODELS[name])
    works = defaultdict(list)
    for row in development():
        works[row.work].append(row)
    check(len(works) == 2, "expected two independent permissive development works")
    panels, fold_screen = {}, {}
    for work, rows in sorted(works.items()):
        other = (r.forms for key, value in works.items() if key != work for r in value)
        matches = overlaps(
            (row.forms for row in rows),
            (json.dumps(["train", None, forms]) for forms in other),
        )
        existing, _ = screen(rows, {"train"})
        excluded = existing | matches["sentence"] | matches["phrase"]
        clean = [r for i, r in enumerate(rows) if i not in excluded]
        panels[work] = load_panel(clean, columns)
        fold_screen[work] = dict(retained=len(clean), excluded=len(excluded))
    coefficients = {work: fit(panel) for work, panel in panels.items()}
    curves, native = {}, {}
    for work, panel in panels.items():
        (other,) = (key for key in panels if key != work)
        base = panel.tags["released"]
        native[work] = {
            name: int((panel.gold == value).sum()) for name, value in panel.tags.items()
        }
        native[work]["tokens"] = sum(tag is not None for tag in panel.gold)
        curves[work] = {
            threshold: int((choose(panel, coefficients[other], threshold) == panel.gold).sum()
                           - (base == panel.gold).sum())
            for threshold in THRESHOLDS
        }
    valid = [t for t in THRESHOLDS if all(c[t] >= 0 for c in curves.values())]
    threshold = max(valid, key=lambda t: (sum(c[t] for c in curves.values()), t), default=None)
    if threshold is not None and not any(c[threshold] > 0 for c in curves.values()):
        threshold = None
    combined = Panel(
        np.concatenate([p.gold for p in panels.values()]), [],
        {name: np.concatenate([p.tags[name] for p in panels.values()]) for name in MODELS},
        {name: np.concatenate([p.features[name] for p in panels.values()]) for name in CHECKPOINTS},
    )
    record = dict(
        training=digest(TRAINING), model_sha256={k: digest(v) for k, v in MODELS.items()},
        preserved=witnesses, columns=columns.tolist(), regularization=REGULARIZATION,
        screened=fold_screen, native=native, curves=curves, threshold=threshold,
        fold_fit={k: {field: v[field] for field in ("proposals", "proposal_wins")}
                  for k, v in coefficients.items()},
        coefficients=fit(combined),
    )
    SEALED.write_text(json.dumps(record, indent=2) + "\n")
    print("sealed", digest(SEALED), "threshold", threshold, "cross-validation", curves, flush=True)


def outputs(panel, seal):
    base = panel.tags["released"]
    return dict(panel.tags, chooser=(
        base if seal["threshold"] is None
        else choose(panel, seal["coefficients"], seal["threshold"])
    ))


def split(values, positions):
    return [row.tolist() for row in np.split(values, np.cumsum([len(p) for p in positions])[:-1])]


def surface_metrics(rows, panel, seal, excluded):
    keep = [i for i in range(len(rows)) if i not in excluded]
    gold = [[tag if tag in POS else None for tag in rows[i].tags] for i in keep]
    res = {name: split(tags, panel.positions) for name, tags in outputs(panel, seal).items()}
    baseline = [res["released"][i] for i in keep]
    recovered = [
        [tag if tag == base or any(tag == res[k][i][j] for k in CHECKPOINTS) else base
         for j, (tag, base) in enumerate(zip(labels, base_row, strict=True))]
        for i, labels, base_row in zip(keep, gold, baseline, strict=True)
    ]
    return dict(
        {name: compare(gold, baseline, [value[i] for i in keep]) for name, value in res.items()},
        oracle=compare(gold, baseline, recovered),
    )


def raw_metrics(rows, panel, seal):
    rows = [r for r in rows if r.spans is not None]
    counts = {}
    for name, values in outputs(panel, seal).items():
        hits = predicted = gold_count = 0
        for row, spans, tags in zip(rows, panel.positions, split(values, panel.positions), strict=True):
            reference = {(a, b, tag) for (a, b), tag in zip(row.spans, row.tags, strict=True) if tag}
            masked = [(a, b) for (a, b), tag in zip(row.spans, row.tags, strict=True) if tag is None]
            native = {(a, b, tag) for (a, b), tag in zip(spans, tags, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            hits += len(reference & native)
            predicted += len(native)
            gold_count += len(reference)
        counts[name] = dict(correct=hits, predicted=predicted, gold=gold_count,
                            f1=2 * hits / (predicted + gold_count))
    return counts


def check_raw_protocol(columns):
    texts = ["هنا اختبار. وهذا سطر ثانٍ.", "", "وفي العربية، نقرأ ونكتب."]
    for name, model in MODELS.items():
        scores, positions, native = infer(model, texts, len(columns) + 4, True)
        ordinary = invoke(BINARY, model, "ar", texts, raw=True)
        for text, line, spans, tags in zip(texts, ordinary, positions, split(native, positions), strict=True):
            check(parse_spans(line, text) == {(a, b, tag) for (a, b), tag in zip(spans, tags, strict=True)},
                  f"{name}: raw diagnostics changed the span protocol")


def evaluate(columns, expected_seal):
    check(digest(SEALED) == expected_seal, "chooser changed after sealing")
    seal = read(SEALED)
    check(seal["columns"] == columns.tolist() and seal["training"] == digest(TRAINING)
          and all(digest(model) == seal["model_sha256"][name] for name, model in MODELS.items()),
          "sealed inputs changed")
    check_raw_protocol(columns)
    rows = []
    with TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "test":
                rows.append(Sentence(forms, tags, None, None, work))
    permitted = load_panel(rows, columns)
    excluded, screened = screen(rows, {"train", "dev"})
    report = {"permitted_hindawi": dict(
        all=surface_metrics(rows, permitted, seal, set()),
        screened=surface_metrics(rows, permitted, seal, excluded), overlap=screened,
    )}
    for name, source in {"padt": read(MANIFEST)["padt"], "ar_pud": read(SOURCES)["ar_pud"]}.items():
        # The primary manifest lists any declared partitions; admit only the pinned test.
        rows, _ = inputs(dict(source, splits={"test": source["splits"]["test"]}), Path("data"))
        panel = load_panel(rows, columns)
        excluded, screened = screen(rows, {"train", "dev"})
        # The scorer never sees the gold spans. They only select the valid reference subset.
        raw = load_panel(rows, columns, raw=True)
        all_rows = surface_metrics(rows, panel, seal, set())
        expected = {"padt": (22310, 23537), "ar_pud": (16430, 20747)}[name]
        native = all_rows["released"]
        check((native["candidate_correct"], native["tokens"]) == expected,
              f"{name}: pinned native baseline differs")
        report[name] = dict(
            revision=source["revision"], test=source["splits"]["test"],
            all=all_rows, screened=surface_metrics(rows, panel, seal, excluded),
            overlap=screened, raw=raw_metrics(rows, raw, seal),
        )
        print(name, [(k, v["candidate_correct"]) for k, v in all_rows.items()], flush=True)
    Path("ar.split-choice.json").write_text(json.dumps(dict(seal=expected_seal, panels=report), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal", help="SHA-256 of the completed permissive fit")
    args = parser.parse_args()
    validate()
    columns = vocabulary()
    if args.evaluate_seal:
        evaluate(columns, args.evaluate_seal)
    else:
        fit_and_seal(columns)


if __name__ == "__main__":
    main()
