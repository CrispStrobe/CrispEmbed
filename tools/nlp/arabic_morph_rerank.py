"""Fit an Arabic POS reranker with and without evidence from Camel Morph."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import unicodedata

import numpy as np
from scipy.special import logsumexp

from arabic_morph_pos import DB_SHA, EXPECTED, candidates, lexical
from arabic_split_choice import (
    MODELS, REGULARIZATION, THRESHOLDS, TRAINING, Panel, choose, development,
    fit, infer, screen, split, validate, vocabulary,
)
from eval_spans import Sentence
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize, overlaps


DATABASE = Path("ar.cmorph")
MORPH = Path("build-morph/crispembed-ar-morph")
SEALED = Path("ar.morph-rerank-fit.json")
ARMS = ("confidence", "morphology")
PROPOSALS = ("second", "third")
STYLE = (
    "arabic_letters", "other_letters", "digits", "marks", "length",
    "starts_al", "starts_waw_fa", "starts_baa_kaaf_laam",
    "ends_yaa", "ends_h", "ends_taa_marbuta",
)


def style(word):
    normalized = normalize(word)
    return (
        lexical(word), any(c.isalpha() and not lexical(c) for c in word),
        any(c.isdigit() for c in word),
        any(unicodedata.category(c).startswith("M") for c in word),
        min(len(normalized), 24) / 24,
        normalized.startswith("ال"), normalized.startswith(("و", "ف")),
        normalized.startswith(("ب", "ك", "ل")),
        normalized.endswith("ي"), normalized.endswith(("ه", "هم", "ها")),
        normalized.endswith("ة"),
    )


def capture(rows, columns, raw=False, *, context=False):
    if raw:
        rows = [r for r in rows if r.spans is not None]
        texts = [r.text for r in rows]
    else:
        texts = [" ".join(r.forms) for r in rows]
    captured = infer(MODELS["released"], texts, len(columns) + 4, raw,
                     sentence_groups=raw and context)
    scores, positions, decoded = captured[:3]
    native = columns[scores.argmax(axis=1)]
    if raw:
        check(np.array_equal(native, decoded), "decoded raw tags disagree with logits")
        forms = []
        targets = []
        for row, spans in zip(rows, positions, strict=True):
            encoded = row.text.encode("utf-8")
            gold = dict(zip(row.spans, row.tags, strict=True))
            forms.append([encoded[a:b].decode("utf-8") for a, b in spans])
            targets.extend(gold.get(span) for span in spans)
    else:
        forms = [r.forms for r in rows]
        check(list(map(len, forms)) == list(map(len, positions)), "native token count changed")
        targets = [tag for r in rows for tag in r.tags]

    lexicon, unmapped = candidates(MORPH, DATABASE, forms)
    words = [word for line in forms for word in line]
    support = np.array([[tag in lexicon.get(word, ()) for tag in columns] for word in words])
    profiles = {word: style(word) for word in set(words)}
    shapes = np.array([profiles[w] for w in words])
    gold = np.array([tag if tag in POS else None for tag in targets], dtype=object)
    # Stable ordering follows the native maximum's first-class tie break.
    order = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    index = np.arange(len(scores))
    base = order[:, 0]
    scores -= logsumexp(scores, axis=1, keepdims=True)
    literal = np.isin(native, ("PUNCT", "SYM"))
    masks = np.eye(len(columns))
    span_tags = {"released": native}
    confidence, morphology = {}, {}
    for j, name in enumerate(PROPOSALS, 1):
        alt = order[:, j]
        span_tags[name] = np.where(literal, native, columns[alt])
        confidence[name] = np.column_stack((
            scores[index, base], scores[index, alt],
            scores[index, base] - scores[index, order[:, 1]],
            scores[index, base] - scores[index, alt],
            masks[base], masks[alt], shapes, np.full(len(base), j == 2),
        ))
        base_supported = support[index, base]
        alt_supported = support[index, alt]
        morphology[name] = np.column_stack((
            confidence[name], support.any(axis=1), support.sum(axis=1),
            base_supported, alt_supported,
            masks[base] * base_supported[:, None], masks[alt] * alt_supported[:, None],
        ))
    supported_label = np.any(support & (gold[:, None] == columns), axis=1)
    missed = (gold != native) & ~np.equal(gold, None)
    plausible = (span_tags["second"] == gold) | (span_tags["third"] == gold)
    coverage = dict(
        tokens=len(words), supported_tokens=int(support.any(axis=1).sum()),
        native_errors=int(missed.sum()),
        top_three_recoverable=int((missed & plausible).sum()),
        morph_supported_errors=int((missed & supported_label).sum()),
        morph_supported_outside_top_three=int((missed & supported_label & ~plausible).sum()),
        unmapped=unmapped,
    )
    result = {
        "confidence": Panel(gold, positions, span_tags, confidence),
        "morphology": Panel(gold, positions, span_tags, morphology),
    }
    if context:
        groups = captured[3] if raw else list(map(len, positions))
        check(sum(groups) == len(index), "invalid native sentence grouping")
        # Pad neighbors with zeros and a presence bit at true sentence boundaries.
        owner = np.repeat(np.arange(len(groups)), groups)
        neighbors = []
        for distance in (-2, -1, 1, 2):
            neighbor = np.clip(index + distance, 0, len(index) - 1)
            present = (neighbor == index + distance) & (owner[neighbor] == owner)
            neighbors.extend((np.clip(scores[neighbor], -12, 0) * present[:, None],
                              shapes[neighbor] * present[:, None], present))
        contextual = {name: np.column_stack((x, *neighbors)) for name, x in morphology.items()}
        result["context"] = Panel(gold, positions, span_tags, contextual)
    return result, coverage


def fit_one(works):
    estimates = {work: fit(panel) for work, panel in works.items()}
    curves = {}
    for work, panel in works.items():
        (other,) = (key for key in works if key != work)
        baseline = (panel.gold == panel.tags["released"]).sum()
        curves[work] = {t: int((panel.gold == choose(panel, estimates[other], t)).sum() - baseline)
                        for t in THRESHOLDS}
    valid = [t for t in THRESHOLDS if all(c[t] >= 0 for c in curves.values())]
    threshold = max(valid, key=lambda t: (sum(c[t] for c in curves.values()), t), default=None)
    if threshold is not None and sum(c[threshold] for c in curves.values()) == 0:
        threshold = None
    joined = Panel(
        np.concatenate([p.gold for p in works.values()]), [],
        {name: np.concatenate([p.tags[name] for p in works.values()])
         for name in ("released", *PROPOSALS)},
        {name: np.concatenate([p.features[name] for p in works.values()]) for name in PROPOSALS},
    )
    return dict(threshold=threshold, curves=curves, coefficients=fit(joined),
                folds={k: {key: c[key] for key in ("proposals", "proposal_wins")}
                       for k, c in estimates.items()})


def seal(columns):
    works = defaultdict(list)
    for row in development():
        works[row.work].append(row)
    check(len(works) == 2, "expected two distinct development works")
    panels, coverage = {}, {}
    for work, rows in sorted(works.items()):
        other = (r.forms for key, group in works.items() if key != work for r in group)
        hits = overlaps((row.forms for row in rows),
                        (json.dumps(["train", None, forms]) for forms in other))
        blocked, _ = screen(rows, {"train"})
        excluded = blocked | hits["sentence"] | hits["phrase"]
        clean = [r for i, r in enumerate(rows) if i not in excluded]
        panels[work], counts = capture(clean, columns)
        coverage[work] = dict(retained=len(clean), excluded=len(excluded), **counts)
    arms = {name: fit_one({work: panel[name] for work, panel in panels.items()}) for name in ARMS}
    record = dict(model=digest(MODELS["released"]), data=digest(TRAINING),
                  morph=digest(DATABASE), columns=columns.tolist(), regularization=REGULARIZATION,
                  style=list(STYLE), panels=coverage, arms=arms)
    SEALED.write_text(json.dumps(record, indent=2) + "\n")
    for name, result in arms.items():
        print(name, result["threshold"], result["curves"], flush=True)
    print("sealed", digest(SEALED), flush=True)


def decisions(panel, sealed):
    base = panel["confidence"].tags["released"]
    predictions = {"released": base}
    for name, model in sealed["arms"].items():
        t = model["threshold"]
        predictions[name] = base if t is None else choose(panel[name], model["coefficients"], t)
    return predictions


def metrics(rows, panels, seal, excluded):
    panel = panels["confidence"]
    keep = [i for i in range(len(rows)) if i not in excluded]
    gold = [r for i, r in enumerate(split(panel.gold, panel.positions)) if i in keep]
    predictions = decisions(panels, seal)
    predictions["top_three_oracle"] = np.where(
        (panel.tags["second"] == panel.gold) | (panel.tags["third"] == panel.gold),
        panel.gold, panel.tags["released"],
    )
    guesses = {name: [r for i, r in enumerate(split(pred, panel.positions)) if i in keep]
               for name, pred in predictions.items()}
    errors = defaultdict(Counter)
    for name, guessed in guesses.items():
        for labels, base, pred in zip(gold, guesses["released"], guessed, strict=True):
            for target, old, new in zip(labels, base, pred, strict=True):
                if target is not None and old != new:
                    errors[name]["changed"] += 1
                    errors[name]["changed_from_x"] += old == "X"
                    errors[name]["fixed_from_x"] += old == "X" and new == target
                    errors[name]["broken_from_x"] += old == "X" and old == target
    return dict(
        {name: dict(compare(gold, guesses["released"], guessed), **errors[name])
         for name, guessed in guesses.items()},
        morphology_vs_confidence=compare(gold, guesses["confidence"], guesses["morphology"]),
    )


def raw_metrics(rows, panel, sealed):
    rows = [r for r in rows if r.spans is not None]
    positions = panel["confidence"].positions
    counts = {}
    for name, tags in decisions(panel, sealed).items():
        hits = predicted = gold_count = 0
        for row, spans, pred in zip(rows, positions, split(tags, positions), strict=True):
            gold = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t}
            masked = [(a, b) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is None]
            native = {(a, b, t) for (a, b), t in zip(spans, pred, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            hits += len(native & gold)
            predicted += len(native)
            gold_count += len(gold)
        counts[name] = dict(correct=hits, predicted=predicted, gold=gold_count,
                            f1=2 * hits / (predicted + gold_count))
    return counts


def evaluate(columns, expected):
    check(digest(SEALED) == expected, "reranking weights changed after sealing")
    sealed = read(SEALED)
    check(sealed["model"] == digest(MODELS["released"]) and sealed["data"] == digest(TRAINING)
          and sealed["morph"] == digest(DATABASE) and sealed["columns"] == columns.tolist(),
          "sealed inputs changed")
    result = {}
    panels = {}
    with TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "test":
                panels.setdefault("hindawi", []).append(Sentence(forms, tags, None, None, work))
    specs = {"padt": read(MANIFEST)["padt"], "ar_pud": read(SOURCES)["ar_pud"]}
    for name, spec in specs.items():
        panels[name], _ = inputs(spec, Path("data"))
    for name, rows in panels.items():
        panel, coverage = capture(rows, columns)
        excluded, overlap = screen(rows, {"train", "dev"})
        all_rows = metrics(rows, panel, sealed, set())
        result[name] = dict(all=all_rows, screened=metrics(rows, panel, sealed, excluded),
                            coverage=coverage, overlap=overlap)
        if name in EXPECTED:
            native = all_rows["released"]
            check((native["candidate_correct"], native["tokens"]) == EXPECTED[name],
                  f"{name}: published control does not match")
            raw, _ = capture(rows, columns, raw=True)
            result[name].update(source=specs[name], raw=raw_metrics(rows, raw, sealed))
        print(name, [(k, entry["candidate_correct"]) for k, entry in all_rows.items()], flush=True)
    Path("ar.morph-rerank-scores.json").write_text(
        json.dumps(dict(fit=expected, panels=result), indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal", help="SHA-256 of the completed permissive fit")
    args = parser.parse_args()
    validate()
    check(digest(DATABASE) == DB_SHA, "wrong proofing database")
    columns = vocabulary()
    if args.evaluate_seal:
        evaluate(columns, args.evaluate_seal)
    else:
        seal(columns)


if __name__ == "__main__":
    main()
