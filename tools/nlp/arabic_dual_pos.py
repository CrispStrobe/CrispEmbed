"""Compose frozen Arabic POS selectors and require gains across held-out registers."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_pos_evidence as evidence
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from eval_spans import Sentence
from hebrew_specialist_ablation import replace_split
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


ROOT = Path(__file__).resolve().parents[2]
SPLIT_FIT = ROOT / "docs/validation/nlp/arabic-split-choice/fit.json"
EVIDENCE_FIT = ROOT / "docs/validation/nlp/arabic-pos-evidence/fit.json"
SEALED = Path("ar.dual-pos-fit.json")
SCORES = Path("ar.dual-pos-scores.json")
PROTECTED = ("X", "PROPN", "PUNCT", "SYM")
CUTS = (0.15, 0.20, 0.25, 0.35, 0.50)
MODERN_LIMIT = 14000
HISTORICAL = {"padt": 22343, "ar_pud": 16443}


@dataclass
class Panel:
    rows: list
    choice: np.ndarray
    split: splitters.Panel
    residual: evidence.Panel


def prepare():
    models, columns, _ = evidence.prepare_models()
    archived = read(SPLIT_FIT)
    earlier = read(EVIDENCE_FIT)
    check(earlier["inputs"]["models"] == {k: digest(v) for k, v in models.items()}
          and earlier["inputs"]["corpus"] == digest(splitters.TRAINING), "earlier evidence inputs changed")
    for name, path in splitters.CHECKPOINTS.items():
        replace_split(splitters.MODELS["released"], path, splitters.MODELS[name])
    actual = {name: digest(path) for name, path in splitters.MODELS.items()}
    equivalent = actual == archived["model_sha256"]
    if equivalent:
        control_path = SPLIT_FIT
    else:
        # A rebuilt CUDA stack can yield different splitter tensors. Refit the
        # original chooser on its prescribed development works in that case.
        control_path = splitters.SEALED
        if not control_path.exists() or read(control_path)["model_sha256"] != actual:
            splitters.fit_and_seal(columns)
    control = read(control_path)
    check(control["model_sha256"] == actual and control["columns"] == columns.tolist()
          and control["training"] == digest(splitters.TRAINING), "splitter chooser inputs changed")
    check(all(row["preserved_tensors"] == 42 for row in control["preserved"].values()), "changed POS tensors")
    print("archived splitter weights reproduced", equivalent, flush=True)
    return models, columns, control, earlier["arms"]["logits"]["fit"], dict(
        split_control=digest(control_path), archived_weights_reproduced=equivalent,
        earlier_evidence=digest(EVIDENCE_FIT), model_sha256=actual | earlier["inputs"]["models"],
        corpus=digest(splitters.TRAINING), scorer=digest(Path(__file__)), binary=digest(splitters.BINARY),
    )


def capture(rows, models, columns, control, raw=False):
    if raw:
        rows = [r for r in rows if r.spans is not None]
    first = splitters.load_panel(rows, columns, raw)
    second = evidence.capture(rows, models, columns, raw=raw)
    check(first.positions == second.positions and np.array_equal(first.gold, second.gold)
          and np.array_equal(first.tags["released"], second.native["released"]),
          "selector inputs have different native boundaries or tags")
    choices = splitters.outputs(first, control)["chooser"]
    return Panel(rows, choices, first, second)


def selected(panel, coefficients, cutoff):
    result = panel.choice.copy()
    if cutoff is None:
        return result
    baseline = panel.split.tags["released"]
    alternative = evidence.select(panel.residual, "logits", coefficients, cutoff)
    # First-stage changes are retained. The residual cannot add or remove a
    # name, unknown, punctuation or symbol tag under a different convention.
    corroborated = np.any([p == alternative for p in (
        panel.residual.native["cautious"], panel.residual.native["strict"],
        panel.residual.native["contextual"], panel.split.tags["ordinary"], panel.split.tags["affix"],
    )], axis=0)
    use = (
        (baseline == panel.choice) & (alternative != baseline) & corroborated
        & ~np.isin(baseline, PROTECTED) & ~np.isin(alternative, PROTECTED)
    )
    result[use] = alternative[use]
    return result


def lit_panels():
    works = defaultdict(list)
    for row in splitters.development():
        works[row.work].append(row)
    check(len(works) == 2, "expected two literary development works")
    results = {}
    counts = {}
    for work, rows in sorted(works.items()):
        other = (r.forms for name, items in works.items() if name != work for r in items)
        shared = overlaps((row.forms for row in rows), (json.dumps(["train", None, forms]) for forms in other))
        old, _ = splitters.screen(rows, {"train"})
        excluded = old | shared["sentence"] | shared["phrase"]
        results[work] = [row for i, row in enumerate(rows) if i not in excluded]
        counts[work] = dict(retained=len(results[work]), excluded=len(excluded))
    return results, counts


def modern_panel():
    # The compact release has already seen these teacher-labelled sentences.
    # This calibrates a register safeguard, not an independent accuracy claim.
    rows = []
    with splitters.TRAINING.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "train" and work == "iahlt-ar":
                seed = hashlib.sha256(f"arabic-dual-pos-modern:{index}".encode()).digest()
                rows.append((seed, index, Sentence(forms, tags, None, None, work)))
    chosen, words = [], 0
    for _, _, row in sorted(rows):
        if words + len(row.forms) <= MODERN_LIMIT:
            chosen.append(row)
            words += len(row.forms)
    return chosen


def train(models, columns, control, coefficients, pins):
    groups, counts = lit_panels()
    groups["modern-iahlt-replay"] = modern_panel()
    counts["modern-iahlt-replay"] = dict(retained=len(groups["modern-iahlt-replay"]), exposed_to_parent=True)
    curves = {}
    for name, rows in groups.items():
        panel = capture(rows, models, columns, control)
        target = np.isin(panel.split.gold, POS)
        prior = target & (panel.choice == panel.split.gold)
        curves[name] = {}
        for cutoff in CUTS:
            guess = selected(panel, coefficients, cutoff)
            hits = target & (guess == panel.split.gold)
            curves[name][str(cutoff)] = dict(gain=int(hits.sum() - prior.sum()),
                                             fixes=int((hits & ~prior).sum()),
                                             losses=int((prior & ~hits).sum()),
                                             changes=int(np.count_nonzero(target & (guess != panel.choice))))
        counts[name]["tokens"] = int(target.sum())
        print(name, curves[name], flush=True)

    def ranking(cutoff):
        gains = [c[str(cutoff)]["gain"] for c in curves.values()]
        return min(gains), sum(gains), cutoff

    valid = [cutoff for cutoff in CUTS if ranking(cutoff)[0] >= 0 and ranking(cutoff)[1] > 0]
    cutoff = max(valid, key=ranking, default=None)
    record = dict(inputs=pins, cutoff=cutoff, protected=PROTECTED, development=counts, curves=curves)
    SEALED.write_text(json.dumps(record, indent=2) + "\n")
    print("sealed", digest(SEALED), "residual cutoff", cutoff, flush=True)


def outputs(panel, coefficients, cutoff):
    return dict(released=panel.split.tags["released"], chooser=panel.choice,
                strict=panel.residual.native["strict"], dual=selected(panel, coefficients, cutoff))


def supplied(panel, coefficients, cutoff, excluded=(), *, normalizer=str):
    truth = splitters.split(panel.split.gold, panel.split.positions)
    rows = {k: splitters.split(v, panel.split.positions) for k, v in outputs(panel, coefficients, cutoff).items()}
    keep = [i for i in range(len(truth)) if i not in excluded]
    gold = [[tag if tag in POS or tag == "CONJ" else None for tag in truth[i]] for i in keep]
    rows = {k: [[normalizer(tag) for tag in r[i]] for i in keep] for k, r in rows.items()}
    return {name: dict(compare(gold, rows["released"], guesses),
                       vs_chooser=compare(gold, rows["chooser"], guesses)) for name, guesses in rows.items()}


def raw_pos(panel, coefficients, cutoff):
    result = {}
    for name, y in outputs(panel, coefficients, cutoff).items():
        totals = Counter()
        for row, spans, tags in zip(panel.rows, panel.split.positions, splitters.split(y, panel.split.positions),
                                   strict=True):
            refs = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            native = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            totals.update(correct=len(native & refs), gold=len(refs), predicted=len(native))
        result[name] = dict(totals, f1=2 * totals["correct"] / (totals["gold"] + totals["predicted"]))
    return result


def evaluate(models, columns, control, coefficients, pins, expected, archive):
    check(digest(SEALED) == expected, "selector changed after sealing")
    sealed = read(SEALED)
    check(sealed["inputs"] == pins, "sealed selector inputs changed")
    cutoff = sealed["cutoff"]
    report = dict(seal=expected, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name, baseline in EXPECTED.items():
        spec = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(spec, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = capture(rows, models, columns, control)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        pair = supplied(panel, coefficients, cutoff)
        control_score = pair["released"]
        check((control_score["candidate_correct"], control_score["tokens"]) == baseline,
              f"{name}: published baseline changed")
        if pins["archived_weights_reproduced"]:
            check(pair["chooser"]["candidate_correct"] == HISTORICAL[name],
                  f"{name}: archived chooser no longer reproduces")
        raw = capture(rows, models, columns, control, raw=True)
        report["treebanks"][name] = dict(
            pins=spec, all=pair, overlap=coverage, screened=supplied(panel, coefficients, cutoff, excluded),
            raw=raw_pos(raw, coefficients, cutoff),
        )
        print(name, {k: v["candidate_correct"] for k, v in pair.items()}, flush=True)

    path = Path(splitters.TRAINING)
    held = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "test":
                held.append(Sentence(forms, tags, None, None, work))
    excluded, counts = splitters.screen(held, {"train", "dev"})
    report["hindawi"] = dict(overlap=counts, screened=supplied(capture(held, models, columns, control),
                                                             coefficients, cutoff, excluded))
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        subset = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        panel = capture(subset, models, columns, control, raw=True)
        report["al_ansari"][genre] = supplied(panel, coefficients, cutoff, normalizer=conjunction)

    rows, coverage = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    report["reviewed_iahlt"] = dict(coverage=coverage, overlap=overlap,
                                   screened=supplied(capture(rows, models, columns, control),
                                                     coefficients, cutoff, excluded))
    report["both_treebanks_improved"] = all(
        group["all"]["dual"]["delta_points"] > 0 and group["screened"]["dual"]["delta_points"] > 0
        for group in report["treebanks"].values())
    SCORES.write_text(json.dumps(report, indent=2) + "\n")
    print("simultaneous supplied-token gain", report["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit digest and pinned evaluation archive")
    configuration = prepare()
    if args.evaluate_seal:
        evaluate(*configuration, args.evaluate_seal, args.audit_archive)
    else:
        train(*configuration)


if __name__ == "__main__":
    main()
