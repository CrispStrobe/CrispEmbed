"""Calibrate Arabic proper-name overrides with adjacent native name evidence."""

import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

import arabic_literal_selection as literal
import arabic_massive_names as massive
from eval_spans import dataset
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES

FIT = Path("ar.name-phrase-fit.json")
SCORES = Path("ar.name-phrase-scores.json")
PREVIOUS = V3.parent / "arabic-massive-names/fit.json"
MAX_PHRASE = 4
FAMILIES = ("singleton", "adjacent", "attested_phrase")
CUTS = (.50, .65, .75, .85, .90, .95, .975)
MIN_ENTITY_PRECISION = .90
MIN_ENTITY_PROPOSALS = 12


def phrase_key(text):
    words = tuple(massive.word_key(word) for word in text.split())
    if 2 <= len(words) <= MAX_PHRASE and all(re.fullmatch(r"[ء-ي]{2,}", word) for word in words):
        return words
    return None


def slots():
    source = Path("massive-train.parquet")
    check(digest(source) == massive.MASSIVE["train"], "wrong MASSIVE training source")
    for batch in pq.ParquetFile(source).iter_batches(columns=["utt", "annot_utt"], use_threads=False):
        for row in batch.to_pylist():
            labelled = row["annot_utt"]
            if massive.SPAN.sub(lambda item: item[2], labelled) != row["utt"]:
                continue
            for match in massive.SPAN.finditer(labelled):
                slot, value = match.groups()
                if slot in massive.SLOTS:
                    yield int(slot == "place_name"), value


def attested(records):
    iahlt = {
        (int(tag != "PER"), key)
        for record in records for start, end, tag in record["label"]
        if tag in {"PER", "GPE", "LOC"} and (key := phrase_key(record["text"][start:end])) is not None
    }
    recorded = {(kind, key) for kind, value in slots() if (key := phrase_key(value)) is not None}
    phrases = iahlt | recorded
    summary = dict(iahlt=len(iahlt), massive=len(recorded), shared=len(iahlt & recorded), combined=len(phrases))
    signature = hashlib.sha256(repr(sorted(phrases)).encode()).hexdigest()
    return phrases, summary, signature


def family_masks(item, eligible, names, phrases):
    # PER and LOC must both beat O and ORG. The neighbor must already be a
    # native PROPN. Do not extend through punctuation or across sentence rows.
    entity = item.margins[:, :2].argmax(axis=1)
    strong = item.margins[:, :2].max(axis=1) > np.maximum(0, item.margins[:, 2])
    anchors = (item.base == "PROPN") & strong
    neighboring = np.zeros(len(item.base), bool)
    witnessed = np.zeros(len(item.base), bool)
    offset = 0
    words = list(map(massive.word_key, item.forms))
    for group in item.positions:
        end = offset + len(group)
        for index in range(offset, end):
            if not (eligible[index] and strong[index]):
                continue
            kind = entity[index]
            for other in (index - 1, index + 1):
                if not (offset <= other < end and anchors[other] and entity[other] == kind):
                    continue
                neighboring[index] = True
                first, last = sorted((index, other))
                if any((kind, tuple(words[start:stop])) in phrases
                       for start in range(max(offset, last - MAX_PHRASE + 1), first + 1)
                       for stop in range(last + 1, min(start + MAX_PHRASE, end) + 1)):
                    witnessed[index] = True
        offset = end
    check(offset == len(words), "name phrase mask changed alignment")
    return dict(singleton=eligible & massive.supported_mask(item, names),
                adjacent=neighboring, attested_phrase=witnessed)


def readout(rows, counts, forms, phrases, model, *, raw=False):
    item, eligible, matrix, gold = massive.anchors(rows, counts, raw=raw)
    score = massive.logistic.probability(matrix, model)
    return item, gold, score, family_masks(item, eligible, forms, phrases)


def changes(item, gold, choose, omit=()):
    retained = np.repeat([i not in omit for i in range(len(item.positions))], list(map(len, item.positions)))
    labelled = retained & np.isin(gold, POS)
    selected = choose & labelled
    fixed = int((selected & (gold == "PROPN")).sum())
    broken = int((selected & (gold == item.base)).sum())
    correct = int((labelled & (gold == item.base)).sum())
    return dict(words=int(labelled.sum()), proposed=int(selected.sum()), fixed=fixed, broken=broken,
                gain=fixed-broken, baseline=correct, correct=correct+fixed-broken)


def fit(counts, forms, phrases, model, validation, pins, sources):
    _, gold, score, masks = readout(validation, counts, forms, phrases, model)
    labelled = np.not_equal(gold, None)
    reference = read(PREVIOUS)["thresholds"]["massive_added"]
    cuts = sorted(set(CUTS) | {cut for cut in reference.values() if cut is not None})
    precision = {family: [massive.names.rates(gold, mask & (score >= cut), labelled) for cut in cuts]
                 for family, mask in masks.items()}
    curves = {}
    for name, (examples, _) in literal.partitions().items():
        rows = [row for row, _ in examples]
        item, truth, score, masks = readout(rows, counts, forms, phrases, model)
        curves[name] = {family: [changes(item, truth, mask & (score >= cut)) for cut in cuts]
                        for family, mask in masks.items()}
        print("calibrated", name, len(item.base), {family: int(mask.sum()) for family, mask in masks.items()},
              flush=True)
    gates = {}
    for family in FAMILIES:
        valid = []
        for i, cut in enumerate(cuts):
            entity = precision[family][i]
            folds = [row[family][i]["gain"] for row in curves.values()]
            if (entity["picked"] >= MIN_ENTITY_PROPOSALS and entity["precision"] >= MIN_ENTITY_PRECISION
                    and min(folds) >= 0 and sum(folds) > 0):
                valid.append((sum(folds), cut))
        gates[family] = max(valid)[1] if valid else None
    massive.names.save(FIT, dict(pins=pins, sources=sources, cuts=cuts, entity=precision, written=curves, gates=gates,
                                 minimum_entity_precision=MIN_ENTITY_PRECISION, minimum_entity_proposals=MIN_ENTITY_PROPOSALS))
    print("sealed", digest(FIT), gates, flush=True)


def evaluate(counts, forms, phrases, model, pins, training, validation, extra, seal):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins, "name phrase fit changed after sealing")
    fitted = read(FIT)
    minimum = read(PREVIOUS)["thresholds"]["massive_added"]["candidate"]
    modes = fitted["gates"]
    datasets = read(MANIFEST) | read(SOURCES)
    scores = dict(seal=seal, treebanks={})
    old_scores = read(PREVIOUS.with_name("scores.json"))

    def run(rows, *, raw=False):
        item, gold, score, masks = readout(rows, counts, forms, phrases, model, raw=raw)
        chosen = {name: masks[name] & (score >= cut) if cut is not None else np.zeros(len(score), bool)
                  for name, cut in modes.items()}
        return item, gold, chosen, {name: mask & (score >= minimum) for name, mask in masks.items()}

    for name, expected in massive.names.EXPECTED.items():
        text = read_pinned(Path("data"), datasets[name]["splits"]["test"])[".conllu"]
        rows, _ = dataset(text)
        parts = literal.ud_groups(text, rows)
        item, gold, chosen, candidates = run(rows)
        omit, overlap = massive.names.screened(rows, training + validation + extra, include_pos=True)
        blank = np.zeros(len(item.base), bool)
        entry = dict(overlap=overlap)
        for scope, exclude in (("all", set()), ("screened", omit)):
            baseline = changes(item, gold, blank, exclude)
            scores_for_scope = dict(baseline=baseline,
                guarded={arm: changes(item, gold, decision, exclude) for arm, decision in chosen.items()},
                candidate_diagnostic={arm: changes(item, gold, decision, exclude) for arm, decision in candidates.items()})
            if scope == "all":
                check((baseline["baseline"], baseline["words"]) == expected, "released POS changed")
            entry[scope] = scores_for_scope
        keep = [(row, pieces, i) for i, (row, pieces) in enumerate(zip(rows, parts, strict=True))
                if row.spans is not None]
        raw_rows, raw_parts, ids = zip(*keep, strict=True)
        raw, _, changed, _ = run(raw_rows, raw=True)
        omitted = {i for i, rowid in enumerate(ids) if rowid in omit}
        native = literal.traces({literal.RELEASED: massive.names.MODELS["released"]},
                                [row.text for row in raw_rows], raw=True)[literal.RELEASED]
        patched = dict(released=native, **{arm: massive.traced(decision, raw, native)
                                         for arm, decision in changed.items()})
        entry["clitics"] = {}
        for scope, rejected in (("all", set()), ("screened", omitted)):
            result = {arm: literal.raw_ud(raw_rows, raw_parts, output, rejected)["piece"]
                      for arm, output in patched.items()}
            check(result["released"] == old_scores["treebanks"][name]["raw"]["released"][scope],
                  "released literal trace changed")
            entry["clitics"][scope] = result
        scores["treebanks"][name] = entry
        print(name, {arm: (row["fixed"], row["broken"]) for arm, row in
                     entry["all"]["candidate_diagnostic"].items()}, flush=True)
    reviewed, coverage = massive.names.modern_pos()
    item, gold, chosen, candidates = run(reviewed)
    screened, overlap = massive.names.screened(reviewed, training + validation + extra, include_pos=True)
    scores["reviewed_iahlt"] = dict(coverage=coverage, overlap=overlap,
        guarded={arm: changes(item, gold, decision, screened) for arm, decision in chosen.items()},
        candidate_diagnostic={arm: changes(item, gold, decision, screened) for arm, decision in candidates.items()})
    massive.names.save(SCORES, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    literal.native.validate()
    train, _, counts, val, extra, forms, scan, native_pins, _ = massive.context()
    previous = read(PREVIOUS)
    check(all(native_pins[name] == previous["pins"][name] for name in ("model", "replay", "files", "source")),
          "prior MASSIVE inputs changed")
    check(hashlib.sha256("\n".join(sorted(forms)).encode()).hexdigest() == previous["supported_forms_sha256"],
          "prior MASSIVE spelling support changed")
    records, _ = massive.names.source("train")
    phrases, stats, signature = attested(records)
    pins = dict(native_pins, scorer=digest(Path(__file__)), previous=digest(PREVIOUS),
                previous_scorer=digest(Path(massive.__file__)), phrase_index=signature)
    model = previous["models"]["massive_added"]
    if args.evaluate_seal:
        evaluate(counts, forms, phrases, model, pins, train, val, extra, args.evaluate_seal)
    else:
        fit(counts, forms, phrases, model, val, pins, dict(phrases=stats, singleton=scan))


if __name__ == "__main__":
    main()
