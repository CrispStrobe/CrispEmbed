"""Measure Arabic name transfer from localized slot annotations."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
from itertools import chain
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq

import arabic_catalog_pos as logistic
import arabic_literal_selection as literal
import arabic_name_candidates as names
import arabic_pos_evidence as prior
from eval_spans import Sentence, dataset
from persian_source import sentences
from prepare_ud import MANIFEST, POS, read_pinned
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, keys, normalize

ROOT = V3.parent
EARLIER = ROOT / "arabic-name-candidates/fit.json"
FIT = Path("ar.massive-fit.json")
SCORES = Path("ar.massive-scores.json")
ARMS = ("iahlt_resampled", "massive_added")
MASSIVE = {
    "train": "39f70ecf4468d75dbdf8fc302e3870ac11e96c23c69b6b38d6ae8dce85d7daa7",
    "validation": "c115c2649645c19dd1770704da10ae79a957e59b6ea71575be2b3fd3e21c99e1",
    "test": "fabc7afec26a29ec31c2deb016d47f9a4e38c33fa63c4b92b9f069e2b9f1054c",
}
SPAN = re.compile(r"\[([a-z_]+)\s*:\s*([^\[\]]+?)\s*\]")
SLOTS = {"person", "place_name", "artist_name"}
GENERIC = frozenset(
    "العالم الأرض الارض الكوكب البلد المدينة القرية المنزل البيت العمل المدرسة الجامعة المكتب الشارع "
    "المطار المحطة المستشفى الفندق المطعم السوق المقهى الحديقة الشاطئ القارة الخليج الشمال الجنوب الشرق "
    "الغرب الوسط المنطقة الحي المركز العاصمة أمي امي أبي ابي أخي اخي أختي اختي أخت اخ والدتي والدي "
    "أبوي ابوي زوجتي زوجي ابني ابنتي بنتي ولدي صديقي صديقتي حبيبي حبيبتي مديري المدير السائق الطبيب"
    .split()
)
CUTS = (.75, .85, .90, .95, .975)


def word_key(form):
    return "".join(ch for ch in unicodedata.normalize("NFC", form)
                   if not unicodedata.combining(ch) and ch != "ـ")


def load_massive(part):
    path = Path(f"massive-{part}.parquet")
    check(digest(path) == MASSIVE[part], f"wrong MASSIVE {part} archive")
    rows, seen = [], set()
    scan = Counter()
    fields = ("id", "utt", "annot_utt")
    for batch in pq.ParquetFile(path).iter_batches(columns=fields, use_threads=False):
        for rec in batch.to_pylist():
            scan["utterances"] += 1
            raw_id = rec["id"]
            check(raw_id not in seen, "duplicate MASSIVE utterance ID")
            seen.add(raw_id)
            labelled = rec["annot_utt"]
            text, hits, stop = "", {}, 0
            marks = list(SPAN.finditer(labelled))
            for match in marks:
                text += labelled[stop:match.start()]
                slot, term = match.groups()
                value = word_key(term)
                if slot in SLOTS and re.fullmatch(r"[ء-ي]{2,}", value) and value not in GENERIC:
                    span = (len(text.encode()), len((text + term).encode()))
                    hits[span] = (slot, value)
                text += term
                stop = match.end()
            text += labelled[stop:]
            if text != rec["utt"]:
                scan["inexact_reconstructions"] += 1
                continue
            if not hits:
                continue
            template = tuple(piece for piece in re.findall(r"[\w]+",
                             SPAN.sub(lambda match: f" SLOT_{match[1]} ", labelled).casefold()))
            for words, bounds in sentences(text):
                spans = {i: hits[span] for i, span in enumerate(bounds) if span in hits}
                if spans and 3 <= len(words) <= 64:
                    flags = [True if i in spans else None for i in range(len(words))]
                    rows.append((Sentence(words, flags, None, None, f"massive-{raw_id}"), template, spans))
    return rows, dict(scan)


def name_examples(training, validation):
    rows, scan = load_massive("train")
    rejected, overlap = names.screened([row for row, _, _ in rows], chain(training, validation),
                                       include_pos=True)
    by_name = defaultdict(set)
    unique = set()
    accepted = []
    for i, (row, template, spans) in enumerate(rows):
        if i in rejected:
            continue
        signature = tuple(keys(row.forms))
        if signature in unique:
            continue
        unique.add(signature)
        accepted.append((row, template, spans))
        for _, name in spans.values():
            by_name[name].add(template)
    repeated = {name for name, templates in by_name.items() if len(templates) >= 2}
    supported = {name for name in repeated
                 if not (name[0] in "لبكوف" and name[1:] in by_name)}
    used = set()
    picked = []
    for row, template, spans in sorted(accepted, key=lambda value: value[0].work):
        chosen = set()
        for i, (slot, name) in spans.items():
            entry = (name, template)
            if name in supported and entry not in used:
                used.add(entry)
                chosen.add(i)
        if chosen:
            picked.append(replace(row, tags=[True if i in chosen else None for i in range(len(row.forms))]))
    check(picked, "no aligned names across templates")
    return picked, supported, {
        **scan, "sentence_candidates": len(rows), "screened_overlap": overlap,
        "distinct_name_forms": len(by_name), "supported_name_forms": len(supported),
        "sample_sentences": len(picked), "positive_slots": len(used)
    }, {template for _, template, _ in accepted}


def anchors(rows, counts, by_doc=None, *, raw=False):
    item = names.native(rows, raw=raw)
    docs = [row.work for row in rows for _ in row.forms] if by_doc is not None else None
    eligible, matrix, _ = names.anchors(item, counts, docs=docs, by_doc=by_doc)
    gold = np.asarray([tag for row in rows for tag in row.tags], dtype=object)
    return item, eligible, matrix, gold


def context():
    all_train, _ = names.source("train")
    training = list(names.word_rows(all_train))
    by_doc, counts = names.source_counters(training)
    all_val, _ = names.source("val")
    validation = list(names.word_rows(all_val, by_doc))
    excluded, _ = names.screened(validation, training)
    validation = names.trimmed([row for i, row in enumerate(validation) if i not in excluded], names.VAL_TOKENS)
    picked, support, scan, templates = name_examples(training, validation)
    pins = dict(model=digest(names.MODELS["released"]), replay=digest(names.TRAINING), native=digest(names.BINARY),
                files={part: digest(Path(part + ".ner")) for part in ("train", "val")},
                baseline_fit=digest(EARLIER), source=MASSIVE["train"], scorer=digest(Path(__file__)))
    return training, by_doc, counts, validation, picked, support, scan, pins, templates


def supported_mask(item, support):
    return np.asarray([word_key(form) in support for form in item.forms], dtype=bool)


def fit_models(training, by_doc, counts, validation, picked, support, scan, pins):
    train = names.trimmed(training, names.FIT_TOKENS)
    _, eligible, x, gold = anchors(train, counts, by_doc)
    valid = eligible & np.not_equal(gold, None)
    x, y = x[valid], gold[valid].astype(float)
    _, candidate, z, proxy = anchors(picked, counts)
    z = z[candidate & np.equal(proxy, True)]
    check(len(z) >= 30, "insufficient MASSIVE positives on eligible words")
    positives = x[y == 1]
    reference = np.random.default_rng(20270101).choice(len(positives), size=len(z), replace=False)
    expanded = np.r_[y, np.ones(len(z))]
    models = {
        ARMS[0]: logistic.fit_logistic(np.vstack((x, positives[reference])), expanded),
        ARMS[1]: logistic.fit_logistic(np.vstack((x, z)), expanded),
    }
    _, eligible, matrix, gold = anchors(validation, counts)
    valid = eligible & np.not_equal(gold, None)
    thresholds, rates = {}, {}
    for arm, fitted in models.items():
        score = logistic.probability(matrix, fitted)
        thresholds[arm] = {band: names.threshold(score, gold, valid, floor)
                           for band, floor in names.REQUIRED_PRECISION.items()}
        rates[arm] = {band: names.rates(gold, score >= cut if cut is not None else np.zeros(len(score), bool),
                                       valid) for band, cut in thresholds[arm].items()}
    print("MASSIVE source and matched fit", scan, "eligible additions", len(z), thresholds, flush=True)
    trials = {arm: sorted(set(CUTS) | {c for c in thresholds[arm].values() if c is not None}) for arm in ARMS}
    panels = {arm: {} for arm in ARMS}
    for name, (examples, _) in literal.partitions().items():
        rows = [row for row, _ in examples]
        item, eligible, matrix, truth = anchors(rows, counts)
        apply = eligible & np.isin(truth, POS) & supported_mask(item, support)
        for arm, fitted in models.items():
            score = logistic.probability(matrix, fitted)
            results = []
            for cut in trials[arm]:
                accepted = apply & (score >= cut)
                repairs = int(np.count_nonzero(accepted & (truth == "PROPN")))
                losses = int(np.count_nonzero(accepted & (truth == item.base)))
                results.append(dict(exposed=int(accepted.sum()), repairs=repairs, losses=losses,
                                    gain=repairs - losses))
            panels[arm][name] = results
        print("calibrated", name, len(item.forms), flush=True)
    gates = {}
    for arm, panel in panels.items():
        rows = zip(trials[arm], zip(*panel.values(), strict=True), strict=True)
        gains = [(sum(row["gain"] for row in results), cut) for cut, results in rows
                 if min(row["gain"] for row in results) >= 0 and sum(row["gain"] for row in results) > 0]
        gates[arm] = max(gains)[1] if gains else None
    names.save(FIT, dict(pins=pins, models=models, thresholds=thresholds, validation=rates,
                        fit=dict(pos=int(y.sum()), neg=int((1-y).sum()), added_per_arm=len(z)),
                        source=scan, supported_forms_sha256=hashlib.sha256(
                            "\n".join(sorted(support)).encode()).hexdigest(),
                        calibration=dict(trials=trials, panels=panels, gates=gates)))
    print("sealed", digest(FIT), gates, flush=True)


def outputs(item, eligible, matrix, support, fit):
    result = {}
    supported = eligible & supported_mask(item, support)
    for arm, fitted in fit["models"].items():
        score = logistic.probability(matrix, fitted)
        cut = fit["thresholds"][arm]["candidate"]
        candidate = eligible & (score >= cut) if cut is not None else np.zeros(len(score), bool)
        guard = fit["calibration"]["gates"][arm]
        selected = supported & (score >= guard) if guard is not None else np.zeros(len(score), bool)
        result[arm] = (candidate, selected)
    return result


def written(rows, item, truth, omit, available, arms):
    keep = np.repeat([i not in omit for i in range(len(rows))], [len(row.forms) for row in rows])
    assessed = keep & np.isin(truth, POS)
    report = dict(tokens=int(assessed.sum()), baseline=int((assessed & (truth == item.base)).sum()),
                  prior_candidates=int((assessed & available).sum()), arms={})
    for arm, (proposal, applied) in arms.items():
        fixes = proposal & (truth == "PROPN")
        after = np.where(applied, "PROPN", item.base)
        report["arms"][arm] = dict(extra=int((assessed & fixes & ~available).sum()),
                                   ceiling=int((assessed & (available | fixes)).sum()),
                                   correct=int((assessed & (after == truth)).sum()),
                                   applied=int((assessed & applied).sum()),
                                   proposals=int((assessed & proposal).sum()))
    return report


def traced(tags, item, traces):
    result = []
    offset = 0
    for positions, trace in zip(item.positions, traces, strict=True):
        check(list(trace) == positions, "raw name evidence changes component spans")
        output = {}
        for span in positions:
            previous = trace[span]
            check(item.base[offset] == previous.tag, "raw name evidence changes written tag")
            if tags[offset]:
                pieces = previous.components.copy()
                pieces[previous.representative] = (pieces[previous.representative][0], "PROPN")
                previous = replace(previous, tag="PROPN", components=pieces)
            output[span] = previous
            offset += 1
        result.append(output)
    return result


def evaluate(training, counts, validation, picked, support, pins, templates, seal):
    check(digest(FIT) == seal, "changed MASSIVE fit")
    fit = read(FIT)
    check(fit["pins"] == pins and fit["supported_forms_sha256"] ==
          hashlib.sha256("\n".join(sorted(support)).encode()).hexdigest(), "changed MASSIVE inputs")
    previous = read(EARLIER)
    models, columns, _ = prior.prepare_models()
    datasets = read(MANIFEST) | read(SOURCES)
    report = dict(seal=seal, treebanks={}, massive={})
    for name, expected in names.EXPECTED.items():
        source = datasets[name]["splits"]["test"]
        text = read_pinned(Path("data"), source)[".conllu"]
        rows, _ = dataset(text)
        parts = literal.ud_groups(text, rows)
        item, eligible, matrix, truth = anchors(rows, counts)
        earlier = prior.capture(rows, models, columns)
        check(np.array_equal(earlier.gold, truth) and np.array_equal(columns[earlier.base], item.base),
              "earlier candidate alignment changed")
        available = truth == item.base
        matching = truth[earlier.tokens] == columns[earlier.alternatives]
        available[earlier.tokens[matching]] = True
        old_names = names.choose(item, counts, previous)["learned-candidate"]
        available |= old_names & (truth == "PROPN")
        if name == "ar_pud":
            check(available.sum() == 18867, "archived IAHLT proposal ceiling changed")
        arms = outputs(item, eligible, matrix, support, fit)
        omit, overlap = names.screened(rows, chain(training, validation, picked), include_pos=True)
        result = dict(all=written(rows, item, truth, set(), available, arms),
                      screened=written(rows, item, truth, omit, available, arms), overlap=overlap)
        check((result["all"]["baseline"], result["all"]["tokens"]) == expected, "treebank baseline changed")
        aligned = [(row, pieces, i) for i, (row, pieces) in enumerate(zip(rows, parts, strict=True))
                   if row.spans is not None]
        raw_rows, raw_parts, ids = zip(*aligned, strict=True)
        current, allowed, features, _ = anchors(raw_rows, counts, raw=True)
        raw_arms = outputs(current, allowed, features, support, fit)
        raw_omit = {i for i, index in enumerate(ids) if index in omit}
        native = literal.traces({literal.RELEASED: names.MODELS["released"]}, [row.text for row in raw_rows],
                                raw=True)[literal.RELEASED]
        traces = {arm: traced(selected, current, native) for arm, (_, selected) in raw_arms.items()}
        result["raw"] = {arm: {scope: literal.raw_ud(raw_rows, raw_parts, values, skip)["piece"]
                              for scope, skip in (("all", set()), ("screened", raw_omit))}
                         for arm, values in dict(released=native, **traces).items()}
        report["treebanks"][name] = result
        print(name, result["all"], flush=True)
    reviewed, coverage = names.modern_pos()
    item, eligible, matrix, truth = anchors(reviewed, counts)
    screen, overlap = names.screened(reviewed, chain(training, validation, picked), include_pos=True)
    report["reviewed_iahlt"] = dict(coverage=coverage, overlap=overlap,
                                   **written(reviewed, item, truth, screen, truth == item.base,
                                             outputs(item, eligible, matrix, support, fit)))
    records, _ = names.source("val")
    excluded_docs = {row.work for row in training} | {str(rec["doc_id"]) for rec in records}
    heldout, reserved = names.source("test")
    entity_rows = list(names.word_rows(heldout, excluded_docs))
    excluded, overlap = names.screened(entity_rows, chain(training, validation, picked))
    rows = names.trimmed([row for i, row in enumerate(entity_rows) if i not in excluded], names.TEST_TOKENS)
    item, eligible, matrix, truth = anchors(rows, counts)
    valid = eligible & np.not_equal(truth, None)
    arms = outputs(item, eligible, matrix, support, fit)
    report["iahlt_name_test"] = dict(sha256=names.NER_PINS["test"], reserved=reserved, overlap=overlap,
                                    tokens=len(truth), arms={
        arm: names.rates(truth, proposal, valid) for arm, (proposal, _) in arms.items()
    })
    for split in ("validation", "test"):
        source, scan = load_massive(split)
        withheld = [row for row, template, _ in source if template not in templates]
        item, eligible, matrix, truth = anchors(withheld, counts)
        positive = eligible & np.equal(truth, True)
        novel = positive & ~supported_mask(item, support)
        report["massive"][split] = dict(scan, template_disjoint_rows=len(withheld), eligible_positive=int(positive.sum()),
                                        outside_supported_forms=int(novel.sum()), arms={
            arm: dict(positive_detected=int((positive & select).sum()),
                      outside_supported_forms_detected=int((novel & select).sum()))
            for arm, (select, _) in outputs(item, eligible, matrix, support, fit).items()
        })
    names.save(SCORES, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    literal.native.validate()
    train, by_doc, counts, val, picked, support, scan, pins, templates = context()
    if args.evaluate_seal:
        evaluate(train, counts, val, picked, support, pins, templates, args.evaluate_seal)
    else:
        fit_models(train, by_doc, counts, val, picked, support, scan, pins)


if __name__ == "__main__":
    main()
