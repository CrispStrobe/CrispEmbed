"""Measure permissive entity-catalog features for native Arabic POS candidates."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import chain, product
from pathlib import Path
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

import arabic_grammar_pos as grammar
import arabic_name_candidates as names
from arabic_chainbank_pos import bare
from report_refinement import check, digest, read

ROOT = grammar.shape.ROOT / "arabic-catalog-pos"
FIT = Path("ar.catalog-fit.json")
SCORES = Path("ar.catalog-scores.json")
CATALOG_PINS = ROOT / "catalog.sha256"
EARLIER = ROOT.parent / "arabic-name-candidates" / "fit.json"
INCUMBENT = ROOT.parent / "arabic-grammar-pos" / "scores.json"
MAX_WORDS = 4
PLACE_TYPES = {"Q515", "Q3957", "Q532", "Q486972", "Q6256", "Q3624078", "Q82794",
               "Q10864048", "Q56061", "Q5107", "Q23442", "Q4022", "Q8502"}


@lru_cache(maxsize=131072)
def word_key(form):
    form = bare(form)
    if len(form) >= 2 and all(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in form):
        return form
    return None


def catalog():
    """Index typed names only, retaining the original alef/hamza spelling."""
    entries = {}
    files = {}
    counts = Counter()

    def add(label, bits):
        key = tuple(map(word_key, (label or "").split()))
        if key and len(key) <= MAX_WORDS and None not in key:
            entries[key] = entries.get(key, 0) | bits

    for line in CATALOG_PINS.read_text().splitlines():
        expected, file = line.split()
        path = Path(file)
        check(digest(path) == expected, f"invalid entity catalog shard {file}")
        files[file] = expected
        if path.parent.name == "places":
            fields = ["name_ar", "feature_class"]
            for batch in pq.ParquetFile(path).iter_batches(columns=fields):
                for record in batch.to_pylist():
                    if record["feature_class"] in {"A", "H", "P", "T"}:
                        add(record["name_ar"], 1)
                        counts["gazetteer_records"] += 1
        else:
            fields = ["label_ar", "aliases_ar", "instance_of"]
            for batch in pq.ParquetFile(path).iter_batches(columns=fields):
                for record in batch.to_pylist():
                    types = set(record["instance_of"] or ())
                    bit = 2 if "Q5" in types else (4 if types & PLACE_TYPES else 0)
                    if bit:
                        add(record["label_ar"], bit)
                        for alias in record["aliases_ar"] or ():
                            add(alias, bit)
                        counts["atlas_persons" if bit == 2 else "atlas_places"] += 1
    summary = {name: sum(bool(bits & bit) for bits in entries.values())
               for name, bit in (("gazetteer_keys", 1), ("atlas_person_keys", 2), ("atlas_place_keys", 4))}
    return entries, dict(counts, **summary, keys=len(entries), multiword=sum(len(k) > 1 for k in entries)), files


def catalog_features(item, entries):
    features = np.zeros((len(item.forms), 5), dtype=np.float64)
    start = 0
    for sentence in item.positions:
        words = tuple(map(word_key, item.forms[start:start + len(sentence)]))
        for i in range(len(words)):
            for length in range(1, min(MAX_WORDS, len(words) - i) + 1):
                bits = entries.get(words[i:i + length], 0)
                if bits:
                    match = features[start + i:start + i + length]
                    match[:, 0] = np.maximum(match[:, 0], length)
                    match[:, 1:4] = np.maximum(match[:, 1:4], [bool(bits & bit) for bit in (1, 2, 4)])
                    match[:, 4] = np.maximum(match[:, 4], length > 1)
        start += len(words)
    return features


def name_panel(rows, entries, counts, *, by_doc=None, raw=False):
    item = names.native(rows, raw=raw)
    docs = [row.work for row in rows for _ in row.forms] if by_doc is not None else None
    eligible, prior, _ = names.anchors(item, counts, docs=docs, by_doc=by_doc)
    extra = catalog_features(item, entries)
    return item, eligible, extra, {"control": prior, "catalog": np.column_stack((prior, extra))}


def fit_logistic(features, labels):
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < .05] = 1.
    matrix = np.column_stack((np.ones(len(features)), (features - center) / scale))

    def loss(weights):
        values = matrix @ weights
        penalty = .01 * weights.copy()
        penalty[0] = 0
        return (np.mean(np.logaddexp(0, values) - labels * values) + .5 * weights @ penalty,
                matrix.T @ (expit(values) - labels) / len(labels) + penalty)

    result = minimize(loss, np.zeros(matrix.shape[1]), method="L-BFGS-B", jac=True)
    check(result.success, str(result.message))
    return dict(center=center.tolist(), scale=scale.tolist(), weights=result.x.tolist())


def probability(features, fit):
    weights = np.asarray(fit["weights"])
    return expit((features - fit["center"]) / fit["scale"] @ weights[1:] + weights[0])


def entity_rows(split, train=(), excluded_docs=(), cap=0):
    records, _ = names.source(split)
    rows = list(names.word_rows(records, excluded_docs))
    excluded, overlap = names.screened(rows, train) if train else (set(), {})
    return names.trimmed([row for i, row in enumerate(rows) if i not in excluded], cap), overlap


def entity_scores(rows, entries, counts, fits, thresholds):
    _, eligible, _, matrices = name_panel(rows, entries, counts)
    gold = np.asarray([tag for row in rows for tag in row.tags], dtype=object)
    scored = eligible & np.not_equal(gold, None)
    results = {}
    for arm, matrix in matrices.items():
        score = probability(matrix, fits[arm])
        results[arm] = {
            band: names.rates(gold, score >= cut if cut is not None else np.zeros(len(score), dtype=bool), scored)
            for band, cut in thresholds[arm].items()
        }
    return results


def restore():
    natural, shape = grammar.natural, grammar.shape
    check(digest(shape.PRIOR) == shape.PRIOR_SHA and digest(grammar.PRIOR) == grammar.PRIOR_SHA,
          "wrong archived incumbent")
    earlier = read(shape.PRIOR)
    grammar_fit = INCUMBENT.with_name("fit.json")
    check(read(INCUMBENT)["seal"] == digest(grammar_fit), "grammar fit and scores do not match")
    check(all(gate is None for gate in read(grammar_fit)["gates"].values())
          and all(gate is None for gate in read(grammar.PRIOR)["gates"].values()),
          "archived grammar or shape gates changed")
    load, _, pins = grammar.context.initialize()
    columns = grammar.splitters.vocabulary()
    heads = grammar.chainbank.load()
    inflected, _ = natural.generated(heads)
    old_gate = read(natural.INCUMBENT)["gates"]["lexicon"]

    def capture(rows, raw=False):
        view = natural.capture(load, columns, rows, heads, old_gate, raw=raw)
        tags = view.panel.base.copy()
        for family, gate in earlier["gates"].items():
            if gate is not None:
                panel = (natural.contextual(view, earlier["training"]) if family == "context"
                         else natural.dictionary(view, inflected, "inflected"))
                use = natural.mask(panel, family, **gate)
                tags[use] = panel.target[use]
        return replace(view, panel=replace(view.panel, base=tags))

    return capture, dict(pins, incumbent=digest(INCUMBENT), name_prior=digest(EARLIER))


def verify_alignment(panel, item, *, raw=False):
    # The supplied-token POS interface returns token indices. The name
    # interface separately verifies supplied offsets against input bytes.
    positions = panel.native.split.positions
    aligned = positions == item.positions if raw else list(map(len, positions)) == list(map(len, item.positions))
    check(aligned and np.array_equal(panel.first, item.base), "catalog and incumbent token alignment changed")


def gate_mask(base, permitted, catalog_values, score, gate):
    if gate is None:
        return np.zeros(len(base), dtype=bool)
    return (permitted & np.isin(base, names.ELIGIBLE_POS) & (score >= gate["cut"])
            & (catalog_values[:, 0] >= gate["length"]))


def train(capture, pins, entries, counts, train_rows, val_rows, overlap):
    chosen = names.trimmed(train_rows, names.FIT_TOKENS)
    by_doc, _ = names.source_counters(train_rows)
    _, eligible, _, matrices = name_panel(chosen, entries, counts, by_doc=by_doc)
    gold = np.asarray([tag for row in chosen for tag in row.tags], dtype=object)
    valid = eligible & np.not_equal(gold, None)
    fits = {arm: fit_logistic(matrix[valid], gold[valid].astype(float)) for arm, matrix in matrices.items()}
    train_tokens = int(valid.sum())
    _, eligible, _, matrices = name_panel(val_rows, entries, counts)
    gold = np.asarray([tag for row in val_rows for tag in row.tags], dtype=object)
    valid = eligible & np.not_equal(gold, None)
    thresholds = {arm: {band: names.threshold(probability(matrix, fits[arm]), gold, valid, floor)
                        for band, floor in names.REQUIRED_PRECISION.items()}
                  for arm, matrix in matrices.items()}
    print("sealed entity thresholds", thresholds, flush=True)
    bands = sorted({cut for cut in thresholds["catalog"].values() if cut is not None}
                   | {.5, .65, .75, .85, .90, .95, .98, .99})
    trials = [dict(cut=cut, length=length) for cut, length in product(bands, (1, 2))]
    groups, screens = grammar.dual.lit_panels()
    groups["modern-iahlt-replay"] = grammar.dual.modern_panel()
    groups["tatoeba-reviewed"] = grammar.natural.reviewed()[0]["dev"]
    results = {}
    for name, rows in groups.items():
        rows = names.trimmed(rows, 8000)
        view = capture(rows)
        item, eligible, extra, matrices = name_panel(rows, entries, counts)
        verify_alignment(view.panel, item)
        score = probability(matrices["catalog"], fits["catalog"])
        panel = replace(view.panel, target=np.full(len(score), "PROPN"))
        results[name] = [grammar.tally(panel, gate_mask(panel.base, eligible, extra, score, gate)) for gate in trials]
        print("calibrated", name, len(item.forms), flush=True)
    viable = [(gate, scores) for gate, scores in zip(trials, zip(*results.values(), strict=True), strict=True)
              if min(row["gain"] for row in scores) >= 0 and sum(row["gain"] for row in scores) > 0]
    best = max(viable, key=lambda pair: (sum(row["gain"] for row in pair[1]),
                                        -sum(row["broken"] for row in pair[1]),
                                        pair[0]["cut"], pair[0]["length"]), default=None)
    record = dict(pins=pins, fits=fits, thresholds=thresholds, calibration=dict(trials=trials, curves=results,
                  screens=screens, gate=best[0] if best else None), fit_entity_tokens=train_tokens,
                  validation_overlap=overlap,
                  validation=entity_scores(val_rows, entries, counts, fits, thresholds))
    names.save(FIT, record)
    print("POS gate", record["calibration"]["gate"], "seal", digest(FIT), flush=True)


def evaluate(seal, capture, pins, entries, counts, train_rows, full_val, archive):
    check(digest(FIT) == seal and read(FIT)["pins"] == pins, "catalog fit changed after sealing")
    fit = read(FIT)
    earlier = read(EARLIER)

    def verify(rows, raw=False):
        view = capture(rows, raw=raw)
        item, eligible, extra, matrices = name_panel(view.panel.native.rows, entries, counts, raw=raw)
        verify_alignment(view.panel, item, raw=raw)
        score = probability(matrices["catalog"], fit["fits"]["catalog"])
        use = gate_mask(view.panel.base, eligible, extra, score, fit["calibration"]["gate"])
        panel = replace(view.panel, target=np.where(use, "PROPN", view.panel.base))
        prior = view.panel.native.residual
        prior_hits = (prior.gold == item.base)
        matches = prior.gold[prior.tokens] == prior.columns[prior.alternatives]
        prior_hits[prior.tokens[matches]] = True
        old_names = names.choose(item, counts, earlier)["learned-candidate"]
        old_hits = prior_hits | (old_names & (prior.gold == "PROPN"))
        cut = fit["thresholds"]["catalog"]["candidate"]
        proposals = eligible & (extra[:, 0] > 0) & (score >= cut) if cut is not None else np.zeros(len(score), dtype=bool)
        return panel, old_hits, proposals

    old = read(INCUMBENT)["treebanks"]
    report = dict(seal=seal, treebanks={})
    manifest = read(grammar.MANIFEST) | read(grammar.SOURCES)
    for name in grammar.EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = grammar.inputs(pin, Path("data"))
        for row in rows:
            row.tags = [tag if tag in grammar.POS else None for tag in row.tags]
        panel, hits, proposals = verify(rows)
        excluded, coverage = grammar.splitters.screen(rows, {"train", "dev"})
        fresh, entity_overlap = names.screened(rows, chain(train_rows, full_val))
        catalog_mask = proposals & (panel.native.split.gold == "PROPN")
        raw = grammar.previous.raw_f1(verify(rows, raw=True)[0])
        entry = dict(overlap=coverage, further_entity_overlap=entity_overlap, raw=raw)
        for scope, omit in (("all", set()), ("screened", excluded), ("screened_entity", excluded | fresh)):
            mask = np.repeat([i not in omit for i in range(len(rows))], [len(row.forms) for row in rows])
            surface = grammar.previous.surface(panel, omit)
            entry[scope] = dict(surface, earlier_candidate_hits=int((hits & mask).sum()),
                                extra_catalog_hits=int((catalog_mask & ~hits & mask).sum()),
                                new_candidate_hits=int(((hits | catalog_mask) & mask).sum()),
                                catalog_proposals=int((proposals & mask).sum()),
                                catalog_correct_propn=int((catalog_mask & mask).sum()))
            if scope in old[name]:
                check(surface["baseline_correct"] == old[name][scope]["candidate_correct"],
                      "archived incumbent POS changed")
        check(raw["earlier"] == old[name]["raw"]["candidate"], "archived raw POS changed")
        if name == "ar_pud":
            check(entry["all"]["earlier_candidate_hits"] == 18867, "archived PUD name coverage changed")
        report["treebanks"][name] = entry
        print(name, [(scope, entry[scope]["candidate_correct"], entry[scope]["extra_catalog_hits"])
                     for scope in ("all", "screened", "screened_entity")], flush=True)

    rows, provenance = names.modern_pos()
    panel, _, _ = verify(rows)
    excluded, overlap = names.screened(rows, chain(train_rows, full_val), include_pos=True)
    report["reviewed_iahlt"] = dict(provenance=provenance, overlap=overlap,
                                  **grammar.previous.surface(panel, excluded))
    check(digest(archive) == grammar.SHA, "wrong historical evaluation archive")
    rows, _ = grammar.source_rows(archive)
    excluded, coverage = names.screened(rows, chain(train_rows, full_val), include_pos=True)
    report["al_ansari"] = dict(overlap=coverage)
    for genre in ("classical", "modern"):
        subset = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        report["al_ansari"][genre] = grammar.previous.surface(verify(subset, raw=True)[0],
                                                              normalizer=grammar.conjunction)
    excluded_docs = {row.work for row in chain(train_rows, full_val)}
    rows, overlap = entity_rows("test", train_rows + full_val, excluded_docs, names.TEST_TOKENS)
    report["ner_test"] = dict(overlap=overlap, scores=entity_scores(rows, entries, counts, fit["fits"], fit["thresholds"]))
    report["both_improved"] = all(row[scope]["delta_points"] > 0 for row in report["treebanks"].values()
                                 for scope in ("all", "screened"))
    names.save(SCORES, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("evaluation requires the sealed fit and the pinned audit archive")
    entries, coverage, files = catalog()
    original, _ = names.source("train")
    train_rows = list(names.word_rows(original))
    by_doc, counts = names.source_counters(train_rows)
    original, _ = names.source("val")
    full_val = list(names.word_rows(original, by_doc))
    excluded, overlap = names.screened(full_val, train_rows)
    validation = names.trimmed([row for i, row in enumerate(full_val) if i not in excluded], names.VAL_TOKENS)
    capture, pins = restore()
    pins.update(catalog_coverage=coverage, catalog_files=files, scorer=digest(Path(__file__)),
                entity={part: digest(Path(part + ".ner")) for part in ("train", "val")})
    print("typed catalog", coverage, flush=True)
    if args.evaluate_seal:
        evaluate(args.evaluate_seal, capture, pins, entries, counts, train_rows, full_val, args.audit_archive)
    else:
        train(capture, pins, entries, counts, train_rows, validation, overlap)


if __name__ == "__main__":
    main()
