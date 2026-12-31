"""Calibrate Arabic name changes without replacing unknown-word tags."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_context_prior as context
import arabic_dual_pos as dual
import arabic_lexical_pos as lexical
import arabic_name_candidates as names
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


ROOT = Path(__file__).resolve().parents[2]
NAME_FIT = ROOT / "docs/validation/nlp/arabic-name-candidates/fit.json"
SEALED = Path("ar.name-repair-fit.json")
SCORES = Path("ar.name-repair-scores.json")
CUTS = (0.70, 0.80, 0.90, 0.95, 0.975)
MINIMUM_ENTITY_PRECISION = 0.95
MINIMUM_ENTITY_PROPOSALS = 3
CAP = 720


def prepare():
    base_load, baseline, pins = context.initialize()
    fitted = read(NAME_FIT)
    records, _ = names.source("train")
    training = list(names.word_rows(records))
    _, doc_counts = names.source_counters(training)
    names.save(names.ARTIFACT, sorted([word, tag, n] for (word, tag), n in doc_counts.items()))
    check(digest(names.ARTIFACT) == fitted["inputs"]["lexicon"], "name evidence changed")
    pins.update(name_fit=digest(NAME_FIT), name_doc_counts=digest(names.ARTIFACT), scorer=digest(Path(__file__)))

    def load(rows, *, raw=False):
        prior = base_load(rows, {}, raw)["context"]
        scored = names.native(prior.native.rows, raw=raw)
        check(np.array_equal(scored.base, prior.first), "native name probe changed released tags")
        if raw:
            check(scored.positions == prior.native.split.positions, "native name probe changed spans")
        baseline = prior.base
        _, scores = names.values(scored, doc_counts, fitted["fit"])
        counts = np.asarray([[doc_counts[normalize(w), True], doc_counts[normalize(w), False]] for w in scored.forms])
        reliable = (counts[:, 0] >= 2) & (10 * counts[:, 0] >= 9 * counts.sum(axis=1))
        corroborated = np.any(scored.top == "PROPN", axis=1) | ((counts[:, 0] >= 4) & (counts[:, 1] == 0))
        eligible = np.isin(baseline, ("NOUN", "ADJ")) & reliable & corroborated
        possible = np.where(eligible, "name", "")
        return lexical.Panel(prior.native, baseline, prior.first, np.full(len(baseline), "PROPN"), possible,
                             scores["learned"], np.ones(len(baseline), dtype=int))

    return load, baseline, pins, training


def sample(rows):
    by_key = sorted(enumerate(rows), key=lambda x: hashlib.sha256(f"ar-name-repair:{x[0]}".encode()).digest())
    return [row for _, row in by_key[:CAP]]


def calibrate(load, pins, training):
    records, reserved = names.source("val")
    validation = list(names.word_rows(records, {row.work for row in training}))
    excluded, overlap = names.screened(validation, training)
    rows = [row for i, row in enumerate(validation) if i not in excluded]
    entity = load(rows)
    truth = entity.native.split.gold
    curves = {}
    for cutoff in CUTS:
        accepted = lexical.proposals(entity, "name", cutoff, 0)
        curves[cutoff] = dict(entity=names.rates(truth, accepted, np.not_equal(truth, None)), pos={})
    works, screen = dual.lit_panels()
    works["modern-iahlt-replay"] = dual.modern_panel()
    for name, book in works.items():
        p = load(sample(book))
        truth = p.native.split.gold
        keep = np.isin(truth, POS)
        for cutoff in CUTS:
            accepted = lexical.proposals(p, "name", cutoff, 0) & keep
            fixed = int(np.count_nonzero(accepted & (truth == "PROPN")))
            broken = int(np.count_nonzero(accepted & (truth == p.base)))
            curves[cutoff]["pos"][name] = dict(fixed=fixed, broken=broken, gain=fixed-broken)
    candidates = [
        cutoff for cutoff, record in curves.items()
        if record["entity"]["picked"] >= MINIMUM_ENTITY_PROPOSALS
        and record["entity"]["precision"] >= MINIMUM_ENTITY_PRECISION
        and min(m["gain"] for m in record["pos"].values()) >= 0
    ]
    cutoff = max(candidates, key=lambda x: (curves[x]["entity"]["correct"], x), default=None)
    gates = {"name": None if cutoff is None else dict(floor=cutoff, votes=0)}
    fit = dict(inputs=pins, gates=gates, calibration=curves, entity_overlap=overlap,
               reserved_article_records=reserved, literary_overlap=screen,
               minimum_entity_precision=MINIMUM_ENTITY_PRECISION,
               minimum_entity_proposals=MINIMUM_ENTITY_PROPOSALS)
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def evaluate(load, previous, pins, seal, archive):
    check(digest(SEALED) == seal, "name repair changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "name repair inputs changed")
    gates = fit["gates"]
    scores = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = load(rows)
        old = previous["treebanks"][name]
        full = lexical.surface(panel, gates)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        screened = lexical.surface(panel, gates, excluded)
        for actual, ref in ((full, old["all"]), (screened, old["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "lexical control changed")
        raw = lexical.raw_f1(load(rows, raw=True), gates)
        check(raw["earlier"] == old["raw"]["candidate"], "earlier raw control changed")
        scores["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=screened, raw=raw,
                                         released_two_stage=old["all"]["baseline_correct"],
                                         released_two_stage_screened=old["screened"]["baseline_correct"])
        print(name, full["baseline_correct"], full["candidate_correct"], raw["candidate"]["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    scores["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        panel = [row for i, row in enumerate(rows)
                 if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        scores["al_ansari"][genre] = lexical.surface(load(panel, raw=True), gates, normalizer=conjunction)
    rows, provenance = names.modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    scores["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=lexical.surface(load(rows), gates, excluded))
    scores["both_treebanks_improved"] = all(
        p["all"]["candidate_correct"] > p["released_two_stage"]
        and p["screened"]["candidate_correct"] > p["released_two_stage_screened"]
        for p in scores["treebanks"].values())
    SCORES.write_text(json.dumps(scores, indent=2) + "\n")
    print("simultaneous supplied-token gain over two-stage selector", scores["both_treebanks_improved"],
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    load, previous, pins, training = prepare()
    if args.evaluate_seal:
        evaluate(load, previous, pins, args.evaluate_seal, args.audit_archive)
    else:
        calibrate(load, pins, training)


if __name__ == "__main__":
    main()
