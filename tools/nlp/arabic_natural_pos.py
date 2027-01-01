"""Fit Arabic POS repairs from contextual review and generated ChainBank forms."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import arabic_chainbank_pos as chainbank
import arabic_context_prior as context
import arabic_contrast_pos as previous
import arabic_dual_pos as dual
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from eval_spans import Sentence
from hq_arabic import sentences
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


ROOT = V3.parent
REVIEW = ROOT / "arabic-tatoeba-review" / "review.json"
ANNOTATIONS = ROOT / "arabic-natural-pos" / "labels.json"
INCUMBENT = ROOT / "arabic-contrast-pos" / "fit.json"
INCUMBENT_SCORES = INCUMBENT.with_name("scores.json")
INCUMBENT_SHA = "3922925c95486704dfb8bc066b1aff1d570a97e15bbfac1860110bf48af0a0e5"
GENERATED_SHA = "f62134833d4f7638b5e6e453c88d8f73920613fab8c09c1bb86c6e9ed8ed90bd"
FORMS = Path("chainbank-forms.tsv")
SEALED = Path("ar.natural-pos-fit.json")
SCORES = Path("ar.natural-pos-scores.json")
FAMILY_CUTS = {
    "context": [(floor, votes) for floor in (0.55, 0.60, 0.70, 0.80) for votes in (0, 1)],
    "inflected": [(floor, votes) for floor in (0.5, 0.7, 0.85, 0.95) for votes in (1, 2, 3)],
}
ENDING = re.compile(r"_[0-9]+$")
OPEN = frozenset(("ADJ", "NOUN", "VERB"))
PAIR = ("NOUN", "VERB")


def reviewed():
    annotation = read(ANNOTATIONS)
    check(digest(REVIEW) == annotation["packet_sha256"], "review packet changed")
    partitions, coverage = {}, {}
    for name, entries in read(REVIEW)["panels"].items():
        scope = "train" if name.endswith("-train-review") else "dev"
        by_id = annotation["labels"][name]
        check(by_id.keys() == {row["id"] for row in entries}, "review IDs do not agree")
        rows, stats = [], Counter()
        for item in entries:
            tags = by_id[item["id"]]
            check(all(tag in (*PAIR, None) for tag in tags), "invalid review tag")
            declared = {(piece["start"], piece["end"]): tag
                        for piece, tag in zip(item["targets"], tags, strict=True) if tag is not None}
            found = set()
            for forms, positions in sentences(item["text"]):
                matches = [declared.get(span) for span in positions]
                found.update(span for span in positions if span in declared)
                if any(matches):
                    rows.append(Sentence(forms, matches, None, None, item["credit"]))
            stats.update(reviewed=len(declared), unaligned=len(declared.keys() - found))
            stats.update(declared[span] for span in found)
        partitions[scope], coverage[scope] = rows, dict(stats, retained_sentences=len(rows))
    check(set(partitions) == {"train", "dev"} and all(partitions.values()), "invalid review partitions")
    check({row.work for row in partitions["train"]}.isdisjoint(row.work for row in partitions["dev"]),
          "Tatoeba contributor crosses partitions")
    return partitions, coverage


def pointed_key(word):
    return unicodedata.normalize("NFC", ENDING.sub("", word.strip()))


def generated(headwords):
    check(digest(FORMS) == GENERATED_SHA, "use the pinned ChainBank generated forms")
    sources = defaultdict(set)
    with Path("ar.chainbank.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cls = {"noun": "NOUN", "adj": "ADJ", "adj_comp": "ADJ", "verb": "VERB"}.get(row["POS"])
            if row["DER_CLASS"] in ("n_prop", "(*)verb") or "hypothetical" in row["GLOSS"].casefold():
                cls = None
            sources[pointed_key(row["LEMMA_Ar"])].add(cls)
    forms = defaultdict(set)
    with FORMS.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            classes = sources[pointed_key(row["lemma"])]
            for item in (row["past"], row["present"], row["imperative"]):
                if item:
                    forms[chainbank.bare(item)].add("VERB" if classes == {"VERB"} else None)
            for item in row["plural"].split("|"):
                if item:
                    tag = next(iter(classes)) if len(classes) == 1 and classes <= {"NOUN", "ADJ"} else None
                    forms[chainbank.bare(item)].add(tag)
    accepted = {word: tags for word, tags in forms.items()
                if word not in headwords and len(tags) == 1 and tags <= OPEN}
    return accepted, dict(surface_keys=len(forms), new_singleton_keys=len(accepted))


@dataclass
class View:
    panel: object
    columns: np.ndarray
    scores: np.ndarray
    words: list
    top: np.ndarray
    voters: np.ndarray


def dictionary(view, table, family):
    base = view.panel
    tags = np.asarray([next(iter(items)) if len(items := table.get(word, ())) == 1 else ""
                       for word in view.words])
    index = {label: i for i, label in enumerate(view.columns)}
    targets = np.asarray([index.get(tag, 0) for tag in tags])
    gap = view.scores.max(axis=1) - view.scores[np.arange(len(tags)), targets]
    votes = np.count_nonzero(view.voters == tags, axis=0)
    eligible = (base.base == "X") & np.isin(tags, list(OPEN)) & np.any(view.top == targets[:, None], axis=1)
    return replace(base, target=tags, family=np.where(eligible, family, ""), reliability=np.exp(-gap), votes=votes)


def capture(load, columns, rows, heads, old_gate, *, raw=False):
    base = load(rows, {}, raw)["context"]
    scores, labels = previous.infer(splitters.MODELS["released"], base, columns, raw)
    check(np.array_equal(labels, base.first), "archived release changed")
    if raw:
        words = []
        for row, spans in zip(base.native.rows, base.native.split.positions, strict=True):
            encoded = row.text.encode()
            words.extend(chainbank.bare(encoded[a:b].decode()) for a, b in spans)
    else:
        words = [chainbank.bare(word) for row in base.native.rows for word in row.forms]
    top = np.argsort(-scores, axis=1, kind="stable")[:, 1:3]
    alternatives = np.asarray([base.native.split.tags["ordinary"], base.native.split.tags["affix"],
                               *[base.native.residual.native[name] for name in ("strict", "cautious", "contextual")]])
    view = View(base, columns, scores, words, top, alternatives)
    prior = dictionary(view, heads, "lexicon")
    edits = previous.proposals(prior, "lexicon", **old_gate)
    tags = np.where(edits, prior.target, base.base)
    return replace(view, panel=replace(base, base=tags))


def context_inputs(view):
    baseline = view.panel.base
    marks = view.panel.native.split.positions
    left = np.concatenate(([""], baseline[:-1]))
    right = np.concatenate((baseline[1:], [""]))
    ends = np.cumsum([len(row) for row in marks])
    left[np.r_[0, ends[:-1]]] = ""
    right[ends - 1] = ""
    present, verbal = (int(np.flatnonzero(view.columns == label)[0]) for label in PAIR)
    offset = np.clip(view.scores[:, verbal] - view.scores[:, present], -5, 5)
    features = np.column_stack((np.ones(len(offset)), left[:, None] == view.columns,
                                right[:, None] == view.columns))
    return offset, features, (present, verbal)


def learn(view):
    offset, features, _ = context_inputs(view)
    truth = view.panel.native.split.gold
    usable = np.isin(truth, PAIR) & np.isin(view.panel.base, PAIR)
    x, y, b = features[usable], truth[usable] == "VERB", offset[usable]
    check(y.sum() >= 10 and (~y).sum() >= 10, "too little contextual POS supervision")

    def objective(weights):
        prediction = b + x @ weights
        loss = np.logaddexp(0, prediction) - y * prediction
        regularizer = 0.1 * weights
        return float(loss.mean() + 0.5 * (weights @ regularizer)), x.T @ (expit(prediction)-y) / len(y) + regularizer

    fit = minimize(objective, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True)
    check(fit.success and np.isfinite(fit.x).all(), "context calibration failed")
    return dict(weights=fit.x.tolist(), trained=len(y), verbs=int(y.sum()), nouns=int((~y).sum()))


def contextual(view, fit):
    offset, features, (noun, verb) = context_inputs(view)
    value = offset + features @ fit["weights"]
    target = np.where(value > 0, "VERB", "NOUN")
    index = np.where(value > 0, verb, noun)
    eligible = np.isin(view.panel.base, PAIR) & np.any(view.top == index[:, None], axis=1)
    return replace(view.panel, target=target, family=np.where(eligible, "context", ""),
                   reliability=expit(np.abs(value)), votes=np.count_nonzero(view.voters == target, axis=0))


def mask(panel, family, floor, votes):
    protected = ("PROPN", "PUNCT", "SYM") if family == "inflected" else dual.PROTECTED
    return ((panel.family == family) & (panel.reliability >= floor) & (panel.votes >= votes)
            & (panel.base == panel.first) & (panel.target != panel.base) & ~np.isin(panel.base, protected))


def train(load, groups, inflected, inventory, pins):
    fitted = learn(load(groups["train"]))
    folds, screening = dual.lit_panels()
    folds["modern-replay"] = dual.modern_panel()
    folds["tatoeba-reviewed"] = groups["dev"]
    curves = {name: {} for name in FAMILY_CUTS}
    for name, rows in folds.items():
        ordered = sorted(rows, key=lambda row: hashlib.sha256(" ".join(row.forms).encode()).digest())
        view = load(ordered[:900])
        truth = view.panel.native.split.gold
        panels = {"context": contextual(view, fitted), "inflected": dictionary(view, inflected, "inflected")}
        for family, options in FAMILY_CUTS.items():
            trial = []
            panel = panels[family]
            for floor, votes in options:
                used = mask(panel, family, floor, votes) & np.isin(truth, POS)
                fixed = int(np.count_nonzero(used & (panel.target == truth)))
                broken = int(np.count_nonzero(used & (panel.base == truth)))
                trial.append(dict(floor=floor, votes=votes, fixed=fixed, broken=broken, gain=fixed-broken))
            curves[family][name] = trial
        print("calibrated", name, flush=True)
    gates = {}
    for family, curve in curves.items():
        valid = [trial for trial in zip(*curve.values(), strict=True)
                 if min(row["gain"] for row in trial) >= 0 and sum(row["gain"] for row in trial) > 0]
        best = max(valid, key=lambda trial: (sum(row["gain"] for row in trial),
                                            -sum(row["broken"] for row in trial), trial[0]["floor"], trial[0]["votes"]),
                   default=None)
        gates[family] = {key: best[0][key] for key in ("floor", "votes")} if best else None
    record = dict(inputs=pins, training=fitted, inventory=inventory, screens=screening, curves=curves, gates=gates)
    SEALED.write_text(json.dumps(record, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def evaluate(load, groups, inflected, pins, expected, archive):
    check(digest(SEALED) == expected, "natural POS fit changed")
    fitted = read(SEALED)
    check(pins == fitted["inputs"], "natural POS inputs changed after fitting")
    old = read(INCUMBENT_SCORES)
    check(old["seal"] == INCUMBENT_SHA, "wrong incumbent scores")

    def apply(rows, *, raw=False):
        view = load(rows, raw=raw)
        tags = view.panel.base.copy()
        for family, gate in fitted["gates"].items():
            if gate is not None:
                panel = (contextual(view, fitted["training"]) if family == "context"
                         else dictionary(view, inflected, "inflected"))
                used = mask(panel, family, **gate)
                tags[used] = panel.target[used]
        return replace(view.panel, target=tags)

    scores = dict(seal=expected, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = apply(rows)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        full = previous.surface(panel)
        blind = previous.surface(panel, excluded)
        review_overlap = overlaps((row.forms for row in rows),
                                  (json.dumps(["train", None, row.forms]) for group in groups.values() for row in group))
        clean = previous.surface(panel, excluded | review_overlap["sentence"] | review_overlap["phrase"])
        raw = previous.raw_f1(apply(rows, raw=True))
        for actual, ref in ((full, old["treebanks"][name]["all"]), (blind, old["treebanks"][name]["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "incumbent supplied-token scores changed")
        check(raw["earlier"] == old["treebanks"][name]["raw"]["candidate"], "incumbent raw scores changed")
        scores["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=blind, raw=raw,
                                         review_overlap={kind: len(ids) for kind, ids in review_overlap.items()},
                                         jointly_screened=clean)
        print(name, full["baseline_correct"], full["candidate_correct"], raw["candidate"]["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    scores["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        sample = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        scores["al_ansari"][genre] = previous.surface(apply(sample, raw=True), normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    scores["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=previous.surface(apply(rows), excluded))
    scores["both_treebanks_improved"] = all(row[view]["delta_points"] > 0 for row in scores["treebanks"].values()
                                            for view in ("all", "screened", "jointly_screened"))
    SCORES.write_text(json.dumps(scores, indent=2) + "\n")
    print("simultaneous supplied-token gain", scores["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    check(digest(INCUMBENT) == INCUMBENT_SHA, "wrong ChainBank fit")
    incumbent = read(INCUMBENT)
    check(incumbent["gates"]["contrast"] is None
          and incumbent["inputs"]["chainbank_reader"] == digest(Path(chainbank.__file__))
          and incumbent["inputs"]["scorer"] == digest(Path(previous.__file__)), "wrong ChainBank comparator")
    base, _, pins = context.initialize()
    columns = splitters.vocabulary()
    headwords = chainbank.load()
    inflected, size = generated(headwords)
    groups, review = reviewed()
    inventory = dict(forms=size, review=review)
    pins.update(incumbent=INCUMBENT_SHA, incumbent_scores=digest(INCUMBENT_SCORES), review=digest(REVIEW),
                annotation=digest(ANNOTATIONS), generated_forms=digest(FORMS), scorer=digest(Path(__file__)))

    def load(rows, *, raw=False):
        return capture(base, columns, rows, headwords, incumbent["gates"]["lexicon"], raw=raw)

    if args.evaluate_seal:
        evaluate(load, groups, inflected, pins, args.evaluate_seal, args.audit_archive)
    else:
        train(load, groups, inflected, inventory, pins)


if __name__ == "__main__":
    main()
