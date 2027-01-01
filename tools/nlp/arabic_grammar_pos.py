"""Fit guarded Arabic noun and verb preferences after explicit grammatical cues."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_chainbank_pos as chainbank
import arabic_context_prior as context
import arabic_contrast_pos as previous
import arabic_dual_pos as dual
import arabic_natural_pos as natural
import arabic_shape_pos as shape
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


PRIOR = shape.ROOT / "arabic-shape-pos" / "fit.json"
PRIOR_SHA = "38aa789f4b45f8dc96c4bb807d7c0d7a49e5ee3681f3dd06e5a72540de2df562"
SEALED = Path("ar.grammar-pos-fit.json")
SCORES = Path("ar.grammar-pos-scores.json")
CUES = {
    "NOUN": frozenset("في على إلى عن لدى عند نحو تحت خلال دون أثناء قبل بعد بين ضمن".split()),
    "VERB": frozenset("لم لن قد سوف".split()),
}
PREVIOUS = {"NOUN": {"ADP"}, "VERB": {"PART", "AUX", "ADV"}}
CURRENT = {"NOUN": {"VERB"}, "VERB": {"NOUN", "ADJ"}}
CUE_TARGET = {word: label for label, words in CUES.items() for word in words}
TRIALS = [(floor, votes, lexicon) for floor in (0.85, 0.90, 0.95, 0.98)
          for votes in (0, 1, 2) for lexicon in (False, True)]


def cue(word, tag):
    target = CUE_TARGET.get(word)
    return target if target and tag in PREVIOUS[target] else ""


def evidence(reserved):
    excluded = {tuple(map(normalize, row.forms)) for row in reserved}
    counts = defaultdict(lambda: {"modern": Counter(), "literary": Counter()})
    with splitters.TRAINING.open(encoding="utf-8") as replay:
        for line in replay:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train" or tuple(map(normalize, forms)) in excluded:
                continue
            register = "modern" if work == "iahlt-ar" else "literary"
            for previous_word, previous_tag, tag in zip(forms[:-1], tags[:-1], tags[1:], strict=True):
                word = chainbank.bare(previous_word)
                if cue(word, previous_tag) and tag in POS:
                    counts[word][register][tag] += 1
    table = {}
    for word, registers in sorted(counts.items()):
        label = CUE_TARGET[word]
        competitors = CURRENT[label] | {label, "X"}
        totals = {name: sum(tags[tag] for tag in competitors) for name, tags in registers.items()}
        if min(totals.values()) < 8:
            continue
        table[word] = dict(target=label, counts={name: dict(tags) for name, tags in registers.items()},
                           floor=min(registers[name][label] / totals[name] for name in registers),
                           unconditional_floor=min(tags[label] / sum(tags.values()) for tags in registers.values()))
    return table


def candidates(view, table, heads, inflected):
    base = view.panel
    target = np.full(len(view.words), "", dtype="<U4")
    floor = np.zeros(len(view.words))
    supported = np.zeros(len(view.words), dtype=bool)
    columns = {label: i for i, label in enumerate(view.columns)}
    start = 0
    for spans in base.native.split.positions:
        stop = start + len(spans)
        for index in range(start + 1, stop):
            prev = view.words[index - 1]
            label = cue(prev, base.base[index - 1])
            row = table.get(prev)
            if (not label or row is None or base.base[index] not in CURRENT[label] | {"X"}
                    or columns[label] not in view.top[index]):
                continue
            target[index] = label
            floor[index] = row["floor"]
            word = view.words[index]
            supported[index] = label in heads.get(word, ()) or label in inflected.get(word, ())
        start = stop
    check(start == len(view.words), "native words and positions differ")
    votes = np.count_nonzero(view.voters == target, axis=0)
    return replace(base, target=target, reliability=floor, votes=votes), supported


def selected(panel, supported, label, floor, votes, lexicon):
    mask = ((panel.target == label) & (panel.reliability >= floor) & (panel.votes >= votes)
            & (panel.base == panel.first))
    mask &= (panel.base != "X") | (supported & (panel.votes >= 1))
    return mask & supported if lexicon else mask


def tally(panel, edits):
    gold = panel.native.split.gold
    edits = edits & np.isin(gold, POS)
    fixed = int(np.count_nonzero(edits & (panel.target == gold)))
    broken = int(np.count_nonzero(edits & (panel.base == gold)))
    return dict(fixed=fixed, broken=broken, gain=fixed-broken)


def train(load, pins, groups, heads, inflected):
    folds, screening = dual.lit_panels()
    folds["modern-replay"] = dual.modern_panel()
    folds["tatoeba-reviewed"] = groups["dev"]
    table = evidence(folds["modern-replay"])
    curves = {label: {} for label in CUES}
    coverage = {}
    for name, rows in folds.items():
        ordered = sorted(rows, key=lambda row: hashlib.sha256(" ".join(row.forms).encode()).digest())
        panel, supported = candidates(load(ordered[:900]), table, heads, inflected)
        coverage[name] = {label: tally(panel, panel.target == label) for label in CUES}
        for label in CUES:
            scores = []
            for floor, votes, lexical in TRIALS:
                gate = dict(floor=floor, votes=votes, lexicon=lexical)
                scores.append(gate | tally(panel, selected(panel, supported, label, **gate)))
            curves[label][name] = scores
        print("calibrated", name, flush=True)
    gates = {}
    for label, trial in curves.items():
        viable = [rows for rows in zip(*trial.values(), strict=True)
                  if min(row["gain"] for row in rows) >= 0 and sum(row["gain"] for row in rows) > 0]
        best = max(viable, key=lambda rows: (sum(row["gain"] for row in rows),
                                            -sum(row["broken"] for row in rows),
                                            rows[0]["floor"], rows[0]["votes"], rows[0]["lexicon"]), default=None)
        gates[label] = {key: best[0][key] for key in ("floor", "votes", "lexicon")} if best else None
    SEALED.write_text(json.dumps(dict(inputs=pins, evidence=table, screens=screening, coverage=coverage,
                                     curves=curves, gates=gates), ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def evaluate(load, pins, heads, inflected, seal, archive):
    check(digest(SEALED) == seal, "grammar fit changed before evaluation")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "grammar inputs changed")
    prior = read(PRIOR.with_name("scores.json"))
    check(prior["seal"] == PRIOR_SHA, "wrong incumbent scores")

    def apply(rows, *, raw=False):
        panel, supported = candidates(load(rows, raw=raw), fit["evidence"], heads, inflected)
        result = panel.base.copy()
        for label, gate in fit["gates"].items():
            if gate is not None:
                edits = selected(panel, supported, label, **gate)
                result[edits] = label
        return replace(panel, target=result)

    report = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [tag if tag in POS else None for tag in row.tags]
        full = apply(rows)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        complete, screened = previous.surface(full), previous.surface(full, excluded)
        raw = previous.raw_f1(apply(rows, raw=True))
        old = prior["treebanks"][name]
        for actual, ref in ((complete, old["all"]), (screened, old["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "incumbent supplied tokens changed")
        check(raw["earlier"] == old["raw"]["candidate"], "incumbent raw counts changed")
        report["treebanks"][name] = dict(pins=pin, overlap=coverage, all=complete, screened=screened, raw=raw)
        print(name, complete["baseline_correct"], complete["candidate_correct"], raw["candidate"]["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        panel = [row for i, row in enumerate(rows)
                 if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        report["al_ansari"][genre] = previous.surface(apply(panel, raw=True), normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    report["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=previous.surface(apply(rows), excluded))
    report["both_treebanks_improved"] = all(row[view]["delta_points"] > 0 for row in report["treebanks"].values()
                                            for view in ("all", "screened"))
    SCORES.write_text(json.dumps(report, indent=2) + "\n")
    print("simultaneous supplied-token gain", report["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    check(digest(PRIOR) == PRIOR_SHA, "wrong token shape fit")
    archived = read(PRIOR)
    check(archived["inputs"]["scorer"] == digest(Path(shape.__file__)), "wrong token shape evaluator")
    check(all(gate is None for gate in archived["gates"].values()), "token shape incumbent has active gates")
    check(digest(shape.PRIOR) == shape.PRIOR_SHA, "wrong natural POS fit")
    earlier = read(shape.PRIOR)
    check(earlier["inputs"]["scorer"] == digest(Path(natural.__file__)), "wrong natural POS evaluator")
    base, _, pins = context.initialize()
    columns = splitters.vocabulary()
    heads = chainbank.load()
    inflected, _ = natural.generated(heads)
    groups, _ = natural.reviewed()
    old_gate = read(natural.INCUMBENT)["gates"]["lexicon"]
    pins.update(shape_fit=PRIOR_SHA, shape_scores=digest(PRIOR.with_name("scores.json")), scorer=digest(Path(__file__)))

    def load(rows, *, raw=False):
        view = natural.capture(base, columns, rows, heads, old_gate, raw=raw)
        tags = view.panel.base.copy()
        for family, gate in earlier["gates"].items():
            if gate is not None:
                panel = (natural.contextual(view, earlier["training"]) if family == "context"
                         else natural.dictionary(view, inflected, "inflected"))
                used = natural.mask(panel, family, **gate)
                tags[used] = panel.target[used]
        return replace(view, panel=replace(view.panel, base=tags))

    if args.evaluate_seal:
        evaluate(load, pins, heads, inflected, args.evaluate_seal, args.audit_archive)
    else:
        train(load, pins, groups, heads, inflected)


if __name__ == "__main__":
    main()
