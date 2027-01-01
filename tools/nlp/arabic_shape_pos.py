"""Fit Arabic punctuation, symbol, and number-format repairs on permitted replay."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

import arabic_chainbank_pos as chainbank
import arabic_context_prior as context
import arabic_contrast_pos as previous
import arabic_dual_pos as dual
import arabic_natural_pos as natural
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, inputs, normalize


ROOT = V3.parent
PRIOR = ROOT / "arabic-natural-pos" / "fit.json"
PRIOR_SHA = "7ad2bd1401410fdf95a97313403af89155c0532d8d13cf00bdc622c635875dd0"
SEALED = Path("ar.shape-pos-fit.json")
SCORES = Path("ar.shape-pos-scores.json")
FAMILIES = {"punctuation": "PUNCT", "symbol": "SYM", "number": "NUM"}
FLOORS = (0.90, 0.95, 0.98, 1.0)
VOTES = (0, 1, 2)
NUMBERS = {
    "range": re.compile(r"\d+[–—−-]\d+"),
    "clock": re.compile(r"\d{1,2}:\d{2}(?::\d{2})?"),
    "slash": re.compile(r"\d+/\d+(?:/\d+)?"),
    "percent": re.compile(r"\d+(?:[.,٫]\d+)?[%٪]"),
    "signed": re.compile(r"[+−-]\d+(?:[.,٫]\d+)?"),
}


def shape(word):
    word = unicodedata.normalize("NFC", word)
    if not word:
        return None
    category = tuple(unicodedata.category(ch) for ch in word)
    if all(code[0] == "P" for code in category):
        return "punctuation", word, "+".join(category)
    if all(code[0] == "S" for code in category):
        return "symbol", word, "+".join(category)
    for kind, grammar in NUMBERS.items():
        if grammar.fullmatch(word):
            return "number", "", kind
    return None


def counts(reserved):
    blocked = {tuple(map(normalize, row.forms)) for row in reserved}
    sizes = Counter()
    tallies = defaultdict(lambda: {"modern": Counter(), "literary": Counter()})
    for line in splitters.TRAINING.open(encoding="utf-8"):
        part, work, forms, _, _, tags, *_ = json.loads(line)
        if part != "train" or tuple(map(normalize, forms)) in blocked:
            continue
        register = "modern" if work == "iahlt-ar" else "literary"
        for word, tag in zip(forms, tags, strict=True):
            signature = shape(word)
            if signature is None or tag not in POS:
                continue
            family, exact, kind = signature
            tallies[family, "", kind][register][tag] += 1
            if exact:
                tallies[signature][register][tag] += 1
            sizes[register, family] += 1
    fitted = []
    for (family, exact, kind), records in sorted(tallies.items()):
        group = [records["modern"], records["literary"]]
        total = min(sum(record.values()) for record in group)
        if total < (8 if exact or family == "number" else 24):
            continue
        target = FAMILIES[family]
        reliability = min(record[target] / sum(record.values()) for record in group)
        fitted.append([family, exact, kind, reliability])
    return fitted, {f"{register}:{family}": n for (register, family), n in sorted(sizes.items())}


def proposals(view, index):
    reliability, kinds = [], []
    for word in view.words:
        signature = shape(word)
        if signature is None:
            reliability.append(0)
            kinds.append("")
            continue
        family, _, category = signature
        # If an exact spelling has enough examples, its own evidence takes precedence.
        reliability.append(index.get(signature, index.get((family, "", category), 0)))
        kinds.append(family)
    labels = np.asarray([FAMILIES.get(family, "") for family in kinds])
    votes = np.count_nonzero(view.voters == labels, axis=0)
    return replace(view.panel, target=labels, family=np.asarray(kinds), reliability=np.asarray(reliability), votes=votes)


def mask(panel, family, floor, votes):
    return ((panel.family == family) & (panel.reliability >= floor) & (panel.votes >= votes)
            & (panel.base == panel.first) & (panel.target != panel.base) & (panel.base != "PROPN"))


def train(load, pins, reviewed):
    folds, screening = dual.lit_panels()
    folds["modern-replay"] = dual.modern_panel()
    folds["tatoeba-reviewed"] = reviewed["dev"]
    table, coverage = counts(folds["modern-replay"])
    index = {(a, b, c): value for a, b, c, value in table}
    trials = {family: {} for family in FAMILIES}
    for name, rows in folds.items():
        ordered = sorted(rows, key=lambda row: hashlib.sha256(" ".join(row.forms).encode()).digest())
        panel = proposals(load(ordered[:900]), index)
        truth = panel.native.split.gold
        for family in FAMILIES:
            trial = []
            for floor in FLOORS:
                for votes in VOTES:
                    used = mask(panel, family, floor, votes) & np.isin(truth, POS)
                    fixed = int(np.count_nonzero(used & (panel.target == truth)))
                    broken = int(np.count_nonzero(used & (panel.base == truth)))
                    trial.append(dict(floor=floor, votes=votes, fixed=fixed, broken=broken, gain=fixed-broken))
            trials[family][name] = trial
        print("calibrated", name, flush=True)
    gates = {}
    for family, curves in trials.items():
        valid = [trial for trial in zip(*curves.values(), strict=True)
                 if min(row["gain"] for row in trial) >= 0 and sum(row["gain"] for row in trial) > 0]
        best = max(valid, key=lambda trial: (sum(row["gain"] for row in trial),
                                            -sum(row["broken"] for row in trial), trial[0]["floor"], trial[0]["votes"]),
                   default=None)
        gates[family] = {key: best[0][key] for key in ("floor", "votes")} if best else None
    SEALED.write_text(json.dumps(dict(inputs=pins, evidence=table, coverage=coverage, screens=screening,
                                     curves=trials, gates=gates), ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def evaluate(load, pins, seal, archive):
    check(digest(SEALED) == seal, "shape fit changed before evaluation")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "shape inputs changed")
    table = {(a, b, c): rate for a, b, c, rate in fit["evidence"]}
    prior = read(PRIOR.with_name("scores.json"))
    check(prior["seal"] == PRIOR_SHA, "wrong incumbent scores")

    def apply(rows, *, raw=False):
        panel = proposals(load(rows, raw=raw), table)
        result = panel.base.copy()
        for family, gate in fit["gates"].items():
            if gate is not None:
                used = mask(panel, family, **gate)
                result[used] = panel.target[used]
        return replace(panel, target=result)

    report = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        sample = apply(rows)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        full = previous.surface(sample)
        screened = previous.surface(sample, excluded)
        raw = previous.raw_f1(apply(rows, raw=True))
        old = prior["treebanks"][name]
        for actual, ref in ((full, old["all"]), (screened, old["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "incumbent supplied tokens changed")
        check(raw["earlier"] == old["raw"]["candidate"], "incumbent raw counts changed")
        report["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=screened, raw=raw)
        print(name, full["baseline_correct"], full["candidate_correct"], raw["candidate"]["f1"], flush=True)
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
    check(digest(PRIOR) == PRIOR_SHA, "wrong natural POS fit")
    earlier = read(PRIOR)
    check(earlier["inputs"]["scorer"] == digest(Path(natural.__file__)), "wrong natural POS evaluator")
    base, _, pins = context.initialize()
    columns = splitters.vocabulary()
    heads = chainbank.load()
    inflected, _ = natural.generated(heads)
    groups, _ = natural.reviewed()
    old_gate = read(natural.INCUMBENT)["gates"]["lexicon"]
    pins.update(natural_fit=PRIOR_SHA, natural_scores=digest(PRIOR.with_name("scores.json")),
                scorer=digest(Path(__file__)))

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
        evaluate(load, pins, args.evaluate_seal, args.audit_archive)
    else:
        train(load, pins, groups)


if __name__ == "__main__":
    main()
