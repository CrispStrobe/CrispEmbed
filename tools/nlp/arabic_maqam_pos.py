"""Fit the native POS alternative selector on manually tagged MAQAM words."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_context_prior as context
import arabic_dual_pos as dual
import arabic_lexical_pos as lexical
import arabic_pos_evidence as evidence
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos, screened
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from eval_spans import Sentence
from maqam_pos_rows import MAQAM_SHA, RESERVED
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


SEALED = Path("ar.maqam-pos-fit.json")
SCORES = Path("ar.maqam-pos-scores.json")
ARMS = ("logits", "components")
CUTS = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
PROTECTED = ("PROPN", "X", "PUNCT", "SYM")
FIT_LIMIT = 1400


def load_source(rows_path, receipt_path):
    receipt = read(receipt_path)
    check(receipt["inputs"]["maqam_sha256"] == MAQAM_SHA and digest(rows_path) == receipt["output"],
          "MAQAM intake receipt mismatch")
    groups = {name: [] for name in ("training", "development", "evaluation")}
    with rows_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            surah, verse = row["surah"], row["verse"]
            if row["partition"] != "evaluation":
                check(surah not in RESERVED and surah % 5 != 0, "reserved MAQAM surah entered fitting")
            forms = row["forms"]
            tags = row["tags"]
            check(len(forms) == len(tags) and all(t in POS or t is None for t in tags), "invalid MAQAM row")
            groups[row["partition"]].append(Sentence(forms, tags, None, None, f"{surah}.{verse}"))
    return groups


def limited(rows, maximum):
    def key(row):
        return hashlib.sha256((row.work + "\0" + " ".join(map(normalize, row.forms))).encode()).digest()

    return sorted(rows, key=key)[:maximum]


def load(base, rows, *, raw=False):
    prior = base(rows, {}, raw)["context"]
    panel = prior.native.residual
    tokens = panel.tokens
    eligible = ((prior.first == prior.base)[tokens] &
                ~np.isin(prior.base[tokens], PROTECTED) &
                ~np.isin(panel.columns[panel.alternatives], PROTECTED))
    return prior, replace(panel, tokens=tokens[eligible], alternatives=panel.alternatives[eligible],
                          features={key: matrix[eligible] for key, matrix in panel.features.items()})


def candidate(loaded, fit):
    prior, panel = loaded
    gate = fit["gate"]
    if gate is None:
        return prior
    name = gate["arm"]
    tags = evidence.select(panel, name, fit["arms"][name], gate["cutoff"])
    return replace(prior, target=tags, family=np.where(tags != prior.base, "maqam", ""),
                   reliability=np.ones(len(tags)), votes=np.ones(len(tags), dtype=int))


def calibrate(base, panels, pins):
    holdout = panels["development"] + panels["evaluation"]
    dropped, overlap = screened(panels["training"], holdout)
    train = limited([row for i, row in enumerate(panels["training"]) if i not in dropped], FIT_LIMIT)
    _, supervised = load(base, train)
    fitted = {name: evidence.fit([supervised], name) for name in ARMS}
    print("MAQAM fit", len(train), {name: arm["proposals"] for name, arm in fitted.items()}, flush=True)
    groups, literary = dual.lit_panels()
    groups["modern-iahlt-replay"] = dual.modern_panel()
    dev_drop, dev_overlap = screened(panels["development"], train, include_pos=True)
    groups["maqam-development"] = [row for i, row in enumerate(panels["development"]) if i not in dev_drop]
    configs = [(arm, threshold) for arm in ARMS for threshold in CUTS]
    curves = {}
    for name, rows in groups.items():
        prior, panel = load(base, limited(rows, lexical.GATE_LIMIT))
        y = panel.gold
        valid = np.isin(y, POS)
        curves[name] = []
        for arm, cutoff in configs:
            tags = evidence.select(panel, arm, fitted[arm], cutoff)
            changed = (tags != prior.first) & valid
            fixed = int(np.count_nonzero(changed & (tags == y) & (prior.base != y)))
            broken = int(np.count_nonzero(changed & (prior.base == y)))
            curves[name].append(dict(arm=arm, cutoff=cutoff, fixed=fixed, broken=broken, gain=fixed-broken))
    good = [i for i in range(len(configs)) if curves["maqam-development"][i]["gain"] > 0
            and all(records[i]["gain"] >= 0 for records in curves.values())]
    optimum = max(good, key=lambda i: (sum(c[i]["gain"] for c in curves.values()),
                                      -sum(c[i]["broken"] for c in curves.values()), configs[i][1]),
                  default=None)
    gate = None if optimum is None else dict(zip(("arm", "cutoff"), configs[optimum], strict=True))
    fit = dict(inputs=pins, training_verses=len(train), training_overlap=overlap,
               calibration_overlap=dict(maqam=dev_overlap, literary=literary),
               arms=fitted, curves=curves, gate=gate)
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gate, flush=True)


def evaluate(base, panels, previous, pins, seal, archive):
    check(digest(SEALED) == seal, "MAQAM fit changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "MAQAM fit inputs changed")
    gates = {"maqam": dict(floor=1, votes=1)}

    def capture(rows, *, raw=False):
        return candidate(load(base, rows, raw=raw), fit)

    scores = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    source = panels["training"] + panels["development"]
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = capture(rows)
        full = lexical.surface(panel, gates)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        blind = lexical.surface(panel, gates, excluded)
        maqam_excluded, maqam_overlap = screened(rows, source)
        further = lexical.surface(panel, gates, excluded | maqam_excluded)
        raw = lexical.raw_f1(capture(rows, raw=True), gates)
        old = previous["treebanks"][name]
        for tested, ref in ((full, old["all"]), (blind, old["screened"])):
            check((tested["baseline_correct"], tested["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "lexical control changed")
        check(raw["earlier"] == old["raw"]["candidate"], "earlier raw control changed")
        scores["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=blind, raw=raw,
                                         maqam_overlap=maqam_overlap, maqam_screened=further,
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
        scores["al_ansari"][genre] = lexical.surface(capture(panel, raw=True), gates, normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    scores["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=lexical.surface(capture(rows), gates, excluded))
    rows = [row for row in panels["evaluation"] if int(row.work.split(".")[0]) in RESERVED]
    excluded, overlap = screened(rows, source, include_pos=True)
    scores["maqam_held"] = dict(overlap=overlap, screened=lexical.surface(capture(rows), gates, excluded))
    scores["both_treebanks_improved"] = all(
        p["all"]["candidate_correct"] > p["released_two_stage"]
        and p["screened"]["candidate_correct"] > p["released_two_stage_screened"]
        for p in scores["treebanks"].values())
    SCORES.write_text(json.dumps(scores, indent=2) + "\n")
    print("simultaneous supplied-token gain over two-stage selector", scores["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    panels = load_source(args.rows, args.receipt)
    base, previous, pins = context.initialize()
    pins.update(maqam_rows=digest(args.rows), maqam_intake=digest(args.receipt), scorer=digest(Path(__file__)))
    if args.evaluate_seal:
        evaluate(base, panels, previous, pins, args.evaluate_seal, args.audit_archive)
    else:
        calibrate(base, panels, pins)


if __name__ == "__main__":
    main()
