"""Compare restored POS precision after the archived Arabic lexical selector."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_context_prior as context
import arabic_dual_pos as dual
import arabic_lexical_pos as lexical
import arabic_pos_precision as precision
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs


SEALED = Path("ar.precision-compose-fit.json")
SCORES = Path("ar.precision-compose-scores.json")
PRIOR = precision.ROOT / "arabic-pos-precision" / "fit.json"
RECIPES = ("f16", "f32")
VOTES = (0, 1, 2, 3)


def models(rebuild):
    precision.pinned_inputs()
    prior = read(PRIOR)
    precision.WORK.mkdir(exist_ok=True)
    artifacts = {}
    for arm in precision.SPLITTERS:
        if rebuild:
            unquantized = precision.export(arm)
            control = precision.tensor_map(splitters.MODELS[arm])
            for recipe in RECIPES:
                precision.quantize(recipe, arm, unquantized, control)
        for recipe in RECIPES:
            path = precision.model_path(recipe, arm)
            key = recipe, arm
            artifacts[key] = digest(path)
            check(artifacts[key] == prior["artifacts"][recipe][arm]["sha256"], f"archive changed for {key}")
    return {f"{recipe}:{arm}": value for (recipe, arm), value in artifacts.items()}


def loader(load, columns, chooser):
    def run(rows, *, raw=False):
        baseline = load(rows, {}, raw)["context"]
        native_votes, proposed = [], []
        for recipe in RECIPES:
            weights = {name: precision.model_path(recipe, name) for name in precision.SPLITTERS}
            panel = splitters.load_panel(baseline.native.rows, columns, raw, models=weights)
            check(panel.positions == baseline.native.split.positions and np.array_equal(panel.gold, baseline.native.split.gold),
                  "precision changed token boundaries")
            output = splitters.outputs(panel, chooser)
            proposed.append(output["chooser"])
            native_votes.extend(panel.tags.values())
        f16, f32 = proposed
        eligible = (f16 == f32) & ~np.isin(f16, dual.PROTECTED)
        votes = np.count_nonzero([guess == f16 for guess in native_votes], axis=0)
        return replace(baseline, target=f16, family=np.where(eligible, "precision", ""),
                       reliability=np.ones(len(f16)), votes=votes)
    return run


def calibrate(load, pins):
    groups, screens = dual.lit_panels()
    groups["modern-iahlt-replay"] = dual.modern_panel()
    curves = {}
    for name, rows in groups.items():
        rows = sorted(rows, key=lambda row: hashlib.sha256(" ".join(row.forms).encode()).digest())
        panel = load(rows[:900])
        truth = panel.native.split.gold
        curves[name] = []
        for votes in VOTES:
            use = lexical.proposals(panel, "precision", 1, votes) & np.isin(truth, POS)
            fixed = int(np.count_nonzero(use & (truth == panel.target)))
            broken = int(np.count_nonzero(use & (truth == panel.base)))
            curves[name].append(dict(votes=votes, fixed=fixed, broken=broken, gain=fixed-broken))
        print("calibrated", name, curves[name], flush=True)
    eligible = [trial for trial in zip(*curves.values(), strict=True)
                if min(row["gain"] for row in trial) >= 0 and sum(row["gain"] for row in trial) > 0]
    best = max(eligible, key=lambda trial: (sum(x["gain"] for x in trial), -sum(x["broken"] for x in trial),
                                           trial[0]["votes"]), default=None)
    gates = {"precision": dict(floor=1, votes=best[0]["votes"]) if best else None}
    fixed = {"precision": dict(floor=1, votes=0)}
    SEALED.write_text(json.dumps(dict(inputs=pins, screens=screens, curves=curves, gates=gates, fixed=fixed),
                                 indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def evaluate(load, previous, pins, seal, archive):
    check(digest(SEALED) == seal, "precision fit changed before evaluation")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "precision inputs changed")
    variants = dict(calibrated=fit["gates"], fixed=fit["fixed"])
    report = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        supplied = load(rows)
        raw = load(rows, raw=True)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        tested = {}
        old = previous["treebanks"][name]
        for arm, gates in variants.items():
            full = lexical.surface(supplied, gates)
            screened = lexical.surface(supplied, gates, excluded)
            exact = lexical.raw_f1(raw, gates)
            for found, reference in ((full, old["all"]), (screened, old["screened"])):
                check((found["baseline_correct"], found["tokens"]) == (reference["candidate_correct"], reference["tokens"]),
                      "earlier lexical baseline changed")
            check(exact["earlier"] == old["raw"]["candidate"], "earlier raw control changed")
            tested[arm] = dict(all=full, screened=screened, raw=exact)
            print(name, arm, full["baseline_correct"], full["candidate_correct"], exact["candidate"]["f1"], flush=True)
        report["treebanks"][name] = dict(pins=pin, overlap=coverage, arms=tested)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        sample = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        panel = load(sample, raw=True)
        report["al_ansari"][genre] = {arm: lexical.surface(panel, gates, normalizer=conjunction)
                                      for arm, gates in variants.items()}
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    panel = load(rows)
    report["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened={arm: lexical.surface(panel, gates, excluded)
                                             for arm, gates in variants.items()})
    report["both_treebanks_improved"] = {arm: all(row["arms"][arm][view]["delta_points"] > 0
                                                  for row in report["treebanks"].values()
                                                  for view in ("all", "screened")) for arm in variants}
    print("simultaneous supplied-token gain", report["both_treebanks_improved"], flush=True)
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    base, previous, pins = context.initialize()
    chooser = read(dual.SPLIT_FIT)
    pins.update(precision_archive=digest(PRIOR), precision_models=models(not args.evaluate_seal),
                scorer=digest(Path(__file__)))
    load = loader(base, splitters.vocabulary(), chooser)
    if args.evaluate_seal:
        evaluate(load, previous, pins, args.evaluate_seal, args.audit_archive)
    else:
        calibrate(load, pins)


if __name__ == "__main__":
    main()
