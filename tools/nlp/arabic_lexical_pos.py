"""Learn selective Arabic lexical and decimal POS repairs from permitted replay."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

import arabic_dual_pos as dual
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from augment_ar import plain
from cheikho_clitic_projection import conjunction
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "docs/validation/nlp/arabic-dual-pos/fit.json"
PRIOR_SCORES = ROOT / "docs/validation/nlp/arabic-dual-pos/scores.json"
SEALED = Path("ar.lexical-pos-fit.json")
LEXICON = Path("ar.lexical-pos-evidence.json")
SCORES = Path("ar.lexical-pos-scores.json")
DECIMAL = re.compile(r"\d+(?:[.,٫٬]\d+)?")
ATOMIC = frozenset(("ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"))
FAMILIES = ("decimal", "lexical")
FLOORS = (0.90, 0.95, 0.98, 0.995, 1.0)
SUPPORT = {"decimal": (0, 1), "lexical": (1, 2)}
MINIMUM = {"decimal": 8, "lexical": 20}
GATE_LIMIT = 800


@dataclass
class Panel:
    native: dual.Panel
    base: np.ndarray
    first: np.ndarray
    target: np.ndarray
    family: np.ndarray
    reliability: np.ndarray
    votes: np.ndarray


def input_pins():
    models, columns, control, coefficients, snapshot = dual.prepare()
    prior = read(PRIOR)
    check(snapshot["archived_weights_reproduced"] and snapshot["model_sha256"] == prior["inputs"]["model_sha256"]
          and snapshot["split_control"] == prior["inputs"]["split_control"]
          and snapshot["corpus"] == prior["inputs"]["corpus"], "frozen two-stage selector inputs changed")
    scores = read(PRIOR_SCORES)
    check(scores["seal"] == digest(PRIOR), "wrong two-stage benchmark")
    receipt = dict(native=snapshot, baseline_fit=digest(PRIOR), baseline_scores=digest(PRIOR_SCORES),
                   dual_evaluator=digest(Path(dual.__file__)), scorer=digest(Path(__file__)))
    return models, columns, control, coefficients, prior["cutoff"], scores, receipt


def key(form):
    if DECIMAL.fullmatch(form):
        return ("decimal", "integer" if form.isdecimal() else "separated")
    word = unicodedata.normalize("NFC", plain(form))
    if word and all(c.isalpha() and "ARABIC" in unicodedata.name(c, "") for c in word):
        return ("lexical", word)
    return None


def learn_counts(modern):
    reserved = {tuple(map(normalize, row.forms)) for row in modern}
    counts = defaultdict(lambda: {"modern": Counter(), "literary": Counter()})
    words, omitted = Counter(), 0
    with splitters.TRAINING.open(encoding="utf-8") as stream:
        for line in stream:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train":
                continue
            if tuple(map(normalize, forms)) in reserved:
                omitted += 1
                continue
            register = "modern" if work == "iahlt-ar" else "literary"
            for form, tag in zip(forms, tags, strict=True):
                if tag in POS and (signature := key(form)) is not None:
                    counts[signature][register][tag] += 1
                    words[register] += 1
    fitted, entries = {}, Counter()
    for signature, groups in counts.items():
        family, _ = signature
        allowed = {"NUM"} if family == "decimal" else ATOMIC
        if any(sum(tags.values()) < MINIMUM[family] for tags in groups.values()):
            continue
        ranked = [tags.most_common(2) for tags in groups.values()]
        if any(len(tags) > 1 and tags[0][1] == tags[1][1] for tags in ranked):
            continue
        one, two = (tags[0][0] for tags in ranked)
        if one != two or one not in allowed:
            continue
        fitted[signature] = (one, min(tags[one] / sum(tags.values()) for tags in groups.values()))
        entries[family] += 1
    payload = [[family, form, tag, rate] for (family, form), (tag, rate) in sorted(fitted.items())]
    LEXICON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return fitted, dict(eligible_train=words, omitted_calibration_rows=omitted, entries=entries)


def calibration_rows(rows, fitted):
    # Keep whole sentences and retain all candidates where the fold fits
    # comfortably. Stable hashing caps inference cost on long books.
    pool = []
    for i, row in enumerate(rows):
        if any(key(form) in fitted for form in row.forms):
            chosen = hashlib.sha256(f"ar-lexical-pos:{row.work}:{i}".encode()).digest()
            pool.append((chosen, i, row))
    return [row for _, _, row in sorted(pool)[:GATE_LIMIT]]


def capture(rows, models, columns, control, coefficients, dual_cutoff, fitted, *, raw=False):
    native = dual.capture(rows, models, columns, control, raw=raw)
    first = native.split.tags["released"]
    base = dual.selected(native, coefficients, dual_cutoff)
    if raw:
        forms = []
        for row, spans in zip(native.rows, native.split.positions, strict=True):
            encoded = row.text.encode()
            forms.extend(encoded[a:b].decode("utf-8") for a, b in spans)
    else:
        forms = [form for row in rows for form in row.forms]
    check(len(forms) == len(base), "lexical evidence changed native boundaries")
    targets, families, reliability = [], [], []
    for word in forms:
        signature = key(word)
        match = fitted.get(signature)
        targets.append(match[0] if match else "")
        families.append(signature[0] if match else "")
        reliability.append(match[1] if match else 0)
    targets = np.asarray(targets)
    votes = np.count_nonzero([value == targets for value in (
        native.split.tags["ordinary"], native.split.tags["affix"], native.residual.native["cautious"],
        native.residual.native["strict"], native.residual.native["contextual"],
    )], axis=0)
    return Panel(native, base, first, targets, np.asarray(families), np.asarray(reliability), votes)


def proposals(panel, family, floor, votes):
    # A whole decimal supplies independent evidence for changing an unknown tag.
    protected = ("PROPN", "PUNCT", "SYM") if family == "decimal" else dual.PROTECTED
    return (
        (panel.family == family) & (panel.reliability >= floor) & (panel.votes >= votes)
        & (panel.base == panel.first) & (panel.target != panel.base)
        & ~np.isin(panel.base, protected)
    )


def calibrate(models, columns, control, coefficients, dual_cutoff, receipt):
    modern = dual.modern_panel()
    fitted, coverage = learn_counts(modern)
    groups, screens = dual.lit_panels()
    groups["modern-iahlt-replay"] = modern
    groups = {name: calibration_rows(rows, fitted) for name, rows in groups.items()}
    curves = {name: {family: [] for family in FAMILIES} for name in groups}
    for name, rows in groups.items():
        panel = capture(rows, models, columns, control, coefficients, dual_cutoff, fitted)
        labels = panel.native.split.gold
        eligible = np.isin(labels, POS)
        for family in FAMILIES:
            for floor in FLOORS:
                for votes in SUPPORT[family]:
                    accepted = proposals(panel, family, floor, votes) & eligible
                    fixed = int(np.count_nonzero(accepted & (labels == panel.target)))
                    broken = int(np.count_nonzero(accepted & (labels == panel.base)))
                    curves[name][family].append(dict(floor=floor, votes=votes, fixed=fixed, broken=broken,
                                                     changes=int(accepted.sum()), net=fixed-broken))
        print("calibrated", name, int(eligible.sum()), flush=True)
    gates = {}
    for family in FAMILIES:
        trials = list(zip(*(by_family[family] for by_family in curves.values()), strict=True))
        valid = [trial for trial in trials if min(row["net"] for row in trial) >= 0
                 and sum(row["net"] for row in trial) > 0]
        if valid:
            best = max(valid, key=lambda a: (min(x["net"] for x in a), sum(x["net"] for x in a),
                                             -sum(x["broken"] for x in a), a[0]["floor"], a[0]["votes"]))[0]
            gates[family] = dict(floor=best["floor"], votes=best["votes"])
        else:
            gates[family] = None
    fit = dict(inputs=receipt, lexical_evidence=digest(LEXICON), coverage=coverage, calibration_screens=screens,
               fits=gates, curves=curves)
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def apply(panel, gates):
    final = panel.base.copy()
    for family, spec in gates.items():
        if spec is not None:
            use = proposals(panel, family, spec["floor"], spec["votes"])
            final[use] = panel.target[use]
    return final


def surface(panel, gates, excluded=(), *, normalizer=str):
    offsets = panel.native.split.positions
    labels = splitters.split(panel.native.split.gold, offsets)
    base = splitters.split(panel.base, offsets)
    changed = splitters.split(apply(panel, gates), offsets)
    keep = [i for i in range(len(labels)) if i not in excluded]
    gold = [[tag if tag in POS or tag == "CONJ" else None for tag in labels[i]] for i in keep]
    return compare(gold, [[normalizer(t) for t in base[i]] for i in keep],
                   [[normalizer(t) for t in changed[i]] for i in keep])


def raw_f1(panel, gates):
    report = {}
    for name, guesses in (("earlier", panel.base), ("candidate", apply(panel, gates))):
        counts = Counter()
        for row, spans, tags in zip(panel.native.rows, panel.native.split.positions,
                                   splitters.split(guesses, panel.native.split.positions), strict=True):
            refs = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            native = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                      if not any(start <= a < b <= end for start, end in masked)}
            counts.update(correct=len(native & refs), gold=len(refs), predicted=len(native))
        report[name] = dict(counts, f1=2 * counts["correct"] / (counts["gold"] + counts["predicted"]))
    return report


def evaluate(models, columns, control, coefficients, cutoff, old_scores, receipt, seal, archive):
    check(digest(SEALED) == seal, "lexical fit changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == receipt and fit["lexical_evidence"] == digest(LEXICON), "sealed inputs changed")
    gates = fit["fits"]
    fitted = {(family, word): (tag, rate) for family, word, tag, rate in read(LEXICON)}
    report = dict(seal=seal, treebanks={}, al_ansari={})

    def load(rows, *, raw=False):
        return capture(rows, models, columns, control, coefficients, cutoff, fitted, raw=raw)

    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = load(rows)
        full = surface(panel, gates)
        previous = old_scores["treebanks"][name]
        check(full["baseline_correct"] == previous["all"]["dual"]["candidate_correct"]
              and full["tokens"] == previous["all"]["dual"]["tokens"], "earlier benchmark changed")
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        screened = surface(panel, gates, excluded)
        raw = raw_f1(load(rows, raw=True), gates)
        check(raw["earlier"] == previous["raw"]["dual"], "earlier raw benchmark changed")
        report["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=screened, raw=raw)
        print(name, full["baseline_correct"], full["candidate_correct"], raw["candidate"]["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        panel = [row for i, row in enumerate(rows)
                 if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        report["al_ansari"][genre] = surface(load(panel, raw=True), gates, normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, coverage = splitters.screen(rows, {"train", "dev"})
    report["reviewed_iahlt"] = dict(coverage=provenance, overlap=coverage, screened=surface(load(rows), gates, excluded))
    report["both_treebanks_improved"] = all(
        p["all"]["delta_points"] > 0 and p["screened"]["delta_points"] > 0
        for p in report["treebanks"].values())
    SCORES.write_text(json.dumps(report, indent=2) + "\n")
    print("simultaneous supplied-token gain", report["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    models, columns, control, coefficients, cutoff, prior_scores, receipt = input_pins()
    if args.evaluate_seal:
        evaluate(models, columns, control, coefficients, cutoff, prior_scores, receipt,
                 args.evaluate_seal, args.audit_archive)
    else:
        calibrate(models, columns, control, coefficients, cutoff, receipt)


if __name__ == "__main__":
    main()
