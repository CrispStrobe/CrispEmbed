"""Use neighboring Arabic words to repair POS after the sealed lexical selector."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import arabic_dual_pos as dual
import arabic_lexical_pos as lexical
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


SEALED = Path("ar.context-prior-fit.json")
EVIDENCE = Path("ar.context-prior-evidence.json")
SCORES = Path("ar.context-prior-scores.json")
PREVIOUS = "47c7d4a32c3565026f83505dbe7a65e64a5306d4d4fcf37ac93a270bbd31533f"
MINIMUM = 8
CONFIGURATIONS = {
    "context": [(floor, votes) for floor in (0.90, 0.95, 0.98, 1.0) for votes in (0, 1, 2)],
    "strict": [(1.0, votes) for votes in (1, 2, 3)],
}
POSSIBLE = set(POS) - set(dual.PROTECTED)


@lru_cache(maxsize=131072)
def word(form):
    signature = lexical.key(form)
    if signature and signature[0] == "lexical":
        return signature[1]
    return None


def contexts(forms):
    words = [word(form) for form in forms]
    for i, current in enumerate(words):
        if not current:
            yield ()
        else:
            left = words[i - 1] if i else None
            right = words[i + 1] if i + 1 < len(words) else None
            yield tuple((side, near, current) for side, near in (("left", left), ("right", right)) if near)


def learn(modern):
    reserved = {tuple(map(normalize, row.forms)) for row in modern}
    counts = {reg: defaultdict(Counter) for reg in ("modern", "literary")}
    skipped = 0
    with splitters.TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train":
                continue
            if tuple(map(normalize, forms)) in reserved:
                skipped += 1
                continue
            register = "modern" if work == "iahlt-ar" else "literary"
            for candidates, tag in zip(contexts(forms), tags, strict=True):
                if tag in POS:
                    for context in candidates:
                        counts[register][context][tag] += 1
    fitted = {}
    for context in counts["modern"].keys() & counts["literary"].keys():
        categories = [group[context] for group in counts.values()]
        if any(sum(tags.values()) < MINIMUM for tags in categories):
            continue
        ranked = [tags.most_common(2) for tags in categories]
        one, two = (tags[0][0] for tags in ranked)
        if one != two or one not in POSSIBLE or any(len(tags) > 1 and tags[0][1] == tags[1][1] for tags in ranked):
            continue
        rate = min(tags[one] / sum(tags.values()) for tags in categories)
        if rate >= CONFIGURATIONS["context"][0][0]:
            fitted[context] = (one, rate)
    payload = [[*context, tag, rate] for context, (tag, rate) in sorted(fitted.items())]
    EVIDENCE.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("neighbor evidence", len(fitted), flush=True)
    return fitted, dict(entries=len(fitted), omitted_calibration_rows=skipped,
                        observed_contexts={name: len(group) for name, group in counts.items()})


def initialize():
    models, columns, control, coefficients, cutoff, _, pins = lexical.input_pins()
    check(digest(lexical.SEALED) == PREVIOUS, "wrong lexical stage fit")
    fit = read(lexical.SEALED)
    check(fit["inputs"]["native"]["model_sha256"] == pins["native"]["model_sha256"]
          and fit["inputs"]["native"]["corpus"] == pins["native"]["corpus"]
          and fit["inputs"]["scorer"] == pins["scorer"]
          and fit["inputs"]["baseline_fit"] == pins["baseline_fit"]
          and fit["lexical_evidence"] == digest(lexical.LEXICON), "wrong lexical stage inputs")
    previous = read(lexical.SCORES)
    check(previous["seal"] == PREVIOUS, "wrong lexical stage scores")
    base_evidence = {(family, form): (tag, rate) for family, form, tag, rate in read(lexical.LEXICON)}
    pins.update(lexical_fit=PREVIOUS, lexical_scores=digest(lexical.SCORES),
                lexical_evidence=digest(lexical.LEXICON), context_scorer=digest(Path(__file__)))

    def load(rows, fitted, raw=False):
        result = lexical.capture(rows, models, columns, control, coefficients, cutoff, base_evidence, raw=raw)
        native = result.native
        baseline = lexical.apply(result, fit["fits"])
        outputs = (native.split.tags["ordinary"], native.split.tags["affix"], native.residual.native["cautious"],
                   native.residual.native["strict"], native.residual.native["contextual"])
        if raw:
            forms = []
            for row, spans in zip(native.rows, native.split.positions, strict=True):
                encoded = row.text.encode()
                forms.append([encoded[a:b].decode("utf-8") for a, b in spans])
        else:
            forms = [row.forms for row in native.rows]
        proposals, probabilities = [], []
        for words in forms:
            for signatures in contexts(words):
                available = [fitted[sig] for sig in signatures if sig in fitted]
                labels = {tag for tag, _ in available}
                proposals.append(available[0][0] if len(labels) == 1 else "")
                probabilities.append(max(rate for _, rate in available) if len(labels) == 1 else 0)
        check(len(proposals) == len(baseline), "context changed native boundaries")
        candidates = {"context": np.asarray(proposals), "strict": native.residual.native["strict"]}
        scores = {"context": np.asarray(probabilities), "strict": np.ones(len(baseline))}
        panels = {
            family: lexical.Panel(native, baseline, result.first, tags,
                                  np.where(np.isin(tags, list(POSSIBLE)), family, ""),
                                  scores[family], np.count_nonzero([pred == tags for pred in outputs], axis=0))
            for family, tags in candidates.items()
        }
        return panels

    return load, previous, pins


def choose(load, pins):
    modern = dual.modern_panel()
    fitted, coverage = learn(modern)
    groups, screens = dual.lit_panels()
    groups["modern-iahlt-replay"] = modern
    groups = {
        name: [row for _, row in sorted(enumerate(rows), key=lambda item: hashlib.sha256(
            f"ar-pos-neighbors:{name}:{item[0]}".encode()
        ).digest())[:lexical.GATE_LIMIT]]
        for name, rows in groups.items()
    }
    panels = {name: load(rows, fitted) for name, rows in groups.items()}
    curves, gates = {}, {}
    decisions = {name: panels[name]["context"].base for name in panels}
    for family, configs in CONFIGURATIONS.items():
        by_work = {}
        for name, family_panels in panels.items():
            panel = family_panels[family]
            truth = panel.native.split.gold
            eligible = np.isin(truth, POS)
            before = decisions[name]
            changes = []
            for floor, votes in configs:
                adopt = lexical.proposals(panel, family, floor, votes) & (before == panel.base) & eligible
                fixes = int(np.count_nonzero(adopt & (truth == panel.target)))
                losses = int(np.count_nonzero(adopt & (truth == before)))
                changes.append(dict(floor=floor, votes=votes, fixed=fixes, broken=losses,
                                    changed=int(adopt.sum()), gain=fixes-losses))
            by_work[name] = changes
        curves[family] = by_work
        trials = zip(*by_work.values(), strict=True)
        allowed = [trial for trial in trials if min(row["gain"] for row in trial) >= 0
                   and sum(row["gain"] for row in trial) > 0]
        if allowed:
            best = max(allowed, key=lambda a: (min(x["gain"] for x in a), sum(x["gain"] for x in a),
                                               -sum(x["broken"] for x in a), a[0]["floor"], a[0]["votes"]))[0]
            spec = dict(floor=best["floor"], votes=best["votes"])
            gates[family] = spec
            for name in decisions:
                panel = panels[name][family]
                before = decisions[name]
                adopt = lexical.proposals(panel, family, **spec) & (before == panel.base)
                decisions[name] = np.where(adopt, panel.target, before)
        else:
            gates[family] = None
    fit = dict(inputs=pins, evidence=digest(EVIDENCE), coverage=coverage, calibration_screens=screens,
               gates=gates, curves=curves)
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), gates, flush=True)


def apply(panels, gates):
    final = panels["context"].base.copy()
    for family in CONFIGURATIONS:
        spec = gates[family]
        if spec is not None:
            panel = panels[family]
            adopt = lexical.proposals(panel, family, **spec) & (final == panel.base)
            final[adopt] = panel.target[adopt]
    return final


def measure(panels, gates, exclude=(), *, normalizer=str):
    panel = panels["context"]
    native = panel.native
    guesses = apply(panels, gates)
    def split(array):
        return splitters.split(array, native.split.positions)

    labels = [[tag if tag in POS or tag == "CONJ" else None for tag in row] for row in split(native.split.gold)]
    keep = [i for i in range(len(labels)) if i not in exclude]
    pred = [[normalizer(tag) for tag in row] for row in split(guesses)]
    base = [[normalizer(tag) for tag in row] for row in split(panel.base)]
    gold = [labels[i] for i in keep]
    return compare(gold, [base[i] for i in keep], [pred[i] for i in keep])


def raw_scores(panels, gates):
    final = apply(panels, gates)
    totals = Counter()
    native = panels["context"].native
    for row, spans, tags in zip(native.rows, native.split.positions, splitters.split(final, native.split.positions),
                               strict=True):
        refs = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is not None}
        masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
        pred = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                if not any(start <= a < b <= end for start, end in masked)}
        totals.update(correct=len(pred & refs), gold=len(refs), predicted=len(pred))
    return dict(totals, f1=2 * totals["correct"] / (totals["gold"] + totals["predicted"]))


def evaluate(load, previous, pins, expected, archive):
    check(digest(SEALED) == expected, "context fit changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == pins and fit["evidence"] == digest(EVIDENCE), "context fit inputs changed")
    fitted = {(side, near, current): (tag, rate) for side, near, current, tag, rate in read(EVIDENCE)}
    gates = fit["gates"]
    scores = dict(seal=expected, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = load(rows, fitted)
        before = previous["treebanks"][name]
        full = measure(panel, gates)
        exclude, coverage = splitters.screen(rows, {"train", "dev"})
        screened = measure(panel, gates, exclude)
        for actual, ref in ((full, before["all"]), (screened, before["screened"])):
            check((actual["baseline_correct"], actual["tokens"]) == (ref["candidate_correct"], ref["tokens"]),
                  "lexical control changed")
        raw = raw_scores(load(rows, fitted, raw=True), gates)
        check(raw["gold"] == before["raw"]["candidate"]["gold"]
              and raw["predicted"] == before["raw"]["candidate"]["predicted"], "raw boundaries changed")
        scores["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=screened, raw=raw,
                                         released_two_stage=before["all"]["baseline_correct"],
                                         released_two_stage_screened=before["screened"]["baseline_correct"])
        print(name, full["baseline_correct"], full["candidate_correct"], raw["f1"], flush=True)
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, counts = splitters.screen(rows, {"train", "dev"})
    scores["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=counts)
    for genre in ("classical", "modern"):
        panel = [row for i, row in enumerate(rows)
                 if i not in excluded and (row.work.startswith("CB-") == (genre == "classical"))]
        scores["al_ansari"][genre] = measure(load(panel, fitted, raw=True), gates, normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    scores["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=measure(load(rows, fitted), gates, excluded))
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
    load, previous, pins = initialize()
    if args.evaluate_seal:
        evaluate(load, previous, pins, args.evaluate_seal, args.audit_archive)
    else:
        choose(load, pins)


if __name__ == "__main__":
    main()
