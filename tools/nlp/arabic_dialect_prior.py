"""Fit selective open-class POS repairs corroborated by manually tagged QCRI dialect text."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

import arabic_context_prior as context
import arabic_dual_pos as dual
import arabic_lexical_pos as lexical
import arabic_split_choice as splitters
from arabic_morph_pos import EXPECTED
from arabic_name_candidates import modern_pos, screened
from arabic_passage_audit import SHA, SOURCE, source_rows
from cheikho_clitic_projection import conjunction
from eval_spans import Sentence
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize


REVISION = "1d5f52c76073599c172b747799eb8722a758c95d"
PINS = {
    "egy": "13977060df1266eb5084c724b0109ec946a12304d24bf18810bc2e662146dfd5",
    "glf": "a719b071806ae9398182817aef87abd240393fbc2f98b24361a94f219c3daa31",
    "lev": "dd6741ab80a605b290dd0c82c7b20670b4ecc8ae982d9762660266c7fd4c0036",
    "mgr": "86ca158dc5981a84d25078a2063e8e081ecca7d5437f49b63b4ebd531042476a",
}
BASE_URL = f"https://raw.githubusercontent.com/qcri/dialectal_arabic_resources/{REVISION}"
SEALED = Path("ar.dialect-prior-fit.json")
SCORES = Path("ar.dialect-prior-scores.json")
OPEN = frozenset(("ADJ", "ADV", "NOUN", "NUM", "VERB"))
TGT = {"V": "VERB", "ADJ": "ADJ", "ADV": "ADV", "NOUN": "NOUN", "NUM": "NUM"}
MORPH = frozenset(("DET", "CASE", "NSUFF"))
CUTS = (0.8, 0.9, 0.95, 0.98)
VOTES = (1, 2, 3)


def project(label):
    parts = [piece for piece in label.split("+") if piece not in MORPH]
    return TGT.get(parts[0]) if len(parts) == 1 else None


def signature(forms):
    return "\0".join(map(normalize, forms))


def qcri():
    train, dev, seen = [], [], set()
    skipped = Counter()
    for dialect, pin in PINS.items():
        file = Path(f"qcri-{dialect}.tsv")
        if not file.exists():
            urlretrieve(f"{BASE_URL}/seg_plus_pos_{dialect}.txt", file)
        check(digest(file) == pin, f"wrong QCRI source for {dialect}")
        forms, tags, totals = [], [], 0
        with file.open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                if record["POS"] != "EOS":
                    forms.append(record["Word"])
                    tags.append(project(record["POS"]))
                    continue
                totals += 1
                key = signature(forms)
                clean = 4 <= len(forms) <= 64 and all(
                    word and not any(ch.isspace() or ch == "\0" for ch in word) for word in forms
                )
                if clean and key not in seen:
                    bucket = dev if hashlib.sha256(key.encode()).digest()[0] < 51 else train
                    bucket.append(Sentence(forms, tags, None, None, dialect))
                    seen.add(key)
                else:
                    skipped[dialect] += 1
                forms, tags = [], []
        check(totals == 350 and not forms, f"unexpected QCRI sentence layout for {dialect}")
    check(train and dev, "empty QCRI split")
    return train, dev, dict(training=len(train), calibration=len(dev), skipped=dict(skipped))


def spelling(form):
    key = lexical.key(form)
    return key[1] if key is not None and key[0] == "lexical" else None


def fit_words(training, modern):
    dialects = defaultdict(Counter)
    for row in training:
        for word, tag in zip(row.forms, row.tags, strict=True):
            if (form := spelling(word)) is not None and tag is not None:
                dialects[form][tag, row.work] += 1
    replay = {register: defaultdict(Counter) for register in ("modern", "literary")}
    reserved = {signature(row.forms) for row in modern}
    with splitters.TRAINING.open(encoding="utf-8") as stream:
        for line in stream:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train" or signature(forms) in reserved:
                continue
            counts = replay["modern" if work == "iahlt-ar" else "literary"]
            for word, tag in zip(forms, tags, strict=True):
                if (form := spelling(word)) in dialects and tag in POS:
                    counts[form][tag] += 1
    words = {}
    for form, counts in dialects.items():
        qcri_tags = Counter()
        for (tag, _), n in counts.items():
            qcri_tags[tag] += n
        tag, hits = qcri_tags.most_common(1)[0]
        support = sum(1 for (candidate, _), n in counts.items() if candidate == tag and n > 0)
        if hits < 4 or support < 2:
            continue
        modern = replay["modern"][form]
        literary = replay["literary"][form]
        if any(group.total() < 8 for group in (modern, literary)):
            continue
        rate = min(group[tag] / group.total() for group in (modern, literary, qcri_tags))
        if rate >= CUTS[0]:
            words[form] = (tag, rate)
    return words


def capture(base, rows, words, *, raw=False):
    prior = base(rows, {}, raw)["context"]
    native = prior.native
    if raw:
        forms = []
        for row, spans in zip(native.rows, native.split.positions, strict=True):
            encoded = row.text.encode()
            forms.extend(encoded[a:b].decode() for a, b in spans)
    else:
        forms = [form for row in native.rows for form in row.forms]
    values = [words.get(spelling(form), ("", 0)) for form in forms]
    tags = np.asarray([tag for tag, _ in values])
    rates = np.asarray([rate for _, rate in values])
    old = prior.base
    votes = np.count_nonzero([
        tags == native.split.tags["ordinary"], tags == native.split.tags["affix"],
        tags == native.residual.native["cautious"], tags == native.residual.native["strict"],
        tags == native.residual.native["contextual"],
    ], axis=0)
    family = np.where(np.isin(old, list(OPEN)) & (tags != ""), "open", "")
    return lexical.Panel(native, old, prior.first, tags, family, rates, votes)


def calibrate(base, pins, training, dev, coverage):
    works, screen = dual.lit_panels()
    works["modern-replay"] = dual.modern_panel()
    words = fit_words(training, works["modern-replay"])
    exclude, overlap = screened(dev, training, include_pos=True)
    works["qcri"] = [row for i, row in enumerate(dev) if i not in exclude]
    curves = {}
    for name, rows in works.items():
        rows = sorted(rows, key=lambda row: hashlib.sha256(signature(row.forms).encode()).digest())
        panel = capture(base, rows[:lexical.GATE_LIMIT], words)
        truth = panel.native.split.gold
        curves[name] = []
        for floor in CUTS:
            for votes in VOTES:
                adopt = lexical.proposals(panel, "open", floor, votes) & np.isin(truth, POS)
                fixed = int(np.count_nonzero(adopt & (truth == panel.target)))
                broken = int(np.count_nonzero(adopt & (truth == panel.base)))
                curves[name].append(dict(floor=floor, votes=votes, fixed=fixed, broken=broken, gain=fixed-broken))
    eligible = [trial for trial in zip(*curves.values(), strict=True)
                if min(row["gain"] for row in trial) >= 0 and sum(row["gain"] for row in trial) > 0]
    best = max(eligible, key=lambda trial: (min(x["gain"] for x in trial), sum(x["gain"] for x in trial),
                                           -sum(x["broken"] for x in trial), trial[0]["floor"], trial[0]["votes"]),
               default=None)
    gate = {key: best[0][key] for key in ("floor", "votes")} if best else None
    fit = dict(inputs=pins, coverage=coverage, calibration_screens=dict(literary=screen, qcri=overlap),
               words=dict(sorted(words.items())), curves=curves, gates={"open": gate})
    SEALED.write_text(json.dumps(fit, ensure_ascii=False, indent=2) + "\n")
    print("sealed", digest(SEALED), len(words), fit["gates"], flush=True)


def evaluate(base, pins, previous, seal, archive, qcri_rows):
    check(digest(SEALED) == seal, "dialect fit changed after sealing")
    fit = read(SEALED)
    check(fit["inputs"] == pins, "dialect fit inputs changed")
    words, gates = fit["words"], fit["gates"]
    scores = dict(seal=seal, treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name in EXPECTED:
        pin = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(pin, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = capture(base, rows, words)
        full = lexical.surface(panel, gates)
        excluded, coverage = splitters.screen(rows, {"train", "dev"})
        blind = lexical.surface(panel, gates, excluded)
        qcri_excluded, qcri_overlap = screened(rows, qcri_rows)
        strict = lexical.surface(panel, gates, excluded | qcri_excluded)
        raw = lexical.raw_f1(capture(base, rows, words, raw=True), gates)
        old = previous["treebanks"][name]
        for checked, ref in ((full, old["all"]), (blind, old["screened"])):
            check(checked["baseline_correct"] == ref["candidate_correct"] and checked["tokens"] == ref["tokens"],
                  "lexical control changed")
        check(raw["earlier"] == old["raw"]["candidate"], "earlier raw control changed")
        scores["treebanks"][name] = dict(pins=pin, overlap=coverage, all=full, screened=blind, raw=raw,
                                         qcri_overlap=qcri_overlap, qcri_screened=strict,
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
        scores["al_ansari"][genre] = lexical.surface(capture(base, panel, words, raw=True), gates,
                                                    normalizer=conjunction)
    rows, provenance = modern_pos()
    excluded, overlap = splitters.screen(rows, {"train", "dev"})
    scores["reviewed_iahlt"] = dict(coverage=provenance, overlap=overlap,
                                   screened=lexical.surface(capture(base, rows, words), gates, excluded))
    scores["both_treebanks_improved"] = all(
        p["all"]["candidate_correct"] > p["released_two_stage"]
        and p["screened"]["candidate_correct"] > p["released_two_stage_screened"]
        for p in scores["treebanks"].values())
    SCORES.write_text(json.dumps(scores, indent=2) + "\n")
    print("simultaneous supplied-token gain over two-stage selector", scores["both_treebanks_improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit and pinned evaluation archive")
    base, previous, pins = context.initialize()
    pins.update(qcri_revision=REVISION, dialect_sources=PINS, scorer=digest(Path(__file__)))
    training, dev, coverage = qcri()
    if args.evaluate_seal:
        evaluate(base, pins, previous, args.evaluate_seal, args.audit_archive, training + dev)
    else:
        calibrate(base, pins, training, dev, coverage)


if __name__ == "__main__":
    main()
