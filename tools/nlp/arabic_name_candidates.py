"""Learn Arabic name candidates from annotated entities and verify them on external POS."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
from urllib.request import urlretrieve

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from arabic_entities import TARGETS, align
from arabic_morph_pos import EXPECTED, lexical
from arabic_passage_audit import SHA, SOURCE, source_rows
from arabic_pos_evidence import capture as prior_capture, prepare_models as prior_models
from arabic_split_choice import BINARY, MODELS, TRAINING, screen, split, validate, vocabulary
from cheikho_clitic_projection import conjunction
from eval_spans import COMMENT, Sentence, align as byte_spans, blocks
from hq_arabic import IAHLT, NER_PINS
from paired_pos import compare
from prepare_ud import MANIFEST, POS, surface
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, normalize, overlaps


SEALED = Path("ar.name-candidates-fit.json")
ARTIFACT = Path("ar.name-document-counts.json")
NAME_TYPES = {TARGETS.index(tag) for tag in ("PER", "GPE", "LOC")}
FIT_TOKENS = 42000
VAL_TOKENS = 32000
TEST_TOKENS = 42000
ELIGIBLE_POS = ("X", "NOUN", "ADJ")
REQUIRED_PRECISION = {"candidate": 0.75, "promotion_probe": 0.90}
RIDGE = 0.01
MODERN_REVISION = "2ce98cc1671ceac70e6db0af37068f3ca393e64c"
MODERN_SHA = "d5d0b00933ed20ecc6f47345160bb4dc31e82198f7f60bedcccf6fe9bf3a8e7d"
MODERN_FILE = "ar_iahlt-ud-test.conllu"
MODERN_URL = f"https://raw.githubusercontent.com/IAHLT/Arabic-Morphology-IAHLT/{MODERN_REVISION}/{MODERN_FILE}"
RESERVED = {
    "996689": "05d1e7595e66d39d3d99673eb2b821c24164516db281628bef7266241b3fb65b",
    "978803": "41c3c92d648d69300246748b10b200c42dd55fbce2d7fdfb82c85dbe62d8d887",
    "1030596": "6d9bdf21a3740cbd94861c747e60fdcf3c2fde339f88c2810716a1307d3ef3ff",
    "948045": "a8a5ac75c992cf4efda154ff3d0cc901cf49d6d6a48d9f6b8036fea79ad0c7fc",
    "1005707": "edbccc41fb15b75863f4994c827d10c5f9adc54a5961ff6e620649c8b59c8e95",
}


@dataclass
class Evidence:
    positions: list
    forms: list[str]
    base: np.ndarray
    top: np.ndarray
    logits: np.ndarray
    margins: np.ndarray


def native(rows, *, raw=False):
    model = MODELS["released"]
    columns = vocabulary()
    texts = [row.text if raw else " ".join(row.forms) for row in rows]
    check(all(text and not any(ch in text for ch in "\r\n\0") for text in texts), "invalid native input")
    flag = "--span-name-evidence" if raw else "--name-evidence"
    result = subprocess.run([BINARY, model, "ar", flag], input="\n".join(texts) + "\n",
                            encoding="utf-8", stdout=subprocess.PIPE, check=True)
    offsets, forms, tags, logits, margins = [], [], [], [], []
    for row, text, line in zip(rows, texts, result.stdout.splitlines(), strict=True):
        encoded = text.encode("utf-8")
        positions, previous_end = [], 0
        for item in line.split():
            left, right, tag, per, loc, org, values = item.split(":")
            start, end = int(left), int(right)
            check(previous_end <= start < end <= len(encoded), "invalid native byte offsets")
            forms.append(encoded[start:end].decode("utf-8"))
            positions.append((start, end))
            previous_end = end
            tags.append(tag)
            margins.append((float(per), float(loc), float(org)))
            logits.append(np.fromstring(values, sep=","))
        if not raw:
            check(positions == byte_spans(text, row.forms), "supplied token boundaries changed")
        offsets.append(positions)
    logits = np.asarray(logits)
    margins = np.asarray(margins)
    check(logits.shape == (len(forms), len(columns) + 4)
          and np.isfinite(logits).all() and np.isfinite(margins).all(), "invalid native evidence")
    logits = logits[:, 4:]
    base = np.asarray(tags)
    check(np.array_equal(columns[logits.argmax(axis=1)], base), "native POS differs from its logits")
    ranked = columns[np.argsort(-logits, axis=1, kind="stable")[:, :3]]
    return Evidence(offsets, forms, base, ranked, logits, margins)


def source(split_name):
    path = Path(split_name + ".ner")
    if not path.exists():
        urlretrieve(IAHLT + split_name + ".jsonl", path)
    check(digest(path) == NER_PINS[split_name], f"wrong IAHLT {split_name}")
    selected, excluded = [], 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            url = urlsplit(record.get("url") or "")
            article = url.path.rstrip("/").rsplit("/", 1)[-1]
            if str(record["doc_id"]) in RESERVED.values() or (
                (url.hostname or "").removeprefix("www.") == "alarab.com" and article in RESERVED
            ):
                excluded += 1
            else:
                selected.append(record)
    print(split_name, "held-out POS documents excluded", excluded, flush=True)
    return selected, excluded


def word_rows(records, excluded=()):
    for record in records:
        doc = str(record["doc_id"])
        if doc in excluded:
            continue
        for forms, tags in align(record["text"], record["label"]):
            if 4 <= len(forms) <= 64:
                yield Sentence(list(forms), [None if t < 0 else t in NAME_TYPES for t in tags], None, None, doc)


def trimmed(rows, limit):
    def rank(row):
        return hashlib.sha256((row.work + "\0" + " ".join(row.forms)).encode()).digest()

    ordered = sorted(rows, key=rank)
    result, count = [], 0
    for row in ordered:
        if count + len(row.forms) <= limit:
            result.append(row)
            count += len(row.forms)
    return result


def source_counters(rows):
    by_doc = defaultdict(set)
    for row in rows:
        by_doc[row.work].update((normalize(word), tag) for word, tag in zip(row.forms, row.tags, strict=True)
                                if tag is not None and lexical(word))
    counts = Counter()
    for doc in by_doc.values():
        counts.update(doc)
    return dict(by_doc), counts


def as_training(rows):
    return (json.dumps(["train", None, row.forms]) for row in rows)


def screened(rows, reference, *, include_pos=False):
    found = overlaps((row.forms for row in rows), as_training(reference))
    excluded = found["sentence"] | found["phrase"]
    counts = dict(entity_sentences=len(found["sentence"]), entity_phrases=len(found["phrase"]))
    if include_pos:
        old, evidence = screen(rows, {"train", "dev"})
        counts["pos_replay"] = evidence
        excluded |= old
    return excluded, dict(counts, excluded=len(excluded))


def anchors(item, counts, *, docs=None, by_doc=None):
    columns = vocabulary()
    norms = list(map(normalize, item.forms))
    pos = np.flatnonzero(columns == "PROPN")[0]
    probabilities = np.clip(item.logits - logsumexp(item.logits, axis=1, keepdims=True), -24.0, 0)
    rank = np.count_nonzero(item.logits > item.logits[:, pos, None], axis=1)
    prior = np.array([[counts[word, True], counts[word, False]] for word in norms], dtype=float)
    if docs is not None:
        for i, (word, doc) in enumerate(zip(norms, docs, strict=True)):
            prior[i] -= (word, True) in by_doc[doc], (word, False) in by_doc[doc]
    check((prior >= 0).all(), "invalid leave-document-out counts")
    lens = np.array([min(len(word), 24) / 24 for word in norms])
    prefixed = np.array([word.startswith("ال") for word in norms])
    permitted = np.isin(item.base, ELIGIBLE_POS) & np.asarray([lexical(form) for form in item.forms])
    clipped = np.clip(item.margins, -16.0, 16.0)
    features = np.column_stack((
        clipped, probabilities[:, pos], rank / (len(columns) - 1),
        item.base == "X", item.base == "NOUN", lens, prefixed,
        np.log1p(prior), np.log((prior[:, 0] + 1) / (prior[:, 1] + 1)),
    ))
    entity_margin = np.max(item.margins[:, :2], axis=1) - np.maximum(0, item.margins[:, 2])
    return permitted, features, entity_margin


def fit(rows, item, counts, by_doc):
    docs = [row.work for row in rows for _ in row.forms]
    labels = np.asarray([tag for row in rows for tag in row.tags], dtype=object)
    permitted, features, _ = anchors(item, counts, docs=docs, by_doc=by_doc)
    eligible = permitted & np.not_equal(labels, None)
    x, y = features[eligible], labels[eligible].astype(float)
    check(y.sum() > 40 and (1 - y).sum() > 40, "too few supervised name examples")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 0.05] = 1
    z = np.column_stack((np.ones(len(x)), (x - center) / scale))

    def error(w):
        logits = z @ w
        penalty = RIDGE * w.copy()
        penalty[0] = 0
        return float(np.mean(np.logaddexp(0, logits) - y * logits) + .5 * w @ penalty), (
            z.T @ (expit(logits) - y) / len(y) + penalty
        )

    result = minimize(error, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    check(result.success, str(result.message))
    return dict(center=center.tolist(), scale=scale.tolist(), weights=result.x.tolist(),
                eligible=len(y), positive=int(y.sum()), negative=int((1 - y).sum()))


def values(item, counts, fitted):
    permitted, features, entity = anchors(item, counts)
    weights = np.asarray(fitted["weights"])
    score = expit((features - fitted["center"]) / fitted["scale"] @ weights[1:] + weights[0])
    return permitted, dict(native=entity, learned=score)


def rates(gold, selected, eligible):
    wanted = np.equal(gold, True) & eligible
    selected = selected & eligible
    hits, total, positive = int(np.count_nonzero(selected & wanted)), int(selected.sum()), int(wanted.sum())
    return dict(picked=total, correct=hits, positives=positive,
                precision=hits / total if total else None, recall=hits / positive if positive else None)


def threshold(score, gold, eligible, floor):
    # Evaluate each distinct score as a threshold. A tied score enters as one group.
    indices = np.flatnonzero(eligible)
    if len(indices) < 30:
        return None
    order = indices[np.argsort(-score[indices], kind="stable")]
    endings = np.flatnonzero(np.r_[score[order][1:] < score[order][:-1], True])
    totals = endings + 1
    correct = np.cumsum(np.equal(gold[order], True))[endings]
    valid = (totals >= 30) & (correct / totals >= floor)
    if not np.any(valid):
        return None
    best = max(np.flatnonzero(valid), key=lambda i: (correct[i], correct[i] / totals[i]))
    return float(score[order[endings[best]]])


def choose(item, counts, seal):
    eligible, scores = values(item, counts, seal["fit"])
    return {f"{arm}-{kind}": eligible & (score >= cut) if cut is not None else np.zeros(len(eligible), dtype=bool)
            for arm, score in scores.items() for kind, cut in seal["thresholds"][arm].items()}


def load_counts():
    return Counter({(word, tag): n for word, tag, n in read(ARTIFACT)})


def pins():
    return dict(model=digest(MODELS["released"]), replay=digest(TRAINING),
                evaluator=digest(BINARY), scorer=digest(Path(__file__)),
                iahlt={part: digest(Path(part + ".ner")) for part in ("train", "val")},
                lexicon=digest(ARTIFACT))


def train():
    original, reserved_train = source("train")
    rows = list(word_rows(original))
    by_doc, counts = source_counters(rows)
    save(ARTIFACT, sorted([word, tag, n] for (word, tag), n in counts.items()))
    picked = trimmed(rows, FIT_TOKENS)
    fit_record = fit(picked, native(picked), counts, by_doc)
    original, reserved_val = source("val")
    validation = list(word_rows(original, by_doc))
    excluded, overlap = screened(validation, rows)
    panel = trimmed([r for i, r in enumerate(validation) if i not in excluded], VAL_TOKENS)
    item = native(panel)
    gold = np.asarray([tag for row in panel for tag in row.tags], dtype=object)
    permitted, scores = values(item, counts, fit_record)
    eligible = permitted & np.not_equal(gold, None)
    limits = {arm: {kind: threshold(score, gold, eligible, floor) for kind, floor in REQUIRED_PRECISION.items()}
              for arm, score in scores.items()}
    result = dict(inputs=pins(), lexicon=dict(documents=len(by_doc), entries=len(counts), sentences=len(rows)),
                  train=dict(sentences=len(picked), tokens=sum(len(r.forms) for r in picked)), fit=fit_record,
                  validation=dict(overlap=overlap, sentences=len(panel), tokens=len(gold)),
                  thresholds=limits, precision_floors=REQUIRED_PRECISION,
                  reserved_pos_article_ids=sorted(RESERVED), reserved_source_records={"train": reserved_train,
                                                                                     "val": reserved_val})
    result["validation"]["scores"] = {name: rates(gold, decision, eligible)
                                     for name, decision in choose(item, counts, result).items()}
    save(SEALED, result)
    print("sealed", digest(SEALED), limits, flush=True)


def evaluate_entity(train_rows, val_rows, counts, seal):
    val_docs = {row.work for row in val_rows}
    train_docs = {row.work for row in train_rows}
    original, reserved = source("test")
    rows = list(word_rows(original, train_docs | val_docs))
    excluded, overlap = screened(rows, chain(train_rows, val_rows))
    panel = trimmed([row for i, row in enumerate(rows) if i not in excluded], TEST_TOKENS)
    item = native(panel)
    gold = np.asarray([tag for row in panel for tag in row.tags], dtype=object)
    eligible = np.isin(item.base, ELIGIBLE_POS) & np.asarray([lexical(word) for word in item.forms]) & np.not_equal(gold, None)
    return dict(overlap=overlap, sha256=NER_PINS["test"], documents=len({r.work for r in panel}), reserved=reserved,
                sentences=len(panel), tokens=len(gold), scores={
        name: rates(gold, selected, eligible) for name, selected in choose(item, counts, seal).items()
    })


def score_pos(rows, item, counts, seal, excluded=(), *, raw=False, normalize_tag=str, prev=None, by_doc=False):
    if raw:
        gold, keys = [], []
        for i, (row, spans) in enumerate(zip(rows, item.positions, strict=True)):
            refs = dict(zip(row.spans, row.tags, strict=True))
            gold.extend(refs.get(span) for span in spans)
            keys.extend([i] * len(spans))
    else:
        gold = [tag for row in rows for tag in row.tags]
        keys = [i for i, row in enumerate(rows) for _ in row.forms]
    labelled = np.array([tag is not None and i not in excluded for i, tag in zip(keys, gold, strict=True)])
    truth = np.array([tag if keep else None for tag, keep in zip(gold, labelled, strict=True)], dtype=object)
    base = np.array([normalize_tag(tag) for tag in item.base])
    top = np.asarray([[normalize_tag(tag) for tag in row] for row in item.top])
    covered = np.any(top == truth[:, None], axis=1)
    def groups(flat):
        separated = split(flat, item.positions)
        if not by_doc:
            return separated
        documents = defaultdict(list)
        for row, labels in zip(rows, separated, strict=True):
            documents[row.work].extend(labels)
        return list(documents.values())

    reference = groups(truth)
    comparisons = {}
    for name, accepted in choose(item, counts, seal).items():
        proposed = np.where(accepted, "PROPN", base)
        extra = accepted & (truth == "PROPN") & ~covered
        override = compare(reference, groups(base), groups(proposed)) if labelled.any() else None
        stats = dict(opportunities=int(np.count_nonzero(accepted & labelled)), added_to_top3=int(extra.sum()),
                     ceiling_top3_plus_names=int((covered | extra).sum()), override=override)
        if prev is not None:
            extra = accepted & (truth == "PROPN") & ~prev
            stats.update(added_to_previous_candidates=int(extra.sum()),
                         ceiling_previous_plus_names=int((prev | extra).sum()))
        comparisons[name] = stats
    result = dict(tokens=int(labelled.sum()), baseline=int((base == truth).sum()), ceiling_top3=int(covered.sum()),
                  baseline_propn=int(np.count_nonzero((truth == "PROPN") & (base == truth))),
                  reference_propn=int(np.count_nonzero(truth == "PROPN")), proposals=comparisons)
    if prev is not None:
        result["ceiling_previous"] = int(prev.sum())
    return result


def modern_surface(annotations):
    # This corpus supplies morphology without dependency heads. Standalone
    # words have a surface POS, while fused groups have no external-head label.
    projected = surface(annotations, None, Counter())
    if projected is None:
        return None
    fused = set()
    tags = []
    for row in annotations:
        token = row[0]
        if "." in token:
            continue
        if "-" in token:
            start, end = map(int, token.split("-"))
            fused.update(range(start, end + 1))
            tags.append(None)
        elif int(token) not in fused:
            tags.append(row[3])
    forms, _ = projected
    check(len(forms) == len(tags), "modern surface labels changed boundaries")
    return forms, tags


def modern_pos():
    path = Path(MODERN_FILE)
    if not path.exists():
        urlretrieve(MODERN_URL, path)
    check(digest(path) == MODERN_SHA, "wrong manual IAHLT POS test file")
    grouped = defaultdict(list)
    coverage = Counter()
    expected = set(RESERVED.values())
    for block in re.split(r"\r?\n(?:[ \t]*\r?\n)+", path.read_text(encoding="utf-8")):
        for annotations in blocks(block):
            meta = {m.group(1).strip(): m.group(2) for line in block.splitlines() if (m := COMMENT.match(line))}
            doc = meta["doc_id"]
            article = meta["url"].rstrip("/").rsplit("/", 1)[-1]
            check(doc in expected and RESERVED.get(article) == doc,
                  "unreserved modern POS article")
            key = (doc, meta["parnumber"], meta["sentnumber"])
            coverage["annotation_copies"] += 1
            grouped[key].append(modern_surface(annotations))
    rows = []
    for key, entries in grouped.items():
        if any(entry is None for entry in entries) or any(entry[0] != entries[0][0] for entry in entries):
            coverage["unusable_boundaries"] += 1
            continue
        forms = entries[0][0]
        tags = []
        for proposals in zip(*(entry[1] for entry in entries), strict=True):
            agreed = len(set(proposals)) == 1 and proposals[0] in POS
            tags.append(proposals[0] if agreed else None)
            coverage["labelled_tokens" if agreed else "masked_tokens"] += 1
        rows.append(Sentence(forms, tags, None, None, key[0]))
    return rows, dict(coverage, sentences=len(rows), documents=len({row.work for row in rows}))


def score_all(seal_hash, archive):
    check(digest(SEALED) == seal_hash, "name fit changed after sealing")
    seal = read(SEALED)
    check(pins() == seal["inputs"], "sealed inputs changed")
    counts = load_counts()
    original, _ = source("train")
    training = list(word_rows(original))
    original, _ = source("val")
    validation = list(word_rows(original, {row.work for row in training}))
    report = dict(seal=seal_hash, iahlt_name_test=evaluate_entity(training, validation, counts, seal),
                  treebanks={}, al_ansari={})
    manifest = read(MANIFEST) | read(SOURCES)
    for name, expected in EXPECTED.items():
        spec = {"splits": {"test": manifest[name]["splits"]["test"]}}
        rows, _ = inputs(spec, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        item = native(rows)
        excluded, overlap = screened(rows, chain(training, validation), include_pos=True)
        previous = None
        if name == "ar_pud":
            models, columns, _ = prior_models()
            panel = prior_capture(rows, models, columns)
            check(np.array_equal(columns[panel.base], item.base), "prior proposal baseline changed")
            previous = np.asarray(panel.gold == item.base)
            extra = panel.gold[panel.tokens] == columns[panel.alternatives]
            previous[panel.tokens[extra]] = True
            check(previous.sum() == 17912, "earlier PUD candidate ceiling changed")
        unfiltered = score_pos(rows, item, counts, seal, prev=previous)
        check((unfiltered["baseline"], unfiltered["tokens"]) == expected, f"{name}: pinned baseline changed")
        report["treebanks"][name] = dict(spec, all=unfiltered, screened=score_pos(rows, item, counts, seal, excluded),
                                         overlap=overlap)
        print(name, {arm: (row["added_to_top3"], row["override"]["candidate_correct"])
                     for arm, row in unfiltered["proposals"].items()}, flush=True)
    rows, coverage = modern_pos()
    item = native(rows)
    excluded, overlap = screened(rows, chain(training, validation), include_pos=True)
    report["iahlt_manual_pos"] = dict(source=MODERN_URL, sha256=MODERN_SHA, coverage=coverage, overlap=overlap,
                                    all=score_pos(rows, item, counts, seal, by_doc=True),
                                    screened=score_pos(rows, item, counts, seal, excluded, by_doc=True))
    check(digest(archive) == SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, overlap = screened(rows, chain(training, validation), include_pos=True)
    report["al_ansari"].update(source=SOURCE, sha256=SHA, overlap=overlap)
    for register in ("classical", "modern"):
        panel = [row for i, row in enumerate(rows)
                 if i not in excluded and (row.work.startswith("CB-") == (register == "classical"))]
        report["al_ansari"][register] = score_pos(panel, native(panel, raw=True), counts, seal, raw=True,
                                                  normalize_tag=conjunction)
    save(Path("ar.name-candidates-scores.json"), report)


def save(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit digest and pinned evaluation archive")
    validate()
    if args.evaluate_seal:
        score_all(args.evaluate_seal, args.audit_archive)
    else:
        train()


if __name__ == "__main__":
    main()
