"""Fit a POS selector on permissible work folds and verify a sealed fit externally."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from urllib.request import urlretrieve

import gguf
import numpy as np
from scipy.special import logsumexp

from arabic_classical_review_score import bare_passage, compare_reviews, read_packet, read_review
from arabic_morph_pos import EXPECTED
from arabic_passage_audit import SHA, SOURCE, source_rows
from arabic_split_choice import (
    BINARY, MODELS, TRAINING, development, infer, margin, screen, split, validate, vocabulary,
)
from cheikho_clitic_projection import conjunction, trace_rows
from eval_spans import Sentence
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "docs/validation/nlp/cheikho-pos-review"
SEALED = Path("ar.pos-evidence-fit.json")
CONTEXTUAL = Path("baseline/ar-contextual.gguf")
MARGIN_STEPS = {"cautious": 0.5, "strict": 1.5}
ARMS = ("logits", "components")
THRESHOLDS = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.35, 0.50)
RIDGE = 0.03


@dataclass
class Panel:
    columns: np.ndarray
    positions: list
    gold: np.ndarray
    base: np.ndarray
    tokens: np.ndarray
    alternatives: np.ndarray
    features: dict
    native: dict


def with_margin(parent, target, step):
    before = gguf.GGUFReader(parent)
    margin = before.fields["split.margin"].contents() + step
    writer = gguf.GGUFWriter(target, "crisp_nlp_v3")
    for key, field in before.fields.items():
        if not key.startswith("GGUF.") and key not in ("general.architecture", "split.margin"):
            writer.add_key_value(key, field.contents(), *field.types)
    writer.add_float32("split.margin", margin)
    for tensor in before.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    after = gguf.GGUFReader(target)
    check(after.fields["split.margin"].contents() == margin, "wrong splitter cutoff")
    check(all(a.name == b.name and a.tensor_type == b.tensor_type and np.array_equal(a.data.view(np.uint8),
               b.data.view(np.uint8)) for a, b in zip(before.tensors, after.tensors, strict=True)),
          "splitter cutoff changed tensor bytes")
    return margin


def prepare_models():
    validate()
    released = MODELS["released"]
    cutoffs = {"released": gguf.GGUFReader(released).fields["split.margin"].contents()}
    models = dict(released=released, contextual=CONTEXTUAL)
    for name, step in MARGIN_STEPS.items():
        path = Path(f"baseline/ar-{name}.gguf")
        cutoffs[name] = with_margin(released, path, step)
        models[name] = path
    spec = read(ROOT / "examples/wasm-nlp/variants.json")["ar-tafsir-encoder"]
    if not CONTEXTUAL.exists():
        urlretrieve(spec["url"], CONTEXTUAL)
    check(digest(CONTEXTUAL) == spec["sha256"], "wrong published contextual model")
    columns = vocabulary()
    for name, path in models.items():
        check(gguf.GGUFReader(path).fields["pos.upos"].contents()[4:] == list(columns),
              f"{name}: incompatible POS inventory")
    return models, columns, cutoffs


def capture(rows, models, columns, *, raw=False):
    if raw:
        rows = [r for r in rows if r.spans is not None]
        texts = [r.text for r in rows]
    else:
        texts = [" ".join(r.forms) for r in rows]
    scores, tags, positions = {}, {}, None
    for name, model in models.items():
        logits, found, native = infer(model, texts, len(columns) + 4, raw)
        check(positions is None or found == positions, "native token boundaries changed")
        positions = found
        scores[name], tags[name] = logits, columns[logits.argmax(axis=1)]
        if raw:
            check(np.array_equal(tags[name], native), "native POS differs from raw logits")
    if raw:
        references = [dict(zip(row.spans, row.tags, strict=True)) for row in rows]
        gold = [ref.get(span) for ref, spans in zip(references, positions, strict=True) for span in spans]
    else:
        check([len(r.tags) for r in rows] == list(map(len, positions)), "supplied token alignment changed")
        gold = [tag for row in rows for tag in row.tags]
    gold = np.asarray(gold, dtype=object)
    base = scores["released"].argmax(axis=1)

    available = np.zeros_like(scores["released"], dtype=bool)
    ids = np.arange(len(base))
    top = np.argsort(-scores["released"], axis=1, kind="stable")[:, 1:3]
    available[ids[:, None], top] = True
    for name in (*MARGIN_STEPS, "contextual"):
        available[ids, scores[name].argmax(axis=1)] = True
    available[ids, base] = False
    available[np.isin(columns[base], ("PUNCT", "SYM"))] = False
    tokens, alts = np.nonzero(available)
    base_tags = base[tokens]
    eye = np.eye(len(columns))
    features = [eye[base_tags], eye[alts]]
    for logits in scores.values():
        probabilities = np.clip(logits - logsumexp(logits, axis=1, keepdims=True), -24.0, 0)
        features.extend((probabilities[tokens, base_tags], probabilities[tokens, alts],
                         margin(logits)[tokens], logits.argmax(axis=1)[tokens] == alts))
    logits_features = np.column_stack(features)

    traces = trace_rows(BINARY, MODELS["released"], texts, raw)
    flat = []
    tag_ids = {tag: i for i, tag in enumerate(columns)}
    for rows_by_span, expected in zip(traces, positions, strict=True):
        check((list(rows_by_span) == expected if raw else len(rows_by_span) == len(expected)),
              "component trace changed native boundaries")
        flat.extend(rows_by_span.values())
    check([item.tag for item in flat] == list(columns[base]), "native component representative changed")
    counts = np.asarray([len(row.components) for row in flat])
    literal = np.asarray([row.literal for row in flat])
    rep = np.asarray([row.representative for row in flat])
    component_tags = np.zeros_like(available)
    for i, row in enumerate(flat):
        for j, (_, tag) in enumerate(row.components):
            if j != row.representative:
                component_tags[i, tag_ids[tag]] = True
    # An edited split carries component evidence but does not define byte offsets for its components.
    component_features = np.column_stack((
        logits_features, counts[tokens], literal[tokens], rep[tokens] == 0,
        rep[tokens] == counts[tokens] - 1, component_tags[tokens, base_tags],
        component_tags[tokens, alts],
    ))
    return Panel(columns, positions, gold, base, tokens, alts,
                 dict(logits=logits_features, components=component_features), tags)


def fit(panels, arm):
    targets, features = [], []
    for panel in panels:
        labels = panel.gold[panel.tokens]
        eligible = np.isin(labels, POS)
        baseline = panel.columns[panel.base[panel.tokens]]
        alternative = panel.columns[panel.alternatives]
        gain = (alternative == labels).astype(float) - (baseline == labels)
        features.append(panel.features[arm][eligible])
        targets.append(gain[eligible])
    x, y = np.concatenate(features), np.concatenate(targets)
    check(np.count_nonzero(y > 0) >= 20 and np.count_nonzero(y < 0) >= 20, "too few labelled disagreements")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 0.05] = 1
    normalized = (x - center) / scale
    weights = np.linalg.solve(normalized.T @ normalized / len(y) + RIDGE * np.eye(x.shape[1]),
                              normalized.T @ y / len(y))
    return dict(center=center.tolist(), scale=scale.tolist(), weights=weights.tolist(), bias=float(y.mean()),
                proposals=len(y), beneficial=int((y > 0).sum()), harmful=int((y < 0).sum()),
                neutral=int((y == 0).sum()))


def select(panel, arm, fit, threshold):
    base = panel.base.copy()
    if threshold is not None:
        utility = (panel.features[arm] - fit["center"]) / fit["scale"] @ fit["weights"] + fit["bias"]
        best = np.full(len(base), -np.inf)
        np.maximum.at(best, panel.tokens, utility)
        eligible = (utility >= threshold) & (utility == best[panel.tokens])
        winners = np.full(len(base), len(panel.columns))
        np.minimum.at(winners, panel.tokens[eligible], panel.alternatives[eligible])
        picked = winners < len(panel.columns)
        base[picked] = winners[picked]
    return panel.columns[base]


def train(models, columns, cutoffs):
    works = defaultdict(list)
    for row in development():
        works[row.work].append(row)
    check(len(works) == 2, "expected two distinct development works")
    panels, counts = {}, {}
    for name, rows in sorted(works.items()):
        other = (r.forms for work, lines in works.items() if work != name for r in lines)
        overlap = overlaps((row.forms for row in rows), (json.dumps(["train", None, forms]) for forms in other))
        existing, _ = screen(rows, {"train"})
        excluded = existing | overlap["sentence"] | overlap["phrase"]
        clean = [row for i, row in enumerate(rows) if i not in excluded]
        panels[name] = capture(clean, models, columns)
        counts[name] = dict(retained=len(clean), excluded=len(excluded))
    choices = {}
    for arm in ARMS:
        folds = {name: fit([panel], arm) for name, panel in panels.items()}
        curves = {}
        for name, panel in panels.items():
            (other,) = (key for key in folds if key != name)
            scored = np.isin(panel.gold, POS)
            before = np.count_nonzero(scored & (panel.gold == columns[panel.base]))
            curves[name] = {
                cut: int(np.count_nonzero(scored & (panel.gold == select(panel, arm, folds[other], cut))) - before)
                for cut in THRESHOLDS
            }
        valid = [cut for cut in THRESHOLDS if all(c[cut] >= 0 for c in curves.values())
                 and any(c[cut] > 0 for c in curves.values())]
        cutoff = max(valid, key=lambda cut: (sum(c[cut] for c in curves.values()), cut), default=None)
        choices[arm] = dict(threshold=cutoff, curves=curves, fit=fit(list(panels.values()), arm))
        print(arm, "threshold", cutoff, "held-work gains", curves, flush=True)
    save(SEALED, dict(inputs=pins(models), columns=columns.tolist(), works=counts,
                      splitter_margins=cutoffs, ridge=RIDGE, arms=choices))
    print("sealed", digest(SEALED), flush=True)


def outputs(panel, seal):
    return dict(panel.native, **{
        arm: select(panel, arm, trial["fit"], trial["threshold"]) for arm, trial in seal["arms"].items()
    })


def scores(panel, seal, excluded=()):
    positions = panel.positions
    labels = [r for i, r in enumerate(split(panel.gold, positions)) if i not in excluded]
    guesses = {name: [r for i, r in enumerate(split(y, positions)) if i not in excluded]
               for name, y in outputs(panel, seal).items()}
    want = panel.gold[panel.tokens] == panel.columns[panel.alternatives]
    oracle = panel.columns[panel.base].copy()
    oracle[panel.tokens[want]] = panel.gold[panel.tokens[want]]
    guesses["oracle"] = [r for i, r in enumerate(split(oracle, positions)) if i not in excluded]
    return {name: dict(compare(labels, guesses["released"], value),
                       vs_logits=compare(labels, guesses["logits"], value))
            for name, value in guesses.items()}


def raw_scores(rows, panel, seal):
    report = {}
    for arm, predicted in outputs(panel, seal).items():
        counts = Counter()
        for row, spans, tags in zip(rows, panel.positions, split(predicted, panel.positions), strict=True):
            refs = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            native = {(a, b, t) for (a, b), t in zip(spans, tags, strict=True)
                      if not any(start <= a < end and b <= end for start, end in masked)}
            counts.update(correct=len(native & refs), gold=len(refs), predicted=len(native))
        report[arm] = dict(counts, f1=2 * counts["correct"] / (counts["gold"] + counts["predicted"]))
    return report


def passage_scores(rows, panel, seal, normalize=str):
    refs = [dict(zip(row.spans, row.tags, strict=True)) for row in rows]
    label_rows = [[ref[span] for span in spans if span in ref] for ref, spans in zip(refs, panel.positions, strict=True)]
    decoded = {}
    for name, result in outputs(panel, seal).items():
        decoded[name] = [[normalize(tag) for span, tag in zip(spans, tags, strict=True) if span in ref]
                         for ref, spans, tags in zip(refs, panel.positions, split(result, panel.positions), strict=True)]
    return dict(passages=len(rows), aligned=sum(map(len, refs)), scores={
        name: compare(label_rows, decoded["released"], guesses) for name, guesses in decoded.items()
    })


def cheikho(models, columns, seal):
    passages, packet_sha = read_packet(PILOT / "packet.json")
    reviews = [read_review(PILOT / f"pilot-{suffix}.json", passages, packet_sha) for suffix in "ab"]
    review_report, consensus = compare_reviews(passages, reviews)
    check(review_report["review_kind"] == "pilot" and len(consensus) == 11
          and all(passages[uid]["pilot"] for uid in consensus), "only the pilot may be evaluated")
    results = {}
    for view in ("original", "bare"):
        rows = []
        for uid, labels in consensus.items():
            p = bare_passage(passages[uid]) if view == "bare" else passages[uid]
            refs = [p["tokens"][i] for i in labels]
            rows.append(Sentence([t["form"] for t in refs], list(labels.values()), p["text"],
                                 [(t["start"], t["end"]) for t in refs], p["section"]))
        panel = capture(rows, models, columns, raw=True)
        results[view] = passage_scores(rows, panel, seal)
        base = results[view]["scores"]["released"]
        check((base["tokens"], base["baseline_correct"]) == (86, 49 if view == "original" else 52),
              "frozen Cheikho baseline changed")
    return dict(packet_sha256=packet_sha, results=results)


def test(models, columns, cutoffs, expected, archive):
    check(digest(SEALED) == expected, "ranker changed after sealing")
    seal = read(SEALED)
    check(seal["inputs"] == pins(models) and seal["columns"] == columns.tolist()
          and seal["splitter_margins"] == cutoffs, "sealed inputs changed")
    check(digest(archive) == SHA, "wrong independent passage archive")
    report = dict(seal=expected, treebanks={}, al_ansari=dict(source=SOURCE, sha256=SHA))
    held = []
    with TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "test":
                held.append(Sentence(forms, [t if t in POS else None for t in tags], None, None, work))
    excluded, counts = screen(held, {"train", "dev"})
    panel = capture(held, models, columns)
    report["hindawi"] = dict(all=scores(panel, seal), screened=scores(panel, seal, excluded), overlap=counts)
    print("hindawi", {k: v["candidate_correct"] for k, v in report["hindawi"]["all"].items()}, flush=True)
    manifest = read(MANIFEST) | read(SOURCES)
    for name, baseline in EXPECTED.items():
        source = manifest[name]
        spec = {"splits": {"test": source["splits"]["test"]}}
        rows, _ = inputs(spec, Path("data"))
        for row in rows:
            row.tags = [t if t in POS else None for t in row.tags]
        panel = capture(rows, models, columns)
        excluded, counts = screen(rows, {"train", "dev"})
        pair = scores(panel, seal)
        original = pair["released"]
        check((original["baseline_correct"], original["tokens"]) == baseline, f"{name}: baseline changed")
        aligned = [row for row in rows if row.spans is not None]
        raw = capture(aligned, models, columns, raw=True)
        report["treebanks"][name] = dict(spec, revision=source["revision"], all=pair,
                                        screened=scores(panel, seal, excluded), overlap=counts,
                                        raw=raw_scores(aligned, raw, seal))
        print(name, {k: v["candidate_correct"] for k, v in pair.items()}, flush=True)
    rows, _ = source_rows(archive)
    excluded, counts = screen(rows, {"train", "dev"})
    report["al_ansari"]["overlap"] = counts
    for register, baseline in (("classical", 2478), ("modern", 3284)):
        subset = [row for i, row in enumerate(rows)
                  if i not in excluded and (row.work.startswith("CB-") == (register == "classical"))]
        raw = capture(subset, models, columns, raw=True)
        result = passage_scores(subset, raw, seal, conjunction)
        check(result["scores"]["released"]["baseline_correct"] == baseline, "independent passage baseline changed")
        report["al_ansari"][register] = result
    report["cheikho_pilot"] = cheikho(models, columns, seal)
    save(Path("ar.pos-evidence-scores.json"), report)


def pins(models):
    return dict(models={name: digest(path) for name, path in models.items()}, corpus=digest(TRAINING),
                evaluator=digest(BINARY), scorer=digest(Path(__file__)))


def save(path, result):
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    args = parser.parse_args()
    if bool(args.evaluate_seal) != bool(args.audit_archive):
        parser.error("verification needs the sealed fit digest and pinned evaluation archive")
    models, columns, cutoffs = prepare_models()
    if args.evaluate_seal:
        test(models, columns, cutoffs, args.evaluate_seal, args.audit_archive)
    else:
        train(models, columns, cutoffs)


if __name__ == "__main__":
    main()
