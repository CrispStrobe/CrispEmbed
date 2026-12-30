"""Audit a train-only reranker for the top three Hebrew POS scores."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from eval_v3 import predict, score
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_government_balance import DOCS, reserve_fresh
from hebrew_government_fit import government_partitions
from hebrew_government_rank_audit import native_scores
from hebrew_historical_source import bare, exclusions, fingerprints
from hebrew_historical_transfer import original
from hebrew_split_ceiling import BINARY, oracle_panels, payload
from paired_pos import compare
from report_refinement import V3, check, digest, read

GOVERNMENT = Path("he.government.jsonl")
RESERVATION = Path("he.government-fresh.jsonl")
PROJECTION = Path("he.government-reranker.jsonl")
AUDIT = Path("he.government-reranker-test.jsonl")
SEAL = Path("he.government-reranker-seal.json")
FOLDS = 5
PENALTIES = (0.0003, 0.003, 0.03)
FEATURES = (
    "form",
    "prefix2",
    "prefix3",
    "suffix2",
    "suffix3",
    "previous_form",
    "next_form",
    "previous_tag",
    "next_tag",
    "adjacent_tag_pair",
    "previous_tag_with_current",
    "current_with_next_tag",
)
SPELLING = 5


def document(row):
    return row[0].partition(".")[0]


def save(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def seal_projection(inputs, selections, output, minimum_sentences, extra_forms=()):
    manifest = read(DOCS / "sources.json")
    pins = [read(path.with_suffix(".json")) for path in inputs]
    first = pins[0]
    for path, pin in zip(inputs, pins, strict=True):
        check(
            pin["complete_snapshot"]
            and pin["output_sha256"] == digest(path)
            and pin["metadata_sha256"] == first["metadata_sha256"]
            and pin["annotation_page_sha256"] == first["annotation_page_sha256"],
            f"unexpected source snapshot for {path}",
        )
    for pin, selection in zip(pins[1:], selections, strict=True):
        check(
            pin["reserved_sources"] == sorted(manifest[selection]),
            f"unexpected source selection for {selection}",
        )
    *earlier, fresh = [
        prepare(path, {"sha256": pin["output_sha256"]})
        for path, pin in zip(inputs, pins, strict=True)
    ]
    prior = [row for rows in earlier for row in rows]
    docs = {document(r) for r in fresh}
    check(docs.isdisjoint(map(document, prior)), "audit document overlap")

    blocked = {key for forms in exclusions() for key in fingerprints(forms)}
    for forms in extra_forms:
        blocked.update(fingerprints(forms))
    for _, _, keys in original():
        blocked.update(keys)
    for row in prior:
        blocked.update(fingerprints(row[1]))

    retained, seen = [], set()
    for row in fresh:
        keys = tuple(fingerprints(row[1]))
        if keys and keys[0] not in seen and blocked.isdisjoint(keys):
            retained.append(row)
            seen.add(keys[0])
    check(len(retained) >= minimum_sentences, "too few disjoint audit sentences")
    return dict(
        projections={
            str(path): pin["output_sha256"] for path, pin in zip(inputs, pins)
        },
        sources=pins[-1]["reserved_sources"],
        candidate_documents=len(docs),
        candidate_sentences=len(fresh),
        documents=len({document(r) for r in retained}),
        sentences=len(retained),
        tags=sum(sum(t is not None for t in r[4]) for r in retained),
        sha256=write_partition(output, retained),
    )


def seal():
    audit = seal_projection(
        (GOVERNMENT, RESERVATION, PROJECTION),
        ("reservation_sources", "reranker_audit_sources"),
        AUDIT,
        80,
    )
    save(SEAL, audit)
    print("sealed audit", audit, flush=True)


def native(model, rows):
    sentences, gold = [r[1] for r in rows], [r[4] for r in rows]
    labels, scores = native_scores(model, sentences)
    ranked = [np.argsort(-s, axis=1, kind="stable")[:, :3] for s in scores]
    return labels, scores, ranked, gold


def keys(words, best):
    forms = [bare(word) for word in words]
    previous = [""] + forms[:-1]
    following = forms[1:] + [""]
    left = [-1] + best[:-1].tolist()
    right = best[1:].tolist() + [-1]
    return [
        (w, w[:2], w[:3], w[-2:], w[-3:], p, n, a, b, (a, b), (a, t), (t, b))
        for w, p, n, a, b, t in zip(
            forms, previous, following, left, right, best, strict=True
        )
    ]


def tables(rows, indices, vocab, contexts):
    total = np.ones(len(vocab), dtype=np.float64)
    counts = [defaultdict(Counter) for _ in FEATURES]
    for i in indices:
        for tag, values in zip(rows[i][4], contexts[i], strict=True):
            if tag in vocab:
                target = vocab[tag]
                total[target] += 1
                for table, key in zip(counts, values, strict=True):
                    table[key][target] += 1
    return total / total.sum(), counts


def evidence(contexts, candidates, prior, counts):
    result = np.zeros((*candidates.shape, len(FEATURES)), dtype=np.float32)
    for i, (values, options) in enumerate(zip(contexts, candidates, strict=True)):
        for f, (key, table) in enumerate(zip(values, counts, strict=True)):
            hits = table.get(key)
            if hits:
                expected = prior[options]
                observed = np.array([hits.get(t, 0) for t in options])
                result[i, :, f] = np.log(
                    (observed / expected + 5.0) / (sum(hits.values()) + 5.0)
                )
    return result


def view(rows, ranked):
    return [keys(row[1], rank[:, 0]) for row, rank in zip(rows, ranked, strict=True)]


def fold_for(row):
    return hashlib.sha256(f"291229/{document(row)}".encode()).digest()[0] % FOLDS


def features(scores, ranked, evidence_rows, classes):
    ranks = np.concatenate(ranked)
    raw = np.concatenate(
        [np.take_along_axis(s, r, axis=1) for s, r in zip(scores, ranked, strict=True)]
    )
    margin = ((raw - raw[:, :1]) / 5.0).astype(np.float32)
    lexical = np.concatenate(evidence_rows)
    one_hot = np.eye(classes, dtype=np.float32)[ranks]
    return margin, np.concatenate((one_hot, lexical), axis=2)


def tensor_view(data, classes, spelling_only):
    margin, inputs = data
    if spelling_only:
        inputs = inputs[:, :, : classes + SPELLING]
    return torch.from_numpy(margin), torch.from_numpy(inputs.copy())


def fit(data, targets, penalty, sample_weights=None):
    eligible = targets >= 0
    margin, inputs = (t[eligible] for t in data)
    gold = torch.from_numpy(targets[eligible])
    importance = (
        None if sample_weights is None else torch.from_numpy(sample_weights[eligible])
    )
    weights = torch.zeros(inputs.shape[2], requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=80, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        logits = margin + inputs @ weights
        if importance is None:
            loss = torch.nn.functional.cross_entropy(logits, gold)
        else:
            per_token = torch.nn.functional.cross_entropy(
                logits, gold, reduction="none"
            )
            loss = (per_token * importance).sum() / importance.sum()
        loss = loss + penalty * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    check(torch.isfinite(weights).all().item(), "nonfinite learned weights")
    return weights.detach()


def choose(data, ranked, weights, labels, baseline):
    margins, inputs = data
    choice = (margins + inputs @ weights).argmax(dim=1).numpy()
    vocabulary = np.asarray(labels)
    predictions, offset = [], 0
    for rank, actual in zip(ranked, baseline, strict=True):
        best = vocabulary[rank[:, 0]]
        options = vocabulary[
            rank[np.arange(len(rank)), choice[offset : offset + len(rank)]]
        ]
        # Preserve native decisions that include logic outside the exposed scores.
        predictions.append(np.where(best == actual, options, actual).tolist())
        offset += len(rank)
    return predictions


def targets_in_candidates(ranked, gold, vocab):
    tags = np.array([vocab.get(tag, -1) for row in gold for tag in row])
    hits = np.concatenate(ranked) == tags[:, None]
    return np.where(hits.any(axis=1), hits.argmax(axis=1), -1)


def panel_inputs(model, rows, lookup, labels):
    found, values, ranks, gold = native(model, rows)
    check(found == labels, "unexpected POS vocabulary")
    words = [r[1] for r in rows]
    before = predict(BINARY, model, "he", payload(words), gold)[0]
    estimates = [
        evidence(ctx, rank, *lookup)
        for ctx, rank in zip(view(rows, ranks), ranks, strict=True)
    ]
    return words, ranks, gold, before, features(values, ranks, estimates, len(labels))


def evaluate(model, rows, lookup, vocab, labels, weights):
    words, ranks, gold, before, data = panel_inputs(model, rows, lookup, labels)
    positions = targets_in_candidates(ranks, gold, vocab)
    hits = np.bincount(positions[positions >= 0], minlength=3).cumsum().tolist()
    overrides = sum(
        sum(labels[tag] != actual for tag, actual in zip(rank[:, 0], row, strict=True))
        for rank, row in zip(ranks, before, strict=True)
    )
    result = dict(
        government=score(gold, before),
        raw_candidate_coverage=hits,
        native_overrides=overrides,
        rerankers={},
    )
    for name, value in weights.items():
        subset = tensor_view(data, len(labels), name == "spelling")
        after = choose(subset, ranks, value, labels, before)
        result["rerankers"][name] = dict(
            score=score(gold, after), paired=compare(gold, before, after)
        )
    general = predict(BINARY, Path("modern.gguf"), "he", payload(words), gold)[0]
    result["published"] = score(gold, general)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal", action="store_true", help="Prepare the audit without inference."
    )
    args = parser.parse_args()
    if args.seal:
        seal()
        return
    torch.set_num_threads(2)
    receipt = read(SEAL)
    audit = prepare(AUDIT, receipt)
    for path, sha in receipt["projections"].items():
        check(digest(Path(path)) == sha, f"source changed after sealing: {path}")
    partitions, source = government_partitions(GOVERNMENT)
    reference = read(DOCS / "validation.json")
    check(
        source["partitions"] == reference["partitions"]["partitions"],
        "original split changed",
    )
    reserve_fresh(GOVERNMENT, RESERVATION)
    previous = read(Path("he.government-reservation.json"))
    check(
        previous == read(DOCS / "balance-validation.json")["native"]["reservation"],
        "previous government audit changed",
    )
    old_audit = prepare(Path("he.government-fresh-test.jsonl"), previous)

    model = Path("government-head-government/he-q8.gguf")
    release = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    expected = reference["native"]["models"]["government"]
    check(digest(model) == expected, "wrong government model")
    check(digest(Path("modern.gguf")) == release["sha256"], "wrong published model")

    train = partitions["train"]
    labels, values, ranked, gold = native(model, train)
    vocabulary = {tag: i for i, tag in enumerate(labels)}
    train_context = view(train, ranked)
    fold_ids = np.array([fold_for(row) for row in train])
    heldout_evidence = [None] * len(train)
    for fold in range(FOLDS):
        lookup = tables(
            train, np.flatnonzero(fold_ids != fold), vocabulary, train_context
        )
        for i in np.flatnonzero(fold_ids == fold):
            heldout_evidence[i] = evidence(train_context[i], ranked[i], *lookup)
    lookup = tables(train, range(len(train)), vocabulary, train_context)
    train_features = features(values, ranked, heldout_evidence, len(labels))
    train_targets = targets_in_candidates(ranked, gold, vocabulary)

    _, dev_ranks, dev_gold, dev_native, dev_features = panel_inputs(
        model, partitions["dev"], lookup, labels
    )
    dev = {"government": score(dev_gold, dev_native)["pos_correct"]}
    selected, selected_arms = {}, {}
    for name in ("spelling", "spelling-and-context"):
        data = tensor_view(train_features, len(labels), name == "spelling")
        dev_view = tensor_view(dev_features, len(labels), name == "spelling")
        best = -1
        # Prefer stronger regularization on ties.
        for penalty in reversed(PENALTIES):
            arm = f"{name}/{penalty:g}"
            weights = fit(data, train_targets, penalty)
            after = choose(dev_view, dev_ranks, weights, labels, dev_native)
            dev[arm] = score(dev_gold, after)["pos_correct"]
            if dev[arm] > best:
                best = dev[arm]
                selected[name] = weights
                selected_arms[name] = arm
    save(
        Path("he.government-reranker-selection.json"),
        dict(development=dev, selected=selected_arms),
    )
    print("selected", selected_arms, dev, flush=True)

    report = dict(
        audit=receipt,
        government_partitions=source["partitions"],
        previous_reservation=previous["sha256"],
        models={"government": expected, "published": release["sha256"]},
        labels=labels,
        features=list(FEATURES),
        lexical_folds=FOLDS,
        eligible_training_tags=int((train_targets >= 0).sum()),
        development=dev,
        selected=selected_arms,
        weights={name: weight.tolist() for name, weight in selected.items()},
        panels={},
    )
    historical = oracle_panels()
    evaluations = {
        "new-government-audit": audit,
        "previous-government-reservation": old_audit,
        "original-government-test": partitions["test"],
        "modern-knesset": historical["modern-knesset"],
        "rashi-maharil": historical["rashi-maharil"],
    }
    for name, rows in evaluations.items():
        result = evaluate(model, rows, lookup, vocabulary, labels, selected)
        report["panels"][name] = result
        print(
            name,
            result["government"]["pos_correct"],
            {
                arm: stat["score"]["pos_correct"]
                for arm, stat in result["rerankers"].items()
            },
            flush=True,
        )
    save(Path("he.government-reranker-validation.json"), report)


if __name__ == "__main__":
    main()
