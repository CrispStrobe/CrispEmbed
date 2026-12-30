"""Fit guarded Hebrew POS rerankers with mixed permissive supervision."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from eval_v3 import predict, score
from hebrew_clitic_prior import prepare
from hebrew_government_context import AUDIT as CONTEXT_AUDIT, SEAL as CONTEXT_SEAL
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rank_audit import native_scores
from hebrew_government_rerank import (
    AUDIT as RERANK_AUDIT,
    DOCS,
    FOLDS,
    GOVERNMENT,
    PROJECTION,
    RESERVATION,
    SEAL as RERANK_SEAL,
    document,
    evidence,
    features,
    fit,
    save,
    seal_projection,
    tables,
    targets_in_candidates,
    view,
)
from hebrew_split_ceiling import BINARY, oracle_panels, payload
from paired_pos import compare
from report_refinement import V3, check, digest, read

AUDIT = Path("he.government-research-test.jsonl")
SEAL = Path("he.government-research-seal.json")
MODELS = {
    "published": Path("modern.gguf"),
    "context": Path("hebrew-context-q8.gguf"),
}
MIX = {"government": 0.4, "modern": 0.4, "historical": 0.2}
TOP = 5
PENALTIES = (0.03, 0.003, 0.0003)
THRESHOLDS = (1.4, 0.7, 0.35, 0.15, 0.0)


def replay():
    source = read(Path("he.specialist-source.json"))
    known = read(V3.parent / "hebrew-clitics/historical-specialist.json")["source"]
    check(source == known, "unexpected Knesset or PostRab preparation")
    rows = {
        part: prepare(Path(f"he.specialist-{part}.jsonl"), source["partitions"][part])
        for part in ("modern", "train", "dev")
    }
    return rows, source["partitions"]


def seal():
    rows, _ = replay()
    receipt = seal_projection(
        (
            GOVERNMENT,
            RESERVATION,
            PROJECTION,
            Path("he.government-context.jsonl"),
            Path("he.government-research.jsonl"),
        ),
        (
            "reservation_sources",
            "reranker_audit_sources",
            "context_audit_sources",
            "research_audit_sources",
        ),
        AUDIT,
        80,
        extra_forms=(r[1] for part in ("modern", "train", "dev") for r in rows[part]),
    )
    save(SEAL, receipt)
    print("sealed research audit", receipt, flush=True)


@dataclass
class Panel:
    words: list
    gold: list
    labels: list
    base: list
    alternate: list
    ranks: list


def shortlist(base, alternate):
    # Put the native release's first choice first and rank the remaining
    # candidates by their smaller distance to either model's best score.
    margins = np.maximum(
        base - base.max(axis=1, keepdims=True),
        alternate - alternate.max(axis=1, keepdims=True),
    )
    margins[np.arange(len(base)), base.argmax(axis=1)] = 1.0
    return np.argsort(-margins, axis=1, kind="stable")[:, :TOP]


def native(rows):
    words, gold = [r[1] for r in rows], [r[4] for r in rows]
    labels, base = native_scores(MODELS["published"], words)
    other, alternate = native_scores(MODELS["context"], words)
    check(other == labels, "different output tag vocabularies")
    ranks = [shortlist(a, b) for a, b in zip(base, alternate, strict=True)]
    return Panel(words, gold, labels, base, alternate, ranks)


def group(row, source):
    if source == "modern":
        # The pinned replay preserves its original consecutive sentence indices.
        return int(row[0].removeprefix("knesset/")) // 40
    if source == "historical":
        return row[0].partition("/")[0]
    return document(row)


def fold(row, source):
    key = f"291229/{source}/{group(row, source)}"
    return hashlib.sha256(key.encode()).digest()[0] % FOLDS


def encoded(panel, lexical):
    base, full = features(panel.base, panel.ranks, lexical, len(panel.labels))
    other = np.concatenate(
        [
            np.take_along_axis(s, rank, axis=1)
            for s, rank in zip(panel.alternate, panel.ranks, strict=True)
        ]
    )
    other = ((other - other[:, :1]) / 5.0).astype(np.float32)[..., None]
    controls = np.concatenate((other, full[:, :, : len(panel.labels)]), axis=2)
    all_features = np.concatenate((other, full), axis=2)
    return {
        "joint-logits": (torch.from_numpy(base), torch.from_numpy(controls)),
        "joint-lexical": (torch.from_numpy(base), torch.from_numpy(all_features)),
    }


def training_data(rows, members, panel):
    vocabulary = {tag: i for i, tag in enumerate(panel.labels)}
    fold_ids = np.array(
        [fold(r, source) for r, source in zip(rows, members, strict=True)]
    )
    contexts = view(rows, panel.ranks)
    lexical = [None] * len(rows)
    for k in range(FOLDS):
        counts = tables(rows, np.flatnonzero(fold_ids != k), vocabulary, contexts)
        for i in np.flatnonzero(fold_ids == k):
            lexical[i] = evidence(contexts[i], panel.ranks[i], *counts)
    lookup = tables(rows, range(len(rows)), vocabulary, contexts)

    targets = targets_in_candidates(panel.ranks, panel.gold, vocabulary)
    sources = np.repeat(members, [len(row) for row in panel.gold])
    weights = np.zeros(len(targets), dtype=np.float32)
    eligible = {}
    for source, share in MIX.items():
        mask = (sources == source) & (targets >= 0)
        eligible[source] = int(mask.sum())
        check(eligible[source] > 0, f"source has no shortlist targets: {source}")
        weights[mask] = share / eligible[source]
    return encoded(panel, lexical), targets, weights, lookup, eligible


def inference_data(rows, lookup):
    panel = native(rows)
    contexts = view(rows, panel.ranks)
    lexical = [
        evidence(ctx, rank, *lookup)
        for ctx, rank in zip(contexts, panel.ranks, strict=True)
    ]
    text = payload(panel.words)
    release = predict(BINARY, MODELS["published"], "he", text, panel.gold)[0]
    return panel, encoded(panel, lexical), release


def rerank(panel, data, release, weights, threshold):
    margin, features = data
    return decode_scores(panel, margin + features @ weights, release, threshold)


def decode_scores(panel, values, release, threshold, incumbent=None):
    if incumbent is None:
        incumbent = torch.zeros(len(values), dtype=torch.long)
    choices = values.argmax(dim=1).numpy()
    gains = (
        values.max(dim=1).values - values.gather(1, incumbent[:, None]).squeeze(1)
    ).numpy()
    labels = np.asarray(panel.labels)
    out, start = [], 0
    for rank, actual in zip(panel.ranks, release, strict=True):
        end = start + len(rank)
        candidate = labels[rank[np.arange(len(rank)), choices[start:end]]]
        fallback = labels[rank[np.arange(len(rank)), incumbent[start:end].numpy()]]
        selected = np.where(gains[start:end] > threshold, candidate, fallback)
        out.append(np.where(labels[rank[:, 0]] == actual, selected, actual).tolist())
        start = end
    return out


def hits(gold, predicted):
    return sum(
        tag is not None and tag == chosen
        for row, guesses in zip(gold, predicted, strict=True)
        for tag, chosen in zip(row, guesses, strict=True)
    )


def select(train, tags, weights, development):
    baseline = {
        k: hits(panel.gold, release) for k, (panel, _, release) in development.items()
    }
    grid, selected = {}, {}
    for arm, features in train.items():
        best, choice = baseline["government"], None
        grid[arm] = []
        for penalty in PENALTIES:
            fitted = fit(features, tags, penalty, sample_weights=weights)
            for threshold in THRESHOLDS:
                counts = {
                    k: hits(
                        panel.gold, rerank(panel, data[arm], release, fitted, threshold)
                    )
                    for k, (panel, data, release) in development.items()
                }
                valid = all(counts[k] >= baseline[k] for k in ("modern", "historical"))
                grid[arm].append(
                    dict(
                        penalty=penalty,
                        threshold=threshold,
                        eligible=valid,
                        correct=counts,
                    )
                )
                if valid and counts["government"] > best:
                    best = counts["government"]
                    choice = dict(
                        penalty=penalty, threshold=threshold, weights=fitted.tolist()
                    )
        selected[arm] = choice
    return dict(baseline=baseline, grid=grid, selected=selected)


def evaluate(rows, lookup, selections):
    panel, data, release = inference_data(rows, lookup)
    text = payload(panel.words)
    alternate = predict(BINARY, MODELS["context"], "he", text, panel.gold)[0]
    vocab = {tag: i for i, tag in enumerate(panel.labels)}
    targets = targets_in_candidates(panel.ranks, panel.gold, vocab)
    predictions = {
        name: (
            release
            if setting is None
            else rerank(
                panel,
                data[name],
                release,
                torch.tensor(setting["weights"]),
                setting["threshold"],
            )
        )
        for name, setting in selections.items()
    }
    return dict(
        candidate_coverage=np.bincount(targets[targets >= 0], minlength=TOP)
        .cumsum()
        .tolist(),
        published=score(panel.gold, release),
        context=score(panel.gold, alternate),
        candidates={
            name: dict(
                score=score(panel.gold, guess),
                paired=compare(panel.gold, release, guess),
            )
            for name, guess in predictions.items()
        },
    )


def run():
    audit = read(SEAL)
    for name, expected in audit["projections"].items():
        check(
            digest(Path(name)) == expected, f"projection changed after sealing: {name}"
        )
    reported = read(DOCS / "context-validation.json")["native"]["models"]
    digests = {name: digest(path) for name, path in MODELS.items()}
    check(
        all(sha == reported[name] for name, sha in digests.items()),
        "unexpected Q8 files",
    )
    gov, provenance = government_partitions(GOVERNMENT)
    check(
        provenance["partitions"]
        == read(DOCS / "validation.json")["partitions"]["partitions"],
        "unexpected government split",
    )
    history, replay_source = replay()
    training = {
        "government": gov["train"],
        "modern": history["modern"],
        "historical": history["train"],
    }
    rows = [r for source in training.values() for r in source]
    members = [name for name, source in training.items() for _ in source]
    data, tags, weights, lookup, eligible = training_data(rows, members, native(rows))
    dev = {
        name: inference_data(part, lookup)
        for name, part in (
            ("government", gov["dev"]),
            ("modern", knesset_dev()),
            ("historical", history["dev"]),
        )
    }
    selection = select(data, tags, weights, dev)
    save(Path("he.mixed-reranker-selection.json"), selection)
    print(
        "selected",
        selection["baseline"],
        {
            k: None if v is None else (v["penalty"], v["threshold"])
            for k, v in selection["selected"].items()
        },
        flush=True,
    )

    heldout = oracle_panels()
    report = dict(
        audit=audit,
        models=digests,
        government_partitions=provenance["partitions"],
        replay=replay_source,
        train_eligible=eligible,
        train_weight_by_source=MIX,
        lexical_folds=FOLDS,
        selection=selection,
        panels={},
    )
    panels = {
        "research-abstracts": prepare(AUDIT, audit),
        "earlier-government": prepare(CONTEXT_AUDIT, read(CONTEXT_SEAL)),
        "107-document-government": prepare(RERANK_AUDIT, read(RERANK_SEAL)),
        **{k: heldout[k] for k in ("modern-knesset", "rashi-maharil", "postrab-misc")},
    }
    for name, part in panels.items():
        result = evaluate(part, lookup, selection["selected"])
        report["panels"][name] = result
        print(
            name,
            result["published"]["pos_correct"],
            {
                arm: stats["score"]["pos_correct"]
                for arm, stats in result["candidates"].items()
            },
            flush=True,
        )
    save(Path("he.mixed-reranker-validation.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("seal", "run"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.step == "seal":
        seal()
    else:
        run()


if __name__ == "__main__":
    main()
