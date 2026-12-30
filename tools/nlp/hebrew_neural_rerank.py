"""Fit a small nonlinear residual over the mixed-source Hebrew POS ranker."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_spans import dataset
from eval_v3 import score
from hebrew_clitic_prior import prepare
from hebrew_government_context import AUDIT as CONTEXT_AUDIT, SEAL as CONTEXT_SEAL
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rerank import save, seal_projection, targets_in_candidates
from hebrew_mixed_rerank import (
    AUDIT as RESEARCH_AUDIT,
    DOCS,
    GOVERNMENT,
    MODELS,
    PROJECTION,
    RESERVATION,
    SEAL as RESEARCH_SEAL,
    TOP,
    decode_scores,
    hits,
    inference_data,
    native,
    oracle_panels,
    replay,
    training_data,
)
from paired_pos import compare
from prepare_ud import MANIFEST, read_pinned
from report_refinement import check, digest, read

ARM = "joint-lexical"
AUDIT = Path("he.government-parliament-test.jsonl")
SEAL = Path("he.government-parliament-seal.json")
PRIOR = DOCS / "mixed-reranker-validation.json"
SEEDS = (291229, 301230)
WIDTH, EPOCHS, BATCH = 48, 10, 512
LEARNING_RATE, DROPOUT, WEIGHT_DECAY = 0.003, 0.10, 0.01
THRESHOLDS = (1.0, 0.5, 0.25, 0.10, 0.0)


def replay_exclusions():
    replays, _ = replay()
    manifest = read(MANIFEST)["iahlt-knesset"]
    source = read_pinned(Path("data"), manifest["splits"]["train"])[".conllu"]
    return [r.forms for r in dataset(source)[0]] + [
        r[1] for rows in replays.values() for r in rows
    ]


def seal():
    receipt = seal_projection(
        (
            GOVERNMENT,
            RESERVATION,
            PROJECTION,
            Path("he.government-context.jsonl"),
            Path("he.government-research.jsonl"),
            Path("he.government-parliament.jsonl"),
        ),
        (
            "reservation_sources",
            "reranker_audit_sources",
            "context_audit_sources",
            "research_audit_sources",
            "parliament_audit_sources",
        ),
        AUDIT,
        80,
        extra_forms=replay_exclusions(),
    )
    receipt["full_iahlt_knesset_training_split"] = True
    save(SEAL, receipt)
    print("sealed parliament audit", receipt, flush=True)


class Residual(nn.Sequential):
    def __init__(self, feature_count):
        super().__init__(
            nn.Linear(feature_count, WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, 1),
        )
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


def inputs(encoded, weights):
    margins, lexical = encoded[ARM]
    return margins + lexical @ weights, torch.cat((margins[..., None], lexical), dim=2)


def correct(panel, values, release, threshold, incumbent=None):
    return hits(panel.gold, decode_scores(panel, values, release, threshold, incumbent))


@torch.inference_mode()
def residual(models, features):
    for model in models:
        model.eval()
    return torch.stack([model(features).squeeze(2) for model in models]).mean(0)


def fit(train, targets, importance, development, prior):
    base, features = inputs(train, prior)
    eligible = targets >= 0
    base, features = base[eligible], features[eligible]
    labels = torch.from_numpy(targets[eligible])
    weights = torch.from_numpy(importance[eligible])
    baseline, release_correct = {}, {}
    for name, (panel, linear, _, release) in development.items():
        baseline[name] = correct(panel, linear, release, 0.0)
        release_correct[name] = hits(panel.gold, release)
    guards = {
        name: max(baseline[name], release_correct[name])
        for name in ("modern", "historical")
    }

    models, optimizers, orders = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Residual(features.shape[2])
        models.append(model)
        optimizers.append(
            torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
        )
        orders.append(torch.Generator().manual_seed(seed))
    best, selected, chosen = baseline["government"], None, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        for model, optimizer, order, seed in zip(
            models, optimizers, orders, SEEDS, strict=True
        ):
            model.train()
            torch.manual_seed(seed + epoch)
            for batch in torch.randperm(len(labels), generator=order).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                scores = base[batch] + model(features[batch]).squeeze(2)
                loss = F.cross_entropy(scores, labels[batch], reduction="none")
                value = (loss * weights[batch]).sum() / weights[batch].sum()
                value.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                optimizer.step()

        scores = {
            name: linear + residual(models, vectors)
            for name, (_, linear, vectors, _) in development.items()
        }
        for threshold in THRESHOLDS:
            counts = {
                name: correct(panel, scores[name], release, threshold, linear.argmax(1))
                for name, (panel, linear, _, release) in development.items()
            }
            valid = all(counts[name] >= limit for name, limit in guards.items())
            trial = dict(
                epoch=epoch, threshold=threshold, eligible=valid, correct=counts
            )
            history.append(trial)
            if valid and counts["government"] > best:
                best = counts["government"]
                selected, chosen = trial, deepcopy(models)
        print("epoch", epoch, "best eligible government", best, flush=True)
    return chosen, dict(
        linear=baseline,
        published=release_correct,
        minimum_correct=guards,
        trials=history,
        selected=selected,
    )


def measure(rows, lookup, prior, models, decision):
    panel, encoded, published = inference_data(rows, lookup)
    base, features = inputs(encoded, prior)
    lexical = decode_scores(panel, base, published, 0.0)
    candidate = lexical
    if decision:
        candidate = decode_scores(
            panel,
            base + residual(models, features),
            published,
            decision["threshold"],
            base.argmax(1),
        )
    labels = {tag: i for i, tag in enumerate(panel.labels)}
    coverage = targets_in_candidates(panel.ranks, panel.gold, labels)
    return dict(
        published=score(panel.gold, published),
        linear=score(panel.gold, lexical),
        nonlinear=score(panel.gold, candidate),
        nonlinear_vs_linear=compare(panel.gold, lexical, candidate),
        nonlinear_vs_published=compare(panel.gold, published, candidate),
        shortlist_coverage=np.bincount(coverage[coverage >= 0], minlength=TOP)
        .cumsum()
        .tolist(),
    )


def run():
    receipt = read(SEAL)
    check(
        receipt == read(DOCS / "parliament-seal.json"), "parliament audit seal changed"
    )
    for path, sha in receipt["projections"].items():
        check(digest(Path(path)) == sha, f"source changed after sealing: {path}")
    old = read(PRIOR)
    hashes = {name: digest(path) for name, path in MODELS.items()}
    check(hashes == old["models"], "unexpected native models")
    linear = old["selection"]["selected"][ARM]
    check(linear["threshold"] == 0.0, "unexpected incumbent threshold")
    prior = torch.tensor(linear["weights"])
    gov, partition = government_partitions(GOVERNMENT)
    check(
        partition["partitions"] == old["government_partitions"],
        "unexpected government split",
    )
    history, replay_source = replay()
    check(replay_source == old["replay"], "unexpected replay split")
    training = {
        "government": gov["train"],
        "modern": history["modern"],
        "historical": history["train"],
    }
    rows = [r for source in training.values() for r in source]
    sources = [name for name, source in training.items() for _ in source]
    encoded, targets, importance, lookup, eligible = training_data(
        rows, sources, native(rows)
    )
    check(eligible == old["train_eligible"], "shortlist training targets changed")
    development = {}
    for name, part in (
        ("government", gov["dev"]),
        ("modern", knesset_dev()),
        ("historical", history["dev"]),
    ):
        panel, features, release = inference_data(part, lookup)
        development[name] = (panel, *inputs(features, prior), release)
    models, selection = fit(encoded, targets, importance, development, prior)
    check(
        selection["linear"] == {"government": 7105, "modern": 3854, "historical": 207},
        "previous development results changed",
    )
    save(Path("he.neural-reranker-selection.json"), selection)
    print("selected", selection["selected"], flush=True)
    checkpoint = None
    if models:
        path = Path("he.neural-reranker.pt")
        torch.save([m.state_dict() for m in models], path)
        checkpoint = digest(path)

    originals = oracle_panels()
    report = dict(
        audit=receipt,
        models=hashes,
        linear_receipt=digest(PRIOR),
        selection=selection,
        weights=checkpoint,
        training=dict(
            eligible=eligible,
            seeds=SEEDS,
            epochs=EPOCHS,
            width=WIDTH,
            batch_size=BATCH,
            learning_rate=LEARNING_RATE,
            dropout=DROPOUT,
            weight_decay=WEIGHT_DECAY,
            torch=str(torch.__version__),
        ),
        panels={},
    )
    panels = {
        "parliament-websites": prepare(AUDIT, receipt),
        "research-abstracts": prepare(RESEARCH_AUDIT, read(RESEARCH_SEAL)),
        "earlier-government": prepare(CONTEXT_AUDIT, read(CONTEXT_SEAL)),
        **{
            name: originals[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    for name, part in panels.items():
        result = measure(part, lookup, prior, models, selection["selected"])
        report["panels"][name] = result
        if name in old["panels"]:
            expected = old["panels"][name]
            check(
                result["published"] == expected["published"]
                and result["linear"] == expected["candidates"][ARM]["score"],
                f"prior predictions changed on {name}",
            )
        print(
            name,
            {k: result[k]["pos_correct"] for k in ("published", "linear", "nonlinear")},
            flush=True,
        )
    save(Path("he.neural-reranker-validation.json"), report)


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
