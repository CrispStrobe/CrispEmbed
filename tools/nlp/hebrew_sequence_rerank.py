"""Fit and evaluate Hebrew POS transitions over frozen neural emissions."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval_v3 import score
from hebrew_clitic_prior import prepare
from hebrew_government_context import AUDIT as CONTEXT_AUDIT, SEAL as CONTEXT_SEAL
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rerank import save, seal_projection
from hebrew_mixed_rerank import (
    AUDIT as RESEARCH_AUDIT,
    DOCS,
    GOVERNMENT,
    MIX,
    MODELS,
    PROJECTION,
    RESERVATION,
    SEAL as RESEARCH_SEAL,
    decode_scores,
    hits,
    inference_data,
    native,
    replay,
    training_data,
)
from hebrew_neural_rerank import (
    ARM,
    AUDIT as PARLIAMENT_AUDIT,
    PRIOR as LINEAR_REPORT,
    SEAL as PARLIAMENT_SEAL,
    Residual,
    inputs,
    replay_exclusions,
    residual,
)
from hebrew_split_ceiling import oracle_panels
from paired_pos import compare
from report_refinement import check, digest, read

AUDIT = Path("he.government-web-test.jsonl")
SEAL = Path("he.government-web-seal.json")
NEURAL = Path("he.neural-reranker.pt")
NEURAL_REPORT = DOCS / "neural-reranker-validation.json"
SEED, EPOCHS, BATCH = 301231, 6, 48
LR, PENALTY = 0.023, 0.005
SCALES = (0.30, 0.65, 1.0, 1.5)
DECODERS = ("viterbi", "marginal")


def seal():
    receipt = seal_projection(
        (
            GOVERNMENT,
            RESERVATION,
            PROJECTION,
            Path("he.government-context.jsonl"),
            Path("he.government-research.jsonl"),
            Path("he.government-parliament.jsonl"),
            Path("he.government-web.jsonl"),
        ),
        (
            "reservation_sources",
            "reranker_audit_sources",
            "context_audit_sources",
            "research_audit_sources",
            "parliament_audit_sources",
            "web_audit_sources",
        ),
        AUDIT,
        60,
        extra_forms=replay_exclusions(),
    )
    receipt["full_iahlt_knesset_training_split"] = True
    save(SEAL, receipt)
    print("sealed web audit", receipt, flush=True)


@dataclass
class Batch:
    ranks: torch.Tensor
    emissions: torch.Tensor
    allowed: torch.Tensor
    lengths: torch.Tensor
    last: torch.Tensor
    weights: torch.Tensor
    normalizer: torch.Tensor


def batches(panel, scores, positions, weights):
    length = [len(r) for r in panel.ranks]
    offset = np.cumsum([0, *length])
    order = sorted(range(len(length)), key=length.__getitem__, reverse=True)
    for begin in range(0, len(order), BATCH):
        members = order[begin : begin + BATCH]
        shapes = (len(members), length[members[0]], scores.shape[1])
        emissions = torch.zeros(shapes)
        ranks = torch.zeros(shapes, dtype=torch.long)
        allowed = torch.ones(shapes, dtype=torch.bool)
        totals, importance = [], []
        for batch, i in enumerate(members):
            start, end = offset[i], offset[i + 1]
            n = length[i]
            target = positions[start:end]
            observed = target >= 0
            ranks[batch, :n] = torch.from_numpy(panel.ranks[i])
            emissions[batch, :n] = scores[start:end]
            allowed[batch, :n] = torch.from_numpy(
                (~observed[:, None])
                | (np.arange(shapes[2])[None, :] == target[:, None])
            )
            totals.append(int(observed.sum()))
            importance.append(float(weights[start:end].max()))
        rate = torch.tensor(importance)
        norm = rate @ torch.tensor(totals, dtype=rate.dtype)
        if norm > 0:
            lengths = torch.tensor([length[i] for i in members])
            last = ranks[torch.arange(len(members)), lengths - 1]
            yield Batch(ranks, emissions, allowed, lengths, last, rate, norm)


def partition(batch, transitions, emissions):
    boundary = transitions.shape[0] - 1
    ranks = batch.ranks
    forward = emissions[:, 0] + transitions[boundary, ranks[:, 0]]
    for t in range(1, ranks.shape[1]):
        edges = transitions[ranks[:, t - 1, :, None], ranks[:, t, None, :]]
        advanced = emissions[:, t] + torch.logsumexp(forward[:, :, None] + edges, dim=1)
        forward = torch.where((batch.lengths > t)[:, None], advanced, forward)
    return torch.logsumexp(forward + transitions[batch.last, boundary], dim=1)


def conditional_loss(batch, transitions):
    unrestricted = partition(batch, transitions, batch.emissions)
    allowed = batch.emissions.masked_fill(~batch.allowed, -torch.inf)
    observed = partition(batch, transitions, allowed)
    return ((unrestricted - observed) @ batch.weights) / batch.normalizer


def sequence_decode(emissions, ranks, transitions, decoder):
    boundary = transitions.shape[0] - 1
    start, end = transitions[boundary, ranks[0]], transitions[ranks[-1], boundary]
    edges = transitions[ranks[:-1, :, None], ranks[1:, None, :]]
    if decoder == "viterbi":
        score = emissions[0] + start
        previous = []
        for edge, row in zip(edges, emissions[1:], strict=True):
            candidates = score[:, None] + edge
            previous.append(candidates.argmax(axis=0))
            score = row + candidates.max(axis=0)
        tags = [int((score + end).argmax())]
        for pointers in reversed(previous):
            tags.append(int(pointers[tags[-1]]))
        return ranks[np.arange(len(ranks)), tags[::-1]]
    forward = np.empty_like(emissions)
    backward = np.empty_like(emissions)
    forward[0], backward[-1] = emissions[0] + start, end
    for i, edge in enumerate(edges):
        forward[i + 1] = emissions[i + 1] + np.logaddexp.reduce(
            forward[i, :, None] + edge, axis=0
        )
    for i in range(len(edges) - 1, -1, -1):
        backward[i] = np.logaddexp.reduce(
            edges[i] + emissions[i + 1] + backward[i + 1], axis=1
        )
    tags = (forward + backward).argmax(axis=1)
    return ranks[np.arange(len(ranks)), tags]


def predict(panel, emissions, published, transitions, decoder):
    before = decode_scores(panel, emissions, published, 0.0)
    if transitions is None:
        return before
    vocabulary = np.asarray(panel.labels)
    scores = emissions.numpy()
    result, start = [], 0
    for rank, actual, independent in zip(panel.ranks, published, before, strict=True):
        end = start + len(rank)
        if np.array_equal(vocabulary[rank[:, 0]], actual):
            tags = sequence_decode(scores[start:end], rank, transitions, decoder)
            result.append(vocabulary[tags].tolist())
        else:
            result.append(independent)
        start = end
    return result


def frozen(encoded, linear, models):
    baseline, features = inputs(encoded, linear)
    return baseline + residual(models, features)


def fit(train, classes, development):
    baseline, released = {}, {}
    for name, (panel, emissions, actual) in development.items():
        baseline[name] = hits(panel.gold, predict(panel, emissions, actual, None, None))
        released[name] = hits(panel.gold, actual)
    guards = {
        name: max(baseline[name], released[name]) for name in ("modern", "historical")
    }
    transitions = torch.zeros((classes + 1, classes + 1), requires_grad=True)
    optimizer = torch.optim.AdamW([transitions], lr=LR)
    generator = torch.Generator().manual_seed(SEED)
    best = dict.fromkeys(DECODERS, baseline["government"])
    choices = dict.fromkeys(DECODERS)
    parameters, grid = {}, []
    for epoch in range(1, EPOCHS + 1):
        for i in torch.randperm(len(train), generator=generator).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = (
                conditional_loss(train[i], transitions)
                + PENALTY * transitions.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([transitions], 3.0, error_if_nonfinite=True)
            optimizer.step()
        matrix = transitions.detach().numpy().copy()
        for decoder in DECODERS:
            for scale in SCALES:
                trial = matrix * scale
                counts = {
                    name: hits(
                        panel.gold, predict(panel, emissions, actual, trial, decoder)
                    )
                    for name, (panel, emissions, actual) in development.items()
                }
                valid = all(counts[name] >= limit for name, limit in guards.items())
                option = dict(
                    epoch=epoch,
                    scale=scale,
                    decoder=decoder,
                    eligible=valid,
                    correct=counts,
                )
                grid.append(option)
                if valid and counts["government"] > best[decoder]:
                    best[decoder] = counts["government"]
                    choices[decoder] = option
                    parameters[decoder] = trial
        print("epoch", epoch, "best eligible government", best, flush=True)
    return parameters, dict(
        neural=baseline,
        published=released,
        minimum_correct=guards,
        trials=grid,
        selected=choices,
    )


def measure(rows, lookup, linear, models, selected):
    panel, encoded, published = inference_data(rows, lookup)
    emissions = frozen(encoded, linear, models)
    independent = predict(panel, emissions, published, None, None)
    arms = {}
    for decoder in DECODERS:
        sequence = predict(panel, emissions, published, selected.get(decoder), decoder)
        arms[decoder] = dict(
            score=score(panel.gold, sequence),
            versus_neural=compare(panel.gold, independent, sequence),
            versus_published=compare(panel.gold, published, sequence),
        )
    return dict(
        published=score(panel.gold, published),
        neural=score(panel.gold, independent),
        arms=arms,
    )


def run():
    receipt = read(SEAL)
    for path, sha in receipt["projections"].items():
        check(digest(Path(path)) == sha, f"source changed after sealing: {path}")
    before, base = read(NEURAL_REPORT), read(LINEAR_REPORT)
    hashes = {name: digest(path) for name, path in MODELS.items()}
    check(hashes == before["models"] == base["models"], "unexpected native models")
    check(digest(NEURAL) == before["weights"], "unexpected neural residual weights")
    option = base["selection"]["selected"][ARM]
    check(
        option["threshold"] == before["selection"]["selected"]["threshold"] == 0.0,
        "unexpected independent decoding thresholds",
    )
    linear = torch.tensor(option["weights"])
    gov, partition = government_partitions(GOVERNMENT)
    check(
        partition["partitions"] == base["government_partitions"],
        "wrong government split",
    )
    history, replay_source = replay()
    check(replay_source == base["replay"], "wrong historical and Knesset splits")
    training = {
        "government": gov["train"],
        "modern": history["modern"],
        "historical": history["train"],
    }
    rows = [r for source in training.values() for r in source]
    sources = [name for name, source in training.items() for _ in source]
    panel = native(rows)
    encoded, targets, importance, lookup, eligible = training_data(rows, sources, panel)
    check(
        eligible == before["training"]["eligible"], "shortlist training targets changed"
    )
    models = [
        Residual(encoded[ARM][1].shape[2] + 1) for _ in before["training"]["seeds"]
    ]
    state = torch.load(NEURAL, map_location="cpu", weights_only=True)
    for model, weights in zip(models, state, strict=True):
        model.load_state_dict(weights)
    train = list(batches(panel, frozen(encoded, linear, models), targets, importance))
    development = {}
    for name, part in (
        ("government", gov["dev"]),
        ("modern", knesset_dev()),
        ("historical", history["dev"]),
    ):
        panel_dev, encoded_dev, released = inference_data(part, lookup)
        development[name] = (panel_dev, frozen(encoded_dev, linear, models), released)
    selected, selection = fit(train, len(panel.labels), development)
    check(
        selection["neural"] == before["selection"]["selected"]["correct"],
        "earlier neural development scores changed",
    )
    save(Path("he.sequence-reranker-selection.json"), selection)
    print("selected", selection["selected"], flush=True)

    originals = oracle_panels()
    report = dict(
        audit=receipt,
        models=hashes,
        neural_weights=before["weights"],
        neural_receipt=digest(NEURAL_REPORT),
        labels=panel.labels,
        selection=selection,
        parameters={key: matrix.tolist() for key, matrix in selected.items()},
        training=dict(
            eligible=eligible,
            mixture=MIX,
            seed=SEED,
            epochs=EPOCHS,
            batch_size=BATCH,
            learning_rate=LR,
            matrix_penalty=PENALTY,
            torch=str(torch.__version__),
        ),
        panels={},
    )
    cases = {
        "web-documents": prepare(AUDIT, receipt),
        "parliament-websites": prepare(PARLIAMENT_AUDIT, read(PARLIAMENT_SEAL)),
        "research-abstracts": prepare(RESEARCH_AUDIT, read(RESEARCH_SEAL)),
        "earlier-government": prepare(CONTEXT_AUDIT, read(CONTEXT_SEAL)),
        **{
            name: originals[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    for name, part in cases.items():
        result = measure(part, lookup, linear, models, selected)
        report["panels"][name] = result
        if name in before["panels"]:
            check(
                result["published"] == before["panels"][name]["published"]
                and result["neural"] == before["panels"][name]["nonlinear"],
                f"earlier neural evaluation changed: {name}",
            )
        print(
            name,
            result["neural"]["pos_correct"],
            {
                arm: stats["score"]["pos_correct"]
                for arm, stats in result["arms"].items()
            },
            flush=True,
        )
    save(Path("he.sequence-reranker-validation.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("seal", "run"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if args.step == "seal":
        seal()
    else:
        run()


if __name__ == "__main__":
    main()
