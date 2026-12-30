"""Compare sentence-level Hebrew POS training with and without entity supervision."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_v3 import score
from hebrew_clitic_prior import prepare
from hebrew_entity_aux_source import AUDIT, SEAL, knesset_entities, seal
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rerank import save
from hebrew_mixed_rerank import (
    AUDIT as RESEARCH_AUDIT,
    DOCS,
    GOVERNMENT,
    MIX,
    MODELS,
    SEAL as RESEARCH_SEAL,
    decode_scores,
    hits,
    inference_data,
    native,
    replay,
    training_data,
)
from hebrew_neural_rerank import ARM, PRIOR as LINEAR_REPORT, Residual, inputs, residual
from hebrew_sequence_rerank import AUDIT as WEB_AUDIT, SEAL as WEB_SEAL
from hebrew_split_ceiling import oracle_panels
from hebrew_token_context_rerank import AUDIT as WIKI_TEST, SEAL as WIKI_TEST_SEAL
from paired_pos import compare
from prepare_ud import IGNORE
from report_refinement import check, digest, read

NEURAL = Path("he.neural-reranker.pt")
PREVIOUS = DOCS / "neural-reranker-validation.json"
ARMS = {"pos-only": 0.0, "pos-and-entities": 0.25}
SEED, EPOCHS, BATCH, WIDTH = 301234, 7, 24, 64
LR, DROP = 0.001, 0.12
THRESHOLDS = (1.0, 0.5, 0.2, 0.0)


class ContextModel(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.candidate = nn.Linear(feature_count + 1, WIDTH)
        self.context = nn.ModuleList(
            nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in (1, 2)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in self.context)
        self.adjust = nn.Linear(2 * WIDTH, 1)
        self.entity = nn.Linear(WIDTH, 4)
        self.dropout = nn.Dropout(DROP)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, vectors, emissions, valid):
        margins = (emissions - emissions.max(dim=2, keepdim=True).values).clamp_min(-12)
        candidates = F.gelu(
            self.candidate(torch.cat((vectors, margins[..., None]), dim=3))
        )
        weights = emissions.softmax(dim=2)[..., None]
        context = (candidates * weights).sum(dim=2) * valid[..., None]
        for layer, norm in zip(self.context, self.norms, strict=True):
            features = F.gelu(layer(context.transpose(1, 2)).transpose(1, 2))
            context = norm(context + self.dropout(features)) * valid[..., None]
        adjacent = context[:, :, None].expand(-1, -1, candidates.shape[2], -1)
        adjustment = self.adjust(self.dropout(torch.cat((candidates, adjacent), dim=3)))
        return emissions + adjustment.squeeze(3), self.entity(context)


@dataclass
class Batch:
    ids: list[int]
    lengths: list[int]
    features: torch.Tensor
    emissions: torch.Tensor
    valid: torch.Tensor
    tags: torch.Tensor
    weights: torch.Tensor
    entities: torch.Tensor


def batches(panel, features, scores, device, targets=None, weights=None, entities=None):
    sizes = [len(row) for row in panel.ranks]
    offset = np.cumsum([0, *sizes])
    order = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    for begin in range(0, len(order), BATCH):
        ids = order[begin : begin + BATCH]
        dims = (len(ids), sizes[ids[0]])
        vec = torch.zeros((*dims, *features.shape[1:]))
        values = torch.zeros((*dims, scores.shape[1]))
        mask = torch.zeros(dims, dtype=torch.bool)
        pos = torch.full(dims, IGNORE)
        weight = torch.zeros(dims)
        ner = torch.full(dims, IGNORE)
        lengths = [sizes[i] for i in ids]
        for j, (i, n) in enumerate(zip(ids, lengths, strict=True)):
            start, end = offset[i], offset[i + 1]
            vec[j, :n], values[j, :n], mask[j, :n] = (
                features[start:end],
                scores[start:end],
                True,
            )
            if targets is not None:
                gold = targets[start:end]
                pos[j, :n] = torch.from_numpy(np.where(gold >= 0, gold, IGNORE))
                weight[j, :n] = torch.from_numpy(weights[start:end])
                ner[j, :n] = torch.tensor(entities[i])
        yield Batch(
            ids, lengths, *(x.to(device) for x in (vec, values, mask, pos, weight, ner))
        )


def frozen(encoded, linear, incumbent):
    base, vectors = inputs(encoded, linear)
    return vectors, base + residual(incumbent, vectors)


@torch.inference_mode()
def model_scores(model, packed, count):
    model.eval()
    pos, entities = [None] * count, [None] * count
    for batch in packed:
        scores, names = model(batch.features, batch.emissions, batch.valid)
        scores, names = scores.cpu(), names.argmax(dim=2).cpu()
        for row, (i, n) in enumerate(zip(batch.ids, batch.lengths, strict=True)):
            pos[i], entities[i] = scores[row, :n], names[row, :n].tolist()
    return torch.cat(pos), entities


def fit(train, dev, feature_count, class_weights, device):
    baseline, released = {}, {}
    for name, (panel, emissions, public, _) in dev.items():
        baseline[name] = hits(panel.gold, decode_scores(panel, emissions, public, 0.0))
        released[name] = hits(panel.gold, public)
    guards = {
        name: max(baseline[name], released[name]) for name in ("modern", "historical")
    }
    selected, models, trials = {}, {}, {}
    for arm, auxiliary in ARMS.items():
        torch.manual_seed(SEED)
        model = ContextModel(feature_count).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        generator = torch.Generator().manual_seed(SEED)
        best = baseline["government"]
        selected[arm], trials[arm] = None, []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for i in torch.randperm(len(train), generator=generator).tolist():
                batch = train[i]
                opt.zero_grad(set_to_none=True)
                values, entities = model(batch.features, batch.emissions, batch.valid)
                primary = F.cross_entropy(
                    values.flatten(0, 1), batch.tags.flatten(), reduction="none"
                )
                loss = (
                    primary @ batch.weights.flatten()
                ) / batch.weights.sum().clamp_min(1e-8)
                if auxiliary:
                    y = batch.entities.flatten()
                    name_loss = F.cross_entropy(
                        entities.flatten(0, 1), y, weight=class_weights, reduction="sum"
                    )
                    denom = (
                        (class_weights[y.clamp_min(0)] * (y >= 0)).sum().clamp_min(1)
                    )
                    loss = loss + auxiliary * (name_loss / denom)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                opt.step()

            updates = {
                name: model_scores(model, items, len(panel.ranks))[0]
                for name, (panel, _, _, items) in dev.items()
            }
            for threshold in THRESHOLDS:
                counts = {
                    name: hits(
                        panel.gold,
                        decode_scores(
                            panel, updates[name], public, threshold, emissions.argmax(1)
                        ),
                    )
                    for name, (panel, emissions, public, _) in dev.items()
                }
                valid = all(counts[name] >= limit for name, limit in guards.items())
                option = dict(
                    epoch=epoch, threshold=threshold, eligible=valid, correct=counts
                )
                trials[arm].append(option)
                if valid and counts["government"] > best:
                    best = counts["government"]
                    selected[arm], models[arm] = option, deepcopy(model)
            print(arm, "epoch", epoch, "best eligible government", best, flush=True)
    return models, dict(
        neural=baseline,
        published=released,
        minimum_correct=guards,
        trials=trials,
        selected=selected,
    )


def entity_metrics(labels, predicted):
    match = reference = proposed = 0
    for row, guesses in zip(labels, predicted, strict=True):
        for tag, guess in zip(row, guesses, strict=True):
            if tag == IGNORE:
                continue
            reference += tag > 0
            proposed += guess > 0
            match += tag == guess and tag > 0
    return dict(
        correct=match,
        reference=reference,
        predicted=proposed,
        f1=2 * match / max(1, reference + proposed),
    )


def evaluate(
    rows, lookup, linear, incumbent, models, selection, device, entity_labels=None
):
    panel, encoded, public = inference_data(rows, lookup)
    vectors, emissions = frozen(encoded, linear, incumbent)
    independent = decode_scores(panel, emissions, public, 0.0)
    packed = list(batches(panel, vectors, emissions, device))
    result, outputs = {}, {}
    for arm in ARMS:
        decisions = independent
        entity = None
        if arm in models:
            updates, tags = model_scores(models[arm], packed, len(rows))
            decisions = decode_scores(
                panel, updates, public, selection[arm]["threshold"], emissions.argmax(1)
            )
            if arm == "pos-and-entities" and entity_labels is not None:
                entity = entity_metrics(entity_labels, tags)
        outputs[arm] = decisions
        result[arm] = dict(
            score=score(panel.gold, decisions),
            versus_neural=compare(panel.gold, independent, decisions),
            entity_types=entity,
        )
    return dict(
        published=score(panel.gold, public),
        neural=score(panel.gold, independent),
        arms=result,
        entity_auxiliary_effect=compare(
            panel.gold, outputs["pos-only"], outputs["pos-and-entities"]
        ),
    )


def run(device):
    wiki = read(SEAL)
    check(wiki == read(DOCS / "wiki-entity-seal.json"), "Wiki audit receipt changed")
    old, source = read(PREVIOUS), read(LINEAR_REPORT)
    hashes = {k: digest(v) for k, v in MODELS.items()}
    check(
        hashes == old["models"] == source["models"]
        and digest(NEURAL) == old["weights"],
        "unexpected frozen model files",
    )
    reference = source["selection"]["selected"][ARM]
    check(
        reference["threshold"] == old["selection"]["selected"]["threshold"] == 0.0,
        "unexpected model thresholds",
    )
    linear = torch.tensor(reference["weights"])
    government, train_pin = government_partitions(GOVERNMENT)
    check(
        train_pin["partitions"] == source["government_partitions"],
        "unexpected government split",
    )
    history, replay_pin = replay()
    check(replay_pin == source["replay"], "unexpected Knesset or historical split")
    training = {
        "government": government["train"],
        "modern": history["modern"],
        "historical": history["train"],
    }
    entity_train, annotation = knesset_entities(training["modern"], "train", "knesset/")
    rows = [r for part in training.values() for r in part]
    members = [k for k, part in training.items() for _ in part]
    gold_entity = [
        labels
        for name, part in training.items()
        for labels in (
            entity_train if name == "modern" else [[IGNORE] * len(r[1]) for r in part]
        )
    ]
    panel = native(rows)
    encoded, targets, importance, lookup, eligible = training_data(rows, members, panel)
    check(eligible == old["training"]["eligible"], "unexpected shortlist targets")
    state = torch.load(NEURAL, map_location="cpu", weights_only=True)
    incumbent = [
        Residual(encoded[ARM][1].shape[2] + 1) for _ in old["training"]["seeds"]
    ]
    for model, weights in zip(incumbent, state, strict=True):
        model.load_state_dict(weights)
    vectors, emissions = frozen(encoded, linear, incumbent)
    train = list(
        batches(panel, vectors, emissions, device, targets, importance, gold_entity)
    )
    counts = torch.tensor(
        list(annotation["type_counts"].values()), device=device
    ).float()
    class_weights = (counts.sum() / counts.clamp_min(1)).sqrt().clamp(max=12)
    dev = {}
    for name, part in (
        ("government", government["dev"]),
        ("modern", knesset_dev()),
        ("historical", history["dev"]),
    ):
        p, e, public = inference_data(part, lookup)
        f, y = frozen(e, linear, incumbent)
        dev[name] = (p, y, public, list(batches(p, f, y, device)))
    models, selection = fit(train, dev, vectors.shape[2], class_weights, device)
    check(
        selection["neural"] == old["selection"]["selected"]["correct"],
        "prior development changed",
    )
    save(Path("he.entity-aux-selection.json"), selection)
    print("selected", selection["selected"], flush=True)
    checkpoints = {}
    for name, model in models.items():
        path = Path(f"he.entity-aux-{name}.pt")
        torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, path)
        checkpoints[name] = digest(path)

    controls = oracle_panels()
    entity_test, annotation_test = knesset_entities(controls["modern-knesset"], "test")
    prior = read(DOCS / "token-context-validation.json")["panels"]
    report = dict(
        audit=wiki,
        source_models=hashes,
        neural=digest(NEURAL),
        checkpoints=checkpoints,
        selection=selection,
        training=dict(
            eligible=eligible,
            mixture=MIX,
            name_supervision=annotation,
            class_weights=class_weights.tolist(),
            seed=SEED,
            epochs=EPOCHS,
            batch_size=BATCH,
            hidden_width=WIDTH,
            lr=LR,
            dropout=DROP,
            auxiliary_weight=ARMS["pos-and-entities"],
            torch=str(torch.__version__),
            device=(
                torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
            ),
        ),
        entity_evaluation=annotation_test,
        panels={},
    )
    panels = {
        "wiki-entity-audit": prepare(AUDIT, wiki),
        "wiki-test": prepare(WIKI_TEST, read(WIKI_TEST_SEAL)),
        "web-documents": prepare(WEB_AUDIT, read(WEB_SEAL)),
        "research-abstracts": prepare(RESEARCH_AUDIT, read(RESEARCH_SEAL)),
        **{
            name: controls[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    for name, part in panels.items():
        labels = entity_test if name == "modern-knesset" else None
        scores = evaluate(
            part,
            lookup,
            linear,
            incumbent,
            models,
            selection["selected"],
            device,
            labels,
        )
        report["panels"][name] = scores
        if name in prior:
            check(
                all(scores[k] == prior[name][k] for k in ("published", "neural")),
                f"existing benchmark changed: {name}",
            )
        print(
            name,
            scores["neural"]["pos_correct"],
            {k: v["score"]["pos_correct"] for k, v in scores["arms"].items()},
            flush=True,
        )
    save(Path("he.entity-aux-validation.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("seal", "run"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.step == "seal":
        seal()
    else:
        torch.backends.cudnn.deterministic = True
        run(torch.device(args.device))


if __name__ == "__main__":
    main()
