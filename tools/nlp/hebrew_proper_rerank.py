"""Measure permissive name evidence for the Hebrew common/proper noun boundary."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_v3 import score
from hebrew_clitic_prior import prepare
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
from hebrew_modern_name_source import evidence, load
from hebrew_neural_rerank import ARM, PRIOR as LINEAR_REPORT, Residual, inputs, residual
from hebrew_sequence_rerank import AUDIT as WEB_AUDIT, SEAL as WEB_SEAL
from hebrew_split_ceiling import oracle_panels
from hebrew_token_context_rerank import (
    AUDIT as WIKI_TEST,
    SEAL as WIKI_TEST_SEAL,
    neighbors,
    wiki_projection,
)
from paired_pos import compare
from report_refinement import check, digest, read

AUDIT = Path("he.name-wiki-test.jsonl")
SEAL = Path("he.name-wiki-seal.json")
NAMES = DOCS / "proper-names.json"
NEURAL = Path("he.neural-reranker.pt")
PREVIOUS = DOCS / "neural-reranker-validation.json"
TAGS = ("NOUN", "PROPN")
ARMS = ("control", "gazetteer")
SEED, EPOCHS, BATCH, WIDTH = 301233, 10, 384, 48
LR, DROP = 0.002, 0.15
THRESHOLDS = (2.4, 1.4, 0.75, 0.35, 0.15, 0.0)


def seal():
    pin = read(DOCS / "wiki-name-source.json")
    earlier = read(DOCS / "wiki-source.json")
    receipt = wiki_projection(pin, AUDIT, other_test=earlier)
    receipt["disjoint_from_wiki_test"] = earlier["sha256"]
    receipt["gazetteer"] = digest(NAMES)
    save(SEAL, receipt)
    print("sealed name audit", receipt, flush=True)


def features(panel, encoded, linear, incumbent, names):
    base, lexical = inputs(encoded, linear)
    scores = base + residual(incumbent, lexical)
    ranks = torch.from_numpy(np.concatenate(panel.ranks))
    ids = torch.tensor([panel.labels.index(t) for t in TAGS])
    matches = ranks[..., None] == ids
    available = matches.any(dim=1)
    slots = matches.to(torch.int64).argmax(dim=1)
    selected = torch.where(
        available,
        scores.gather(1, slots),
        scores.min(dim=1, keepdims=True).values - 0.1,
    )
    gap = (selected[:, 1] - selected[:, 0]).clamp(-12.0, 12.0)
    candidate_features = lexical.gather(
        1, slots[..., None].expand(-1, -1, lexical.shape[2])
    )
    candidate_features = (candidate_features * available[..., None]).flatten(1)

    base_raw = (
        torch.from_numpy(np.concatenate(panel.base)[:, ids.numpy()]).float() / 5.0
    )
    context_raw = (
        torch.from_numpy(np.concatenate(panel.alternate)[:, ids.numpy()]).float() / 5.0
    )
    name = torch.from_numpy(
        np.concatenate([evidence(words, names) for words in panel.words])
    )
    local = torch.cat(
        (base_raw, context_raw, selected, available.float(), candidate_features), dim=1
    )
    control = torch.cat((local, neighbors(panel, scores, ranks)), dim=1)
    return (
        scores,
        gap,
        available,
        name,
        {
            "control": control,
            "gazetteer": torch.cat((control, name), dim=1),
        },
    )


def predict(before, nominal, thresholds, changed):
    corrected, offset = [], 0
    for row in before:
        n = len(row)
        values, eligible = nominal[offset : offset + n], changed[offset : offset + n]
        result = np.asarray(row, dtype=object)
        result[eligible & (values > thresholds)] = "PROPN"
        result[eligible & (values < -thresholds)] = "NOUN"
        corrected.append(result.tolist())
        offset += n
    return corrected


def eligible_predictions(panel, public, prepared):
    scores = prepared[0]
    before = decode_scores(panel, scores, public, 0.0)
    vocabulary = np.asarray(panel.labels)
    nominal = np.isin([tag for row in before for tag in row], TAGS)
    native = np.concatenate(
        [
            vocabulary[rank[:, 0]] == received
            for rank, received in zip(panel.ranks, public, strict=True)
        ]
    )
    return before, nominal & native


def conditional_scores(data, arm, model):
    _, gap, _, _, encoded = data
    with torch.inference_mode():
        return (gap + model(encoded[arm]).squeeze(1)).numpy()


def fit(panel, data, members, development):
    independent = decode_scores(
        panel,
        data[0],
        [list(np.asarray(panel.labels)[rank[:, 0]]) for rank in panel.ranks],
        0.0,
    )
    reference = np.asarray([str(t) for row in panel.gold for t in row])
    incumbent = np.asarray([t for row in independent for t in row])
    take = np.isin(reference, TAGS) & np.isin(incumbent, TAGS)
    labels = torch.from_numpy((reference[take] == "PROPN").astype(np.float32))
    gap = data[1][take]
    domains = np.asarray(members)[take]
    weights = np.zeros(len(labels), dtype=np.float32)
    eligible = {}
    for domain, share in MIX.items():
        eligible[domain] = {}
        for role, proportion in (("NOUN", 0.60), ("PROPN", 0.40)):
            mask = (domains == domain) & (reference[take] == role)
            count = int(mask.sum())
            check(count > 0, f"source has no {role} targets: {domain}")
            eligible[domain][role] = count
            weights[mask] = share * proportion / count
    importance = torch.from_numpy(weights)

    baseline, published = {}, {}
    for name, (dev, _, release, before, _) in development.items():
        baseline[name], published[name] = hits(dev.gold, before), hits(
            dev.gold, release
        )
    guards = {
        name: max(baseline[name], published[name]) for name in ("modern", "historical")
    }
    final, grid, choices = {}, {}, {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        vectors = data[-1][arm][take]
        model = nn.Sequential(
            nn.Linear(vectors.shape[1], WIDTH),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(WIDTH, 1),
        )
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        generator = torch.Generator().manual_seed(SEED)
        best = baseline["government"]
        grid[arm], choices[arm] = [], None
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for batch in torch.randperm(len(labels), generator=generator).split(BATCH):
                opt.zero_grad(set_to_none=True)
                values = gap[batch] + model(vectors[batch]).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(
                    values, labels[batch], reduction="none"
                )
                (loss @ importance[batch] / importance[batch].sum()).backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                opt.step()
            model.eval()
            scores = {
                name: conditional_scores(v[1], arm, model)
                for name, v in development.items()
            }
            for threshold in THRESHOLDS:
                counts = {
                    name: hits(
                        dev.gold, predict(before, scores[name], threshold, change)
                    )
                    for name, (dev, _, _, before, change) in development.items()
                }
                valid = all(counts[k] >= v for k, v in guards.items())
                option = dict(
                    epoch=epoch, threshold=threshold, eligible=valid, correct=counts
                )
                grid[arm].append(option)
                if valid and counts["government"] > best:
                    best = counts["government"]
                    choices[arm] = option
                    final[arm] = deepcopy(model)
        print(arm, "best eligible government", best, flush=True)
    return final, dict(
        training_examples=eligible,
        neural=baseline,
        published=published,
        minimum_correct=guards,
        trials=grid,
        selected=choices,
    )


def measure(rows, lookup, linear, incumbent, names, chosen, selection):
    panel, encoded, public = inference_data(rows, lookup)
    data = features(panel, encoded, linear, incumbent, names)
    before, change = eligible_predictions(panel, public, data)
    out = {}
    for arm in ARMS:
        after = before
        if arm in chosen:
            scores = conditional_scores(data, arm, chosen[arm])
            after = predict(before, scores, selection[arm]["threshold"], change)
        check(
            all(
                a == b or a in TAGS and b in TAGS
                for x, y in zip(before, after, strict=True)
                for a, b in zip(x, y, strict=True)
            ),
            "changed a label outside the nominal focus",
        )
        out[arm] = dict(
            score=score(panel.gold, after),
            versus_neural=compare(panel.gold, before, after),
            versus_published=compare(panel.gold, public, after),
        )
    targets = np.asarray([str(t) for row in panel.gold for t in row])
    names_present = data[3].any(dim=1).numpy()
    corp = {}
    for key in TAGS:
        mask = targets == key
        column = TAGS.index(key)
        corp[key] = dict(
            labels=int(mask.sum()),
            matched_names=int((mask & names_present).sum()),
            outside_prior_shortlist=int((mask & ~data[2][:, column].numpy()).sum()),
        )
    return dict(
        published=score(panel.gold, public),
        neural=score(panel.gold, before),
        name_evidence=corp,
        arms=out,
    )


def run():
    wiki = read(SEAL)
    check(
        wiki == read(DOCS / "wiki-name-seal.json")
        and digest(NAMES) == wiki["gazetteer"],
        "name audit or gazetteer seal changed",
    )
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
    rows = [r for part in training.values() for r in part]
    members = [k for k, part in training.items() for _ in part]
    panel = native(rows)
    encoded, _, _, lookup, eligible = training_data(rows, members, panel)
    check(eligible == old["training"]["eligible"], "unexpected shortlist targets")
    state = torch.load(NEURAL, map_location="cpu", weights_only=True)
    incumbent = [
        Residual(encoded[ARM][1].shape[2] + 1) for _ in old["training"]["seeds"]
    ]
    for model, weights in zip(incumbent, state, strict=True):
        model.load_state_dict(weights)
    names = load(NAMES)
    dev = {}
    for name, part in (
        ("government", government["dev"]),
        ("modern", knesset_dev()),
        ("historical", history["dev"]),
    ):
        p, e, public = inference_data(part, lookup)
        f = features(p, e, linear, incumbent, names)
        dev[name] = (p, f, public, *eligible_predictions(p, public, f))
    trained, selection = fit(
        panel,
        features(panel, encoded, linear, incumbent, names),
        np.repeat(members, [len(row) for row in panel.gold]),
        dev,
    )
    check(
        selection["neural"] == old["selection"]["selected"]["correct"],
        "prior development changed",
    )
    save(Path("he.proper-reranker-selection.json"), selection)
    print("selected", selection["selected"], flush=True)
    checkpoints = {}
    for arm, model in trained.items():
        path = Path(f"he.proper-reranker-{arm}.pt")
        torch.save(model.state_dict(), path)
        checkpoints[arm] = digest(path)

    older = read(DOCS / "token-context-validation.json")["panels"]
    controls = oracle_panels()
    report = dict(
        audit=wiki,
        source_models=hashes,
        neural=digest(NEURAL),
        checkpoints=checkpoints,
        selection=selection,
        training=dict(
            seed=SEED,
            epochs=EPOCHS,
            batch_size=BATCH,
            width=WIDTH,
            lr=LR,
            dropout=DROP,
            mixture=MIX,
            torch=str(torch.__version__),
        ),
        panels={},
    )
    panels = {
        "wiki-name-audit": prepare(AUDIT, wiki),
        "wiki-test": prepare(WIKI_TEST, read(WIKI_TEST_SEAL)),
        "web-documents": prepare(WEB_AUDIT, read(WEB_SEAL)),
        "research-abstracts": prepare(RESEARCH_AUDIT, read(RESEARCH_SEAL)),
        **{
            name: controls[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    for name, part in panels.items():
        scores = measure(
            part, lookup, linear, incumbent, names, trained, selection["selected"]
        )
        report["panels"][name] = scores
        if name in older:
            check(
                all(scores[k] == older[name][k] for k in ("published", "neural")),
                f"existing benchmark changed: {name}",
            )
        print(
            name,
            scores["neural"]["pos_correct"],
            {k: v["score"]["pos_correct"] for k, v in scores["arms"].items()},
            flush=True,
        )
    save(Path("he.proper-reranker-validation.json"), report)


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
