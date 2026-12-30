"""Fit focused Hebrew POS corrections with and without nearby token context."""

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
from hebrew_expanded_source import write_partition
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rerank import save
from hebrew_historical_source import bare, exclusions, fingerprints
from hebrew_historical_transfer import original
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
from hebrew_neural_rerank import (
    ARM,
    PRIOR as LINEAR_REPORT,
    Residual,
    inputs,
    replay_exclusions,
    residual,
)
from hebrew_sequence_rerank import AUDIT as WEB_AUDIT, SEAL as WEB_SEAL
from hebrew_split_ceiling import oracle_panels
from paired_pos import compare
from report_refinement import check, digest, read

AUDIT = Path("he.wiki-test.jsonl")
SEAL = Path("he.wiki-seal.json")
NEURAL = Path("he.neural-reranker.pt")
PREVIOUS = DOCS / "neural-reranker-validation.json"
FOCUS = ("ADJ", "NOUN", "VERB")
ARMS = ("local", "window")
OFFSETS = (-2, -1, 1, 2)
SEED, EPOCHS, BATCH, WIDTH = 301232, 8, 384, 64
LR, DROP = 0.002, 0.15
THRESHOLDS = (0.75, 0.35, 0.15, 0.0)


def wiki_projection(pin, output, other_test=None):
    path = Path(pin["file"])
    check(
        pin["usage"] == "evaluation-only" and digest(path) == pin["sha256"],
        "unexpected Wiki input",
    )
    web = read(WEB_SEAL)
    check(web == read(DOCS / "web-seal.json"), "unexpected government audit")
    blocked = {k for forms in exclusions() for k in fingerprints(forms)}
    for _, _, keys in original():
        blocked.update(keys)
    for forms in replay_exclusions():
        blocked.update(fingerprints(forms))
    for name, sha in web["projections"].items():
        for row in prepare(Path(name), {"sha256": sha}):
            blocked.update(fingerprints(row[1]))
    other_works = set()
    if other_test:
        previous = Path(other_test["file"])
        check(digest(previous) == other_test["sha256"], "unexpected earlier Wiki test")
        for sentence in dataset(previous.read_text(encoding="utf-8"))[0]:
            other_works.add(sentence.work)
            blocked.update(fingerprints(sentence.forms))

    source = dataset(path.read_text(encoding="utf-8"))[0]
    kept, seen, works = [], set(), set()
    for i, sentence in enumerate(source):
        words = [bare(word) for word in sentence.forms]
        if sentence.work in other_works:
            continue
        if len(words) > 512 or any(w.split() != [w] for w in words):
            continue
        keys = tuple(fingerprints(words))
        if not (keys and keys[0] not in seen and blocked.isdisjoint(keys)):
            continue
        kept.append(
            [str(i), words, words, sentence.tags, sentence.tags, [None] * len(words)]
        )
        seen.add(keys[0])
        works.add(sentence.work)
    check(
        len(kept) >= 160 and len(works) >= 4 and None not in works,
        "too little disjoint Wiki evaluation",
    )
    return dict(
        source=pin,
        screened_against=web["projections"],
        projected_sentences=len(source),
        documents=len(works),
        sentences=len(kept),
        words=sum(len(r[1]) for r in kept),
        tags=sum(t is not None for r in kept for t in r[4]),
        sha256=write_partition(output, kept),
    )


def seal():
    receipt = wiki_projection(read(DOCS / "wiki-source.json"), AUDIT)
    save(SEAL, receipt)
    print("sealed Wiki audit", receipt, flush=True)


def neighbors(panel, values, ranks):
    probs = values.softmax(dim=1)
    posteriors = torch.zeros(len(values), len(panel.labels)).scatter_(1, ranks, probs)
    windows = []
    pos = 0
    for row in panel.ranks:
        end = pos + len(row)
        current = posteriors[pos:end]
        padded = F.pad(current, (0, 0, 2, 2))
        windows.append(
            torch.cat(
                [padded[shift + 2 : shift + 2 + len(row)] for shift in OFFSETS], dim=1
            )
        )
        pos = end
    return torch.cat(windows)


def encode(panel, encoded, linear, incumbent):
    base, features = inputs(encoded, linear)
    scores = base + residual(incumbent, features)
    ranks = torch.from_numpy(np.concatenate(panel.ranks))
    focus_ids = torch.tensor([panel.labels.index(tag) for tag in FOCUS])
    allowed = torch.isin(ranks, focus_ids)
    selected = scores.argmax(dim=1)
    active = allowed.gather(1, selected[:, None]).squeeze(1) & (allowed.sum(1) > 1)
    margins = scores - scores.max(dim=1, keepdim=True).values
    local = torch.cat((features, margins[..., None]), dim=2)
    window = neighbors(panel, scores, ranks)
    return (
        scores,
        selected,
        active,
        allowed,
        {
            "local": local,
            "window": torch.cat(
                (local, window[:, None, :].expand(-1, ranks.shape[1], -1)), dim=2
            ),
        },
    )


def adjusted_scores(prepared, arm, net, device):
    scores, _, active, allowed, tensors = prepared
    with torch.inference_mode():
        updated = scores.clone()
        delta = net(tensors[arm][active].to(device)).squeeze(2).cpu()
        updated[active] = (scores[active] + delta).masked_fill(
            ~allowed[active], -torch.inf
        )
    return updated


def train(prepared, positions, members, development, device):
    scores, _, active, allowed, tensors = prepared
    safe = np.maximum(positions, 0)
    chosen = (
        (positions >= 0) & active.numpy() & allowed[np.arange(len(safe)), safe].numpy()
    )
    gold = torch.from_numpy(positions[chosen]).to(device)
    logits = scores[chosen].to(device)
    mask = allowed[chosen].to(device)
    membership = np.asarray(members)[chosen]
    weights = np.zeros(len(membership), dtype=np.float32)
    eligible = {}
    for partition, share in MIX.items():
        subset = membership == partition
        eligible[partition] = int(subset.sum())
        check(eligible[partition] > 0, f"source has no ambiguous targets: {partition}")
        weights[subset] = share / eligible[partition]
    importance = torch.from_numpy(weights).to(device)
    baseline, released = {}, {}
    for name, (panel, data, release) in development.items():
        baseline[name] = hits(panel.gold, decode_scores(panel, data[0], release, 0.0))
        released[name] = hits(panel.gold, release)
    guards = {
        name: max(baseline[name], released[name]) for name in ("modern", "historical")
    }
    winners, trials, choices = {}, {}, {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        vectors = tensors[arm][chosen].to(device)
        model = nn.Sequential(
            nn.Linear(vectors.shape[2], WIDTH),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(WIDTH, 1),
        ).to(device)
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        generator = torch.Generator().manual_seed(SEED)
        best = baseline["government"]
        choices[arm], trials[arm] = None, []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for batch in torch.randperm(len(gold), generator=generator).split(BATCH):
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                adjusted = logits[batch] + model(vectors[batch]).squeeze(2)
                loss = F.cross_entropy(
                    adjusted.masked_fill(~mask[batch], -torch.inf),
                    gold[batch],
                    reduction="none",
                )
                (loss @ importance[batch] / importance[batch].sum()).backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                optimizer.step()

            model.eval()
            updates = {
                name: adjusted_scores(data, arm, model, device)
                for name, (_, data, _) in development.items()
            }
            for threshold in THRESHOLDS:
                counts = {
                    name: hits(
                        panel.gold,
                        decode_scores(
                            panel, updates[name], release, threshold, data[1]
                        ),
                    )
                    for name, (panel, data, release) in development.items()
                }
                valid = all(counts[name] >= limit for name, limit in guards.items())
                trial = dict(
                    epoch=epoch, threshold=threshold, eligible=valid, correct=counts
                )
                trials[arm].append(trial)
                if valid and counts["government"] > best:
                    best = counts["government"]
                    choices[arm] = trial
                    winners[arm] = deepcopy(model)
            print(arm, "epoch", epoch, "best eligible government", best, flush=True)
    return winners, dict(
        focused_training_examples=eligible,
        neural=baseline,
        published=released,
        minimum_correct=guards,
        trials=trials,
        selected=choices,
    )


def measure(rows, lookup, linear, incumbent, chosen, selection, device):
    panel, encoded, public = inference_data(rows, lookup)
    data = encode(panel, encoded, linear, incumbent)
    reference = decode_scores(panel, data[0], public, 0.0)
    out = {}
    for arm in ARMS:
        guess = reference
        if arm in chosen:
            updated = adjusted_scores(data, arm, chosen[arm], device)
            guess = decode_scores(
                panel, updated, public, selection[arm]["threshold"], data[1]
            )
        check(
            all(
                a == b or a in FOCUS and b in FOCUS
                for x, y in zip(reference, guess, strict=True)
                for a, b in zip(x, y, strict=True)
            ),
            "correction changed a tag outside the three-class focus",
        )
        out[arm] = dict(
            score=score(panel.gold, guess),
            versus_neural=compare(panel.gold, reference, guess),
            versus_published=compare(panel.gold, public, guess),
        )
    return dict(
        published=score(panel.gold, public),
        neural=score(panel.gold, reference),
        arms=out,
    )


def run(device):
    wiki = read(SEAL)
    check(wiki == read(DOCS / "wiki-seal.json"), "evaluation seal changed")
    old, source = read(PREVIOUS), read(LINEAR_REPORT)
    hashes = {name: digest(path) for name, path in MODELS.items()}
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
    encoded, targets, _, lookup, eligible = training_data(rows, members, panel)
    check(eligible == old["training"]["eligible"], "unexpected shortlist targets")
    state = torch.load(NEURAL, map_location="cpu", weights_only=True)
    incumbent = [
        Residual(encoded[ARM][1].shape[2] + 1) for _ in old["training"]["seeds"]
    ]
    for model, weights in zip(incumbent, state, strict=True):
        model.load_state_dict(weights)
    dev = {}
    for key, part in (
        ("government", government["dev"]),
        ("modern", knesset_dev()),
        ("historical", history["dev"]),
    ):
        p, e, public = inference_data(part, lookup)
        dev[key] = (p, encode(p, e, linear, incumbent), public)
    focus, selection = train(
        encode(panel, encoded, linear, incumbent),
        targets,
        np.repeat(members, [len(row) for row in panel.gold]),
        dev,
        device,
    )
    check(
        selection["neural"] == old["selection"]["selected"]["correct"],
        "prior development changed",
    )
    save(Path("he.token-context-selection.json"), selection)
    print("selected", selection["selected"], flush=True)
    checkpoints = {}
    for arm, model in focus.items():
        path = Path(f"he.token-context-{arm}.pt")
        torch.save(model.state_dict(), path)
        checkpoints[arm] = digest(path)

    earlier = read(DOCS / "sequence-reranker-validation.json")["panels"]
    controls = oracle_panels()
    report = dict(
        audit=wiki,
        source_models=hashes,
        neural=digest(NEURAL),
        checkpoints=checkpoints,
        selection=selection,
        training=dict(
            focus=FOCUS,
            offsets=OFFSETS,
            mixture=MIX,
            seed=SEED,
            epochs=EPOCHS,
            batch_size=BATCH,
            hidden_width=WIDTH,
            learning_rate=LR,
            dropout=DROP,
            torch=str(torch.__version__),
            device=(
                torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
            ),
        ),
        panels={},
    )
    panels = {
        "wiki-test": prepare(AUDIT, wiki),
        "web-documents": prepare(WEB_AUDIT, read(WEB_SEAL)),
        "research-abstracts": prepare(RESEARCH_AUDIT, read(RESEARCH_SEAL)),
        **{
            name: controls[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    for name, part in panels.items():
        scores = measure(
            part, lookup, linear, incumbent, focus, selection["selected"], device
        )
        report["panels"][name] = scores
        if name in earlier:
            check(
                all(scores[k] == earlier[name][k] for k in ("published", "neural")),
                f"existing benchmark changed: {name}",
            )
        print(
            name,
            scores["neural"]["pos_correct"],
            {k: v["score"]["pos_correct"] for k, v in scores["arms"].items()},
            flush=True,
        )
    save(Path("he.token-context-validation.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("seal", "run"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.step == "seal":
        seal()
    else:
        run(torch.device(args.device))


if __name__ == "__main__":
    main()
