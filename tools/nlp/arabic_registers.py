"""Continue the Arabic POS model under matched sampling and auxiliary entity losses."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from arabic_entities import MASK, TARGETS
from context_pos import load_parent
from hq_arabic import NER_PINS
from refine_pos import component_row, projected
from replay_pos import update_average
from report_refinement import check, digest, read
from train_pos import batches
from train_split import load

ARMS = ("control", "entities", "modern", "joint")
EPOCHS = 4
BATCH = 48


def project_targets(groups, indices, tags):
    result = []
    for group, i, tag in zip(groups, indices, tags, strict=True):
        check(0 <= i < len(group), "invalid surface representative")
        row = [MASK] * len(group)
        row[i] = tag
        result.extend(row)
    return result


def examples(source, split, alignment):
    report = read(Path("alignment.json"))
    check(report["sha256"] == NER_PINS["train"] and digest(source) == report["pos"]
          and digest(alignment) == report["aligned"], "wrong input")
    expand = load(split)
    annotations = {}
    with alignment.open() as stream:
        for line in stream:
            i, labels = json.loads(line)
            check(i not in annotations, "duplicate annotation")
            annotations[i] = labels
    books, modern, dev = [], [], []
    counts = Counter()
    with source.open() as stream:
        for i, line in enumerate(stream):
            part, domain, forms, groups, reps, tags, *extra = json.loads(line)
            if part == "test":
                continue
            if part == "dev":
                dev.append(projected(forms, tags, expand))
                continue
            check(part == "train", "unknown partition")
            is_modern = domain == "iahlt-ar"
            entities = annotations.pop(i) if is_modern else [MASK] * len(forms)
            (parts,) = extra
            x, y = component_row(groups, reps, tags, parts)
            targets = project_targets(groups, reps, entities)
            check(len(x) == len(y) == len(targets), "misaligned targets")
            if len(x) > 512 or max(map(len, x)) > 512:
                counts["over_limit"] += 1
                continue
            (modern if is_modern else books).append((x, y, targets))
            counts["modern" if is_modern else "books"] += len(forms)
    check(not annotations and books and modern and dev, "incomplete partition")
    for group in (books, modern, dev):
        group.sort(key=lambda r: -len(r[0]))
    return books, modern, dev, counts


def pack(rows, vocab):
    xy = [(x, y) for x, y, _ in rows]
    for i, (inputs, tags) in enumerate(batches(xy, vocab, "cuda", BATCH)):
        labels = [r[2] + [MASK] * (tags.shape[1] - len(r[2]))
                  for r in rows[i * BATCH:(i + 1) * BATCH]]
        yield inputs, tags, torch.tensor(labels, device="cuda")


def schedule(books, modern, boost, epochs, seed):
    # Every pass has the same number of updates. A boost changes the mix only.
    total = len(books) + len(modern)
    news = round(total * 0.9) if boost else len(modern)
    rng = random.Random(seed)

    def cycle(items):
        items = list(items)
        while True:
            rng.shuffle(items)
            yield from items

    history, contemporary = cycle(books), cycle(modern)
    for _ in range(epochs):
        order = [True] * news + [False] * (total - news)
        rng.shuffle(order)
        yield [(flag, next(contemporary if flag else history)) for flag in order]


def entity_loss(logits, targets):
    flat = targets.flatten()
    losses = F.cross_entropy(logits.flatten(0, 1), flat, reduction="none")
    weights = (flat > 0).float() * 2 + (flat != MASK).float()
    return (losses * weights).sum() / weights.sum().clamp_min(1)


def fit(arm, seed, state, model, books, modern, dev, pins):
    out = Path(arm)
    out.mkdir()
    torch.manual_seed(seed)
    boost = arm in ("modern", "joint")
    aux = 0.25 if arm in ("entities", "joint") else 0
    net = copy.deepcopy(model)
    net.drop.p = 0.18
    mean = copy.deepcopy(net).eval()
    head = nn.Linear(net.upos_clf.in_features, len(TARGETS)).cuda()
    captured = []
    net.upos_hid.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=0.00045)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    report = dict(pins, arm=arm, seed=seed, auxiliary=aux, epochs=EPOCHS,
                  modern_updates=0, book_updates=0, dev=[])
    stream = schedule(books, modern, boost, EPOCHS, seed)
    net.train()
    for epoch in range(EPOCHS + 1):
        if epoch:
            for current, (x, y, z) in next(stream):
                report["modern_updates" if current else "book_updates"] += 1
                opt.zero_grad(set_to_none=True)
                scores = net(*x)
                hidden = captured.pop()
                loss = F.cross_entropy(scores.flatten(0, 1), y.flatten(), label_smoothing=0.015)
                if current and aux:
                    loss = loss + aux * entity_loss(head(hidden), z)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 3, error_if_nonfinite=True)
                opt.step()
            decay.step()
            update_average(mean, net, epoch)
        correct = total = 0
        with torch.inference_mode():
            for x, y in dev:
                pred = mean(*x)[..., 4:].argmax(-1) + 4
                correct += int((pred == y).sum())
                total += int((y >= 0).sum())
        report["dev"].append(correct)
        report["total"] = total
        print(arm, seed, epoch, correct, total, flush=True)
    path = out / "final.pt"
    torch.save(dict(state, model=mean.state_dict(), epoch=EPOCHS, parent=pins["parent"]), path)
    report["weights"] = digest(path)
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=271235)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source, split, parent, state, model = load_parent("ar")
    aligned = Path("ar.entities.jsonl")
    books, modern, dev, counts = examples(source, split, aligned)
    print("counts", counts, flush=True)
    vocab = state["vocab"]
    dev = list(batches(dev, vocab, "cuda"))
    books, modern = [list(pack(rows, vocab)) for rows in (books, modern)]
    pins = dict(parent=digest(parent), original=digest(source), splitter=digest(split),
                alignment=digest(aligned), counts=counts)
    for arm in args.arms:
        fit(arm, args.seed, state, model, books, modern, dev, pins)


if __name__ == "__main__":
    main()
