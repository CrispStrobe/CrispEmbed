"""Refine compact taggers with component targets and deployment-time splits."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from torch import nn

from train_pos import Model, batches
from train_split import load


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def projected(forms, tags, expand):
    words, indices = expand(forms) if expand else (forms, range(len(forms)))
    labels = [None] * len(words)
    for index, tag in zip(indices, tags, strict=True):
        labels[index] = tag
    return words, labels


def component_row(groups, indices, tags, components):
    words, labels = [], []
    for group, i, tag, parts in zip(groups, indices, tags, components, strict=True):
        if len(parts) != len(group) or not 0 <= i < len(group) or parts[i] != tag:
            raise ValueError("component alignment mismatch")
        words.extend(group)
        labels.extend(parts)
    return words, labels


def prepare(path, vocab, expand):
    train, dev, counts = [], [], Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        split, domain, forms, groups, indices, tags, *extra = json.loads(line)
        if split == "test":
            continue
        if split not in ("train", "dev") or not len(forms) == len(groups) == len(tags):
            raise ValueError("unexpected row")
        inference = projected(forms, tags, expand)
        if split == "dev":
            dev.append(inference)
            continue
        if expand and len(extra) != 1:
            raise ValueError("generate training data with --components")
        row = component_row(groups, indices, tags, extra[0]) if expand else inference
        if len(row[0]) > 512 or max(map(len, row[0])) > 512:
            counts["over_limit"] += 1
            continue
        if any(t not in vocab["upos"] for t in tags):
            raise ValueError("unrecognized training target")
        train.append(row)
        counts["surfaces"] += len(forms)
        counts["extra_labels"] += sum(t in vocab["upos"] for t in row[1]) - len(forms)
        # Rehearse actual split errors without assigning labels to unaligned pieces.
        if inference[0] != row[0] or domain == "iahlt-knesset":
            train.append(inference)
            counts["replays"] += 1
    if not train or not dev:
        raise ValueError("empty train or dev")
    for rows in train, dev:
        rows.sort(key=lambda row: -len(row[0]))
    return train, dev, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["ar", "fa", "he", "grc", "la"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=271226)
    args = parser.parse_args()
    lang = args.language
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = Path(f"{lang}.pos.pt")
    split = Path(f"{lang}.split.pt") if lang in ("ar", "he", "fa") else None
    data = Path(f"{lang}.components.jsonl" if split else f"{lang}.expand.jsonl")
    receipt = json.loads(Path(str(data) + ".receipt.json").read_text())
    if receipt["output_sha256"] != digest(data) or receipt["language"] != lang:
        raise ValueError("invalid input receipt")
    state = torch.load(base, map_location="cpu", weights_only=True)
    if state["lang"] != lang:
        raise ValueError("checkpoint language mismatch")
    vocab = state["vocab"]
    train, dev, counts = prepare(data, vocab, load(split) if split else None)
    model = Model(vocab).to(device)
    model.load_state_dict(state["model"])
    train = list(batches(train, vocab, device))
    dev = list(batches(dev, vocab, device))
    model.drop.p = 0.18
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0001)
    report = dict(
        language=lang,
        seed=args.seed,
        parent=digest(base),
        splitter=digest(split) if split else None,
        input=digest(data),
        counts=counts,
        dev=[],
    )
    best = -1
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            random.shuffle(train)
            for inputs, y in train:
                opt.zero_grad(set_to_none=True)
                scores = model(*inputs)
                loss = nn.functional.cross_entropy(scores.flatten(0, 1), y.flatten())
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.inference_mode():
            correct = total = 0
            for inputs, y in dev:
                pred = model(*inputs).argmax(-1)
                correct += int((pred == y).sum())
                total += int((y != -100).sum())
        report["dev"].append(dict(epoch=epoch, correct=correct, total=total))
        print(lang, epoch, correct, total, flush=True)
        if correct > best:
            best = correct
            report["selected"] = epoch
            if epoch:
                torch.save(
                    dict(
                        state,
                        model={k: v.cpu() for k, v in model.state_dict().items()},
                        parent=report["parent"],
                        source=report["input"],
                        epoch=epoch,
                    ),
                    f"{lang}.refined.pt",
                )
    Path(f"{lang}.refined.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
