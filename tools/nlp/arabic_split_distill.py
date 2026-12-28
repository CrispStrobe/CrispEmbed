"""Measure whether a frozen tagger transfers across Arabic word expansions."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from context_pos import load_parent
from refine_pos import digest
from replay_pos import surface_row
from train_pos import SPECIAL, batches
from train_split import load

TEMPERATURE = 2.0
SEED = 281226


def project(forms, groups, reps, tags):
    words, labels, indices = [], [], []
    for group, index, tag in zip(groups, reps, tags, strict=True):
        if not 0 <= index < len(group):
            raise ValueError("invalid supplied representative")
        indices.append(len(words) + index)
        words.extend(group)
        labels.extend([tag if i == index else None for i in range(len(group))])
    if len(indices) != len(forms):
        raise ValueError("surface count differs")
    return (words, labels), indices


def usable(row):
    words, _ = row
    return bool(words) and len(words) <= 512 and max(map(len, words)) <= 512


def read_examples(path, expand):
    train, dev = [], []
    counts = Counter()
    with path.open(encoding="utf-8") as entries:
        for line in entries:
            partition, _, forms, groups, reps, tags, *_ = json.loads(line)
            if partition == "test":
                continue
            student, shifted = surface_row(forms, groups, reps, tags, expand)
            if not usable(student):
                counts[partition + "_skipped"] += 1
                continue
            if partition == "dev":
                dev.append(student)
                continue
            if partition != "train":
                raise ValueError("unexpected partition")
            supplied, from_rep = project(forms, groups, reps, tags)
            _, to_rep = expand(forms)
            changed = supplied[0] != student[0] or shifted
            counts["train_rows"] += 1
            counts["train_surfaces"] += len(forms)
            counts["changed_words"] += supplied[0] != student[0]
            counts["representative_only"] += shifted and supplied[0] == student[0]
            if changed and usable(supplied):
                teacher = (supplied, from_rep, list(to_rep), tags)
            else:
                teacher = None
                counts["teacher_over_limit"] += changed
            train.append((student, teacher))
    train.sort(key=lambda row: -len(row[0][0]))
    dev.sort(key=lambda row: -len(row[0]))
    return train, dev, counts


@torch.no_grad()
def cache_batches(rows, model, vocab, counts, batch_size=48):
    mapping = {tag: i - len(SPECIAL) for i, tag in enumerate(vocab["upos"])
               if tag not in SPECIAL}
    model.eval()
    student_batches = batches([student for student, _ in rows], vocab, "cuda", batch_size)
    cache = []
    for offset, (x, y) in enumerate(student_batches):
        chunk = rows[offset * batch_size:(offset + 1) * batch_size]
        changed = [(i, teacher) for i, (_, teacher) in enumerate(chunk) if teacher is not None]
        positions, soft = None, None
        if changed:
            changed.sort(key=lambda item: -len(item[1][0][0]))
            (tx, _), = batches([item[1][0] for item in changed], vocab, "cuda", batch_size)
            logits = model(*tx)[:, :, len(SPECIAL):]
            teacher_rows, teacher_reps, student_rows, student_reps, targets = [], [], [], [], []
            for teacher_row, (student_row, (_, before, after, tags)) in enumerate(changed):
                for left, right, tag in zip(before, after, tags, strict=True):
                    if tag not in mapping:
                        continue
                    teacher_rows.append(teacher_row)
                    teacher_reps.append(left)
                    student_rows.append(student_row)
                    student_reps.append(right)
                    targets.append(mapping[tag])
            if targets:
                source = logits[teacher_rows, teacher_reps]
                keep = source.argmax(-1) == torch.tensor(targets, device="cuda")
                index = torch.tensor([student_rows, student_reps], device="cuda")[:, keep]
                positions = index.unbind()
                soft = F.softmax(source[keep] / TEMPERATURE, dim=-1)
                counts["teacher_observed"] += len(targets)
                counts["teacher_agrees"] += len(soft)
        cache.append((x, y, positions, soft))
    return cache


@torch.no_grad()
def score(model, dev):
    model.eval()
    hits = total = 0
    for inputs, tags in dev:
        predictions = model(*inputs)[:, :, len(SPECIAL):].argmax(-1) + len(SPECIAL)
        hits += int((predictions == tags).sum())
        total += int((tags != -100).sum())
    return hits, total


def fit(name, frozen, state, train, dev, epochs, inputs):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = copy.deepcopy(frozen)
    model.drop.p = 0.18
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    folder = Path(name)
    folder.mkdir()
    baseline, total = score(model, dev)
    history = [baseline]
    order = list(range(len(train)))
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(order)
        for index in order:
            x, y, positions, soft = train[index]
            opt.zero_grad(set_to_none=True)
            logits = model(*x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
            loss = loss / (y != -100).sum().clamp_min(1)
            if name == "split-distill" and soft is not None and len(soft):
                visible = logits[positions][:, len(SPECIAL):] / TEMPERATURE
                loss = loss + 0.5 * TEMPERATURE ** 2 * F.kl_div(
                    F.log_softmax(visible, dim=-1), soft, reduction="batchmean"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        hits, _ = score(model, dev)
        history.append(hits)
        print(name, epoch, hits, total, flush=True)
    checkpoint = folder / "final.pt"
    torch.save(dict(state, model={k: v.cpu() for k, v in model.state_dict().items()},
                    epoch=epochs, parent=inputs["parent"]), checkpoint)
    result = dict(inputs, arm=name, steps=len(train)*epochs, epochs=epochs, dev=history,
                  total=total, seed=SEED, weights=digest(checkpoint))
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(1)
    source, split, parent, state, model = load_parent("ar")
    train, dev, counts = read_examples(source, load(split))
    vocab = state["vocab"]
    train = cache_batches(train, model, vocab, counts)
    dev = list(batches(dev, vocab, "cuda"))
    if not counts["teacher_agrees"] or not train or not dev:
        raise ValueError("empty Arabic experiment")
    print(dict(counts), flush=True)
    inputs = dict(source=digest(source), splitter=digest(split), parent=digest(parent), counts=counts)
    for name in ("split-control", "split-distill"):
        fit(name, model, state, train, dev, args.epochs, inputs)


if __name__ == "__main__":
    main()
