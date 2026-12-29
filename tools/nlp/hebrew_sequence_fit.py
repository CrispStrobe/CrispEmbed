"""Train matched Hebrew word-POS heads with independent and sequence objectives."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from hebrew_clitic_fit import examples, expansion, loss, pack
from hebrew_clitic_prior import prepare
from hebrew_paired_spelling_fit import written_positions
from report_refinement import V3, check, digest, read
from train_pos import Model

ARMS = ("sequence-local", "sequence-crf")
SEED, EPOCHS, SIZE = 291241, 7, 32
DEVICE = "cuda"


def decode(scores, values):
    transition = np.asarray(values["transition"])
    past = []
    best = scores[0] + np.asarray(values["start"])
    columns = np.arange(len(best))
    for row in scores[1:]:
        options = best[:, None] + transition
        last = options.argmax(0)
        past.append(last)
        best = row + options[last, columns]
    selected = [int(np.argmax(best + np.asarray(values["end"])))]
    for previous in reversed(past):
        selected.append(int(previous[selected[-1]]))
    return selected[::-1]


class WordCRF(torch.nn.Module):
    def __init__(self, tags):
        super().__init__()
        self.transition = torch.nn.Parameter(torch.zeros(tags, tags))
        self.start = torch.nn.Parameter(torch.zeros(tags))
        self.end = torch.nn.Parameter(torch.zeros(tags))

    def normalizer(self, emission, valid):
        last = self.start + emission[:, 0]
        for i in range(1, emission.shape[1]):
            step = torch.logsumexp(last.unsqueeze(-1) + self.transition, dim=1)
            step = step + emission[:, i]
            last = torch.where(valid[:, i, None], step, last)
        return torch.logsumexp(last + self.end, dim=-1)

    def loss(self, scores, targets, valid):
        known = (targets >= 4) & valid
        classes = torch.arange(scores.shape[-1], device=scores.device)
        blocked = known[:, :, None] & (targets[:, :, None] != classes + 4)
        constrained = scores.masked_fill(blocked, -1.0e4)
        nll = self.normalizer(scores, valid) - self.normalizer(constrained, valid)
        return nll.sum() / known.sum().clamp(min=1)

    def serial(self):
        return {
            key: value.detach().cpu().tolist()
            for key, value in self.state_dict().items()
        }


def projected(rows, split, vocabulary):
    result = []
    for row in rows:
        words = row[1]
        groups = split(words)
        for features in examples([row], lambda _: groups, (0,)):
            result.append((*features, written_positions(groups)))
    result.sort(key=lambda r: -len(r[0]))
    ordinary = [r[:3] for r in result]
    for i, (inputs, gold, parts) in enumerate(pack(ordinary, vocabulary, DEVICE, SIZE)):
        batch = result[i * SIZE : (i + 1) * SIZE]
        lengths = [len(row[3]) for row in batch]
        n = max(lengths)
        reps = torch.tensor(
            [
                r[3] + [0] * (n - length)
                for r, length in zip(batch, lengths, strict=True)
            ],
            device=DEVICE,
        )
        valid = torch.arange(n, device=DEVICE) < torch.tensor(
            lengths, device=DEVICE
        ).unsqueeze(-1)
        raw = gold.gather(1, reps).masked_fill(~valid, -100)
        yield inputs, reps, valid, lengths, raw, parts


def gather(scores, reps):
    return scores.gather(1, reps[:, :, None].expand(-1, -1, scores.size(-1)))


def objective(model, decoder, batch):
    inputs, reps, valid, _, gold, parts = batch
    scores = model(*inputs)[:, :, 4:]
    raw = gather(scores, reps)
    primary = decoder.loss(raw, gold, valid) if decoder is not None else loss(raw, gold)
    if (parts >= 4).any():
        primary = primary + 0.35 * loss(scores, parts)
    return primary


@torch.no_grad()
def accuracy(model, decoder, batches):
    model.eval()
    total = correct = local = 0
    values = decoder.serial() if decoder is not None else None
    for inputs, reps, _, lengths, gold, _ in batches:
        scores = gather(model(*inputs)[:, :, 4:], reps).cpu().numpy()
        targets = gold.cpu().numpy() - 4
        for logits, tags, n in zip(scores, targets, lengths, strict=True):
            labels = tags[:n]
            local_tags = logits[:n].argmax(axis=-1)
            path = np.asarray(decode(logits[:n], values)) if values else local_tags
            valid = labels >= 0
            total += int(np.sum(valid))
            correct += int(np.sum((labels == path) & valid))
            local += int(np.sum((labels == local_tags) & valid))
    return dict(correct=correct, local_correct=local, total=total)


def fit(arm, vocabulary, initial, library, history, dev, source):
    torch.manual_seed(SEED)
    sample = random.Random(SEED)
    model = Model(vocabulary).to(DEVICE)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    decoder = (
        WordCRF(len(vocabulary["upos"]) - 4).to(DEVICE)
        if arm == "sequence-crf"
        else None
    )
    params = list(model.parameters()) + (
        list(decoder.parameters()) if decoder is not None else []
    )
    groups = [{"params": model.parameters()}]
    if decoder is not None:
        groups.append({"params": decoder.parameters(), "lr": 0.002})
    opt = torch.optim.AdamW(groups, lr=0.00025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00004)
    folder = Path(arm)
    folder.mkdir()
    report = dict(
        arm=arm,
        epochs=EPOCHS,
        seed=SEED,
        source=source,
        modern_batches=len(library),
        historical_batches=len(history),
        history=[],
    )
    training_sha = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode()
    ).hexdigest()
    best = (-1, -1)
    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            order = list(range(len(library)))
            sample.shuffle(order)
            for i, idx in enumerate(order):
                opt.zero_grad(set_to_none=True)
                value = objective(model, decoder, library[idx])
                if i % 3 == 0:
                    value = value + 0.40 * objective(
                        model, decoder, history[(epoch + i // 3) % len(history)]
                    )
                value.backward()
                torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
        stats = accuracy(model, decoder, dev)
        report["history"].append(stats)
        print(arm, epoch, stats, flush=True)
        criterion = stats["correct"], stats["local_correct"]
        if criterion > best:
            best = criterion
            report["selected_epoch"] = epoch
            path = folder / "final.pt"
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    source=training_sha,
                    parent=source["parent"],
                    epoch=epoch,
                ),
                path,
            )
            report["weights"] = digest(path)
            if decoder is not None:
                transitions = folder / "transitions.json"
                transitions.write_text(json.dumps(decoder.serial(), indent=2) + "\n")
                report["transition_sha256"] = digest(transitions)
        (folder / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source = read(Path("he.specialist-source.json"))["partitions"]
    panels = {
        k: prepare(Path(f"he.specialist-{k}.jsonl"), source[k])
        for k in ("modern", "train", "dev")
    }
    ref = read(V3.parent / "distilled/distillation.json")["he"]
    parent, split = Path("he.soft.pt"), Path("he.split.pt")
    check(
        digest(parent) == ref["weights"] and digest(split) == ref["splitter"],
        "wrong Hebrew sequence reference inputs",
    )
    previous = torch.load(parent, map_location="cpu", weights_only=True)
    vocab, state = previous["vocab"], previous["model"]
    expand = expansion(split)
    library, history, dev = (
        list(projected(panels[name], expand, vocab))
        for name in ("modern", "train", "dev")
    )
    provenance = {
        "parent": ref["weights"],
        "splitter": ref["splitter"],
        "train": source["train"]["sha256"],
        "modern": source["modern"]["sha256"],
        "dev": source["dev"]["sha256"],
    }
    for arm in ARMS:
        fit(arm, vocab, state, library, history, dev, provenance)


if __name__ == "__main__":
    main()
