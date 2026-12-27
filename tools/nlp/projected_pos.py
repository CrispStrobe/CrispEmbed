"""Fit the production split path with surface labels. Keep the parent as epoch zero."""

import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from refine_pos import projected, digest
from train_pos import Model, batches
from train_split import load


def main():
    seed = 281226
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)
    previous = Path(__file__).resolve().parents[2] / "docs/validation/nlp/followup"
    ref = json.loads((previous / "followup.json").read_text())["ar_refined"]
    rows = Path("ar.soft.jsonl")
    base = Path("ar.refined.pt")
    split = Path("ar.split.pt")
    pins = dict(input=digest(rows), weights=digest(base), splitter=digest(split))
    if any(ref[key] != value for key, value in pins.items()):
        raise ValueError("unexpected training inputs")
    expansion = load(split)
    partitions = {"train": [], "dev": []}
    for line in rows.open():
        part, _, words, _, _, tags, *_ = json.loads(line)
        if part == "test":
            continue
        x, y = projected(words, tags, expansion)
        if len(x) <= 512 and max(map(len, x)) <= 512:
            partitions[part].append((x, y))
    state = torch.load(base, map_location="cpu", weights_only=True)
    vocab = state["vocab"]
    model = Model(vocab).cuda()
    model.load_state_dict(state["model"])
    model.drop.p = 0.22
    train, dev = [
        list(batches(sorted(group, key=lambda row: -len(row[0])), vocab, "cuda"))
        for group in partitions.values()
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045)
    epochs = 5
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00005)
    report = dict(seed=seed, pins=pins, dev=[], selected=0)
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            random.shuffle(train)
            for x, y in train:
                opt.zero_grad(set_to_none=True)
                scores = model(*x)
                loss = F.cross_entropy(
                    scores.flatten(0, 1), y.flatten(), label_smoothing=0.025
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3, error_if_nonfinite=True
                )
                opt.step()
            decay.step()
        model.eval()
        hits = total = 0
        with torch.no_grad():
            for x, y in dev:
                hits += int((model(*x).argmax(-1) == y).sum())
                total += int((y != -100).sum())
        if total != 28012 or (not epoch and hits != 24928):
            raise ValueError("development baseline mismatch")
        print(epoch, hits, total, flush=True)
        if epoch and hits > max(report["dev"]):
            report["selected"] = epoch
            torch.save(
                dict(
                    state, model=model.state_dict(), epoch=epoch, parent=pins["weights"]
                ),
                "ar.projected.pt",
            )
        report["dev"].append(hits)
    report["total"] = total
    Path("projected.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
