"""Continue the deployed Hebrew tagger with and without biblical stem supervision."""

import argparse
import copy
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from distill_pos import read_rows
from report_refinement import V3, check, digest, read
from train_pos import SPECIAL, batches
from train_split import load

ARMS = ("control", "biblical")
EPOCHS = 3
SEED = 281228
SUPPLEMENT_WEIGHT = 0.25


def biblical_rows(path, expand, spelling):
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            _, bare, pointed, tags = json.loads(line)
            surface = pointed if spelling == "pointed" else bare
            expanded, indices = expand(surface)
            labels = [None] * len(expanded)
            for i, tag in zip(indices, tags, strict=True):
                labels[i] = tag
            yield expanded, labels


def pack(rows, vocab):
    return list(batches(sorted(rows, key=lambda row: -len(row[0])), vocab, "cuda"))


def loss(model, x, y):
    losses = F.cross_entropy(model(*x).flatten(0, 1), y.flatten(), reduction="sum")
    return losses / (y != -100).sum().clamp_min(1)


@torch.no_grad()
def score(model, panels):
    model.eval()
    result = {}
    for name, dataset in panels.items():
        total = correct = 0
        for x, y in dataset:
            predicted = model(*x)[..., len(SPECIAL):].argmax(-1) + len(SPECIAL)
            correct += int((predicted == y).sum())
            total += int((y >= 0).sum())
        result[name] = dict(correct=correct, total=total)
    return result


def fit(name, frozen, vocab, training, extra, panels, inputs, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    extra_rng = random.Random(seed + 1)
    model = copy.deepcopy(frozen)
    model.drop.p = 0.18
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00005)
    order = list(range(len(training)))
    history = [score(model, panels)]
    supplements = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(order)
        for step, index in enumerate(order):
            opt.zero_grad(set_to_none=True)
            objective = loss(model, *training[index])
            if name == "biblical" and step % 4 == 0:
                # Restore dropout RNG so the next primary batch uses the same
                # random sequence in both runs.
                with torch.random.fork_rng(devices=[0]):
                    objective = objective + SUPPLEMENT_WEIGHT * loss(model, *extra_rng.choice(extra))
                supplements += 1
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        history.append(score(model, panels))
        print(name, epoch, history[-1], flush=True)
    folder = Path(name)
    folder.mkdir()
    path = folder / "final.pt"
    torch.save(dict(lang="he", vocab=vocab, source=inputs["sources"]["train"] if supplements
                    else inputs["source"], parent=inputs["released"],
                    model={k: v.cpu() for k, v in model.state_dict().items()}), path)
    result = dict(inputs, name=name, seed=seed, epochs=EPOCHS, primary_steps=len(order)*EPOCHS,
                  supplements=supplements, history=history, weights=digest(path))
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    released, source, split = Path("baseline/he.gguf"), Path("he.soft.jsonl"), Path("he.split.pt")
    manifest = read(V3.parents[3] / "examples/wasm-nlp/models.json")["he"]
    pins = read(V3.parent / "distilled/distillation.json")["he"]
    check(digest(released) == manifest["sha256"] and digest(source) == pins["input"]
          and digest(split) == pins["splitter"], "unexpected Hebrew release or input")
    biblical = read(Path("he.biblical-source.json"))
    paths = {part: Path(f"he.biblical-{part}.jsonl") for part in ("train", "dev")}
    for part, path in paths.items():
        check(digest(path) == biblical["sha256"][part], "wrong derived biblical input")
    vocab, model = model_from_gguf(gguf.GGUFReader(released))
    model.cuda().eval()
    expand = load(split)
    rows, dev = read_rows(source, expand)
    training = pack(rows, vocab)
    extra = [batch for style in ("bare", "pointed")
             for batch in pack(biblical_rows(paths["train"], expand, style), vocab)]
    panels = {"modern": pack(dev, vocab)}
    for style in ("bare", "pointed"):
        panels[style] = pack(biblical_rows(paths["dev"], expand, style), vocab)
    inputs = dict(released=digest(released), source=digest(source), splitter=digest(split),
                  sources=biblical["sha256"], main_batches=len(training), extra_batches=len(extra))
    print(len(training), len(extra), score(model, panels), flush=True)
    for name in ARMS:
        fit(name, model, vocab, training, extra, panels, inputs, args.seed)


if __name__ == "__main__":
    main()
