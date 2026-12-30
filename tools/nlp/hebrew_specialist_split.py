"""Measure and adapt the GGUF-compatible Hebrew splitter for historical prose."""

from collections import Counter
import json
from pathlib import Path
import random
import shutil

import torch

from hebrew_clitic_prior import prepare
from report_refinement import V3, check, digest, read
from train_split import IDENTITY, Classifier, decisions, edit, inputs, metrics

SEED, EPOCHS = 291240, 16
DEVICE = "cuda"


def views(rows):
    return [
        (r[1], [g[0] if g else None for g in r[5]], [g[3] if g else None for g in r[5]])
        for r in rows
    ]


def cell(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = Classifier(len(state["rules"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return state, model


def labels(rows):
    return [
        edit(word, tuple(parts), rep) if parts is not None else None
        for words, pieces, heads in rows
        for word, parts, rep in zip(words, pieces, heads, strict=True)
    ]


def score(model, rows, features, rules, margin, known):
    return metrics(rows, decisions(model, features), rules, margin, known)


def key(report):
    return report["correct"], report["same_parts"], report["precision"]


def adapt(original, training, replay, dev, known):
    torch.manual_seed(SEED)
    parent, init = cell(original, DEVICE)
    counts = Counter(labels(training))
    rules = list(parent["rules"])
    rules.extend(
        r
        for r, n in counts.most_common()
        if r is not None and r != IDENTITY and n >= 2 and r not in rules
    )
    model = Classifier(len(rules)).to(DEVICE)
    with torch.no_grad():
        model.lookup.weight.copy_(init.lookup.weight)
        n = len(parent["rules"])
        model.output.weight[:n].copy_(init.output.weight)
        model.output.bias[:n].copy_(init.output.bias)
        model.output.weight[n:].zero_()
        model.output.bias[n:].fill_(-2.0)
    index = {r: i for i, r in enumerate(rules)}
    train = inputs(training, DEVICE)
    train_label = torch.tensor(
        [index.get(r, -100) for r in labels(training)], device=DEVICE
    )
    rest = inputs(replay, DEVICE)
    rest_label = torch.tensor(
        [index.get(r, -100) for r in labels(replay)], device=DEVICE
    )
    active = (train_label >= 0).nonzero().flatten()
    modern_active = (rest_label >= 0).nonzero().flatten()
    check(
        len(active) > 500 and len(modern_active) > 500,
        "insufficient splitter supervision",
    )
    dx = inputs(dev, DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = active[torch.randperm(len(active), device=DEVICE)]
        for batch in order.split(256):
            controls = modern_active[
                torch.randint(len(modern_active), (len(batch),), device=DEVICE)
            ]
            opt.zero_grad(set_to_none=True)
            objective = torch.nn.functional.cross_entropy(
                model(train[batch]), train_label[batch]
            )
            objective = objective + 0.30 * torch.nn.functional.cross_entropy(
                model(rest[controls]), rest_label[controls]
            )
            objective.backward()
            opt.step()
        model.eval()
        guesses = decisions(model, dx)
        for margin in (0.0, 0.5, 1.0, 1.5, 2.0):
            report = metrics(dev, guesses, rules, margin, known)
            if best is None or key(report) > key(best["dev"]):
                best = dict(
                    rules=rules,
                    margin=margin,
                    epoch=epoch,
                    dev=report,
                    model={
                        n: p.detach().cpu().clone()
                        for n, p in model.state_dict().items()
                    },
                )
    path = Path("he.specialist-adapted.pt")
    torch.save(best, path)
    return path, dict(
        epoch=best["epoch"],
        margin=best["margin"],
        classes=len(rules),
        new_rules=len(rules) - len(parent["rules"]),
        dev=best["dev"],
    )


def main():
    torch.set_num_threads(2)
    receipt = read(Path("he.specialist-source.json"))
    parts = {
        k: prepare(Path(f"he.specialist-{k}.jsonl"), p)
        for k, p in receipt["partitions"].items()
    }
    training, dev, test = map(views, (parts["train"], parts["dev"], parts["test"]))
    known = {
        w for ws, groups, _ in training for w, g in zip(ws, groups, strict=True) if g
    }
    modern = Path("he.split.pt")
    biblical = Path("he.partial.pt")
    ref = read(V3.parent / "distilled/distillation.json")["he"]
    split = read(V3.parent / "hebrew-clitics/partial-validation.json")["export"]
    check(
        digest(modern) == ref["splitter"] and digest(biblical) == split["splitter"],
        "wrong inherited splitter",
    )
    replay = views(random.Random(SEED).sample(parts["modern"], 500))
    adapted, record = adapt(modern, training, replay, dev, known)
    files = {"modern": modern, "biblical": biblical, "adapted": adapted}
    panels = {}
    for name, path in files.items():
        state, model = cell(path, DEVICE)
        panels[name] = dict(
            sha256=digest(path),
            dev=score(
                model, dev, inputs(dev, DEVICE), state["rules"], state["margin"], known
            ),
        )
    selected = max(panels, key=lambda a: key(panels[a]["dev"]))
    # The test is only scored after the choice has been fixed on the development work.
    for name, path in files.items():
        state, model = cell(path, DEVICE)
        panels[name]["test"] = score(
            model, test, inputs(test, DEVICE), state["rules"], state["margin"], known
        )
    shutil.copyfile(files[selected], "he.specialist-split.pt")
    report = dict(
        selected=selected,
        sha256=digest(Path("he.specialist-split.pt")),
        adapted=record,
        split_inputs=receipt["partitions"],
        panels=panels,
    )
    Path("he.specialist-split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Selected specialist split",
        selected,
        {k: v["dev"] for k, v in panels.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
