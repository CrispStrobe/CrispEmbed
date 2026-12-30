"""Measure post-Rabbinic gold POS replay against a matched Biblical replay."""

import hashlib
import json
from pathlib import Path
import random

import torch

from hebrew_clitic_fit import examples, expansion, loss, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_paired_spelling_fit import modern_rows
from report_refinement import V3, check, digest, read
from train_pos import Model

SEED, EPOCHS, SIZE = 291238, 4, 64
DEVICE = "cuda"
ARMS = ("historical-control", "historical-biblical", "historical-postrab")


def match_lengths(verses, candidates):
    # Match written sentence lengths one for one, with ties in a fixed order.
    result = []
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    for row in verses:
        length = len(row[1])
        i = min(
            range(len(candidates)), key=lambda j: abs(length - len(candidates[j][1]))
        )
        result.append(candidates.pop(i))
    return result


def supervised_loss(model, batch, weights):
    inputs, word, parts = batch
    scores = model(*inputs)[:, :, 4:]
    objective = loss(scores, word, weights)
    if (parts >= 4).any():
        objective = objective + 0.35 * loss(scores, parts)
    return objective


def fit(arm, vocabulary, initial, library, replay, extra, dev, source):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Model(vocabulary).to(DEVICE)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    opt = torch.optim.AdamW(model.parameters(), lr=0.00022)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00004)
    classes = torch.ones(len(vocabulary["upos"]) - 4, device=DEVICE)
    classes[vocabulary["upos"].index("PROPN") - 4] = 1.4
    path = Path(arm)
    path.mkdir()
    report = dict(
        arm=arm,
        epochs=EPOCHS,
        seed=SEED,
        source=source,
        replay_weight=0.25 if extra else 0,
        replay_batches=len(extra),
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
            rng.shuffle(order)
            for step, i in enumerate(order):
                opt.zero_grad(set_to_none=True)
                objective = supervised_loss(model, library[i], classes)
                features, pos, _ = replay[rng.randrange(len(replay))]
                objective = objective + 0.35 * loss(model(*features)[:, :, 4:], pos)
                if extra and step % 16 == 0:
                    row = extra[(epoch * len(order) + step // 16) % len(extra)]
                    # Keep regular training and modern replay dropout draws matched.
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        historical = supervised_loss(model, row, classes)
                    objective = objective + 0.25 * historical
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                opt.step()
            schedule.step()
        scores = measure(model, dev)
        report["history"].append(scores)
        print(arm, epoch, scores, flush=True)
        bare, pointed = (scores[style]["word_correct"] for style in ("bare", "pointed"))
        criterion = (2 * bare + pointed, bare)
        if criterion > best:
            best = criterion
            report["selected_epoch"] = epoch
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    source=training_sha,
                    parent=source["parent"],
                    epoch=epoch,
                ),
                path / "final.pt",
            )
            report["weights"] = digest(path / "final.pt")
        (path / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model_docs = V3.parent / "hebrew-clitics"
    partial = read(model_docs / "partial-validation.json")["export"]
    check(
        digest(Path("final.pt")) == read(model_docs / "training.json")["weights"],
        "wrong POS checkpoint",
    )
    check(digest(Path("he.partial.pt")) == partial["splitter"], "wrong splitter")
    manifest = read(model_docs / "source.json")["partitions"]
    panels = {k: prepare(Path(f"he.clitics-{k}.jsonl"), p) for k, p in manifest.items()}
    new = read(Path("he.historical-source.json"))["partitions"]["train"]
    historical = prepare(Path("he.historical-train.jsonl"), new)
    snapshot = torch.load("final.pt", map_location="cpu", weights_only=True)
    vocab, initial = snapshot["vocab"], snapshot["model"]
    split = expansion(Path("he.partial.pt"))
    chosen = random.Random(SEED).sample(panels["train"], 12000)
    chosen_ids = {row[0] for row in chosen}
    candidates = [
        row for row in panels["train"] if row[0] not in chosen_ids and any(row[4])
    ]
    extra_bible = match_lengths(historical, candidates)
    library = list(pack(examples(chosen, split, (0, 1)), vocab, DEVICE, SIZE))
    replay = list(pack(examples(modern_rows(panels), split, (0,)), vocab, DEVICE, 48))
    additional = {
        ARMS[0]: [],
        ARMS[1]: list(pack(examples(extra_bible, split, (0,)), vocab, DEVICE, 24)),
        ARMS[2]: list(pack(examples(historical, split, (0,)), vocab, DEVICE, 24)),
    }
    dev = {
        style: list(pack(examples(panels["dev"], split, (i,)), vocab, DEVICE, 48))
        for i, style in enumerate(("bare", "pointed"))
    }
    provenance = {
        "parent": partial["base"],
        "splitter": partial["splitter"],
        "clitic_train": manifest["train"]["sha256"],
        "verses": len(chosen),
        "historical_train": new["sha256"],
        "extra_biblical_verses": [row[0] for row in extra_bible],
        "extra_biblical_words": sum(len(r[1]) for r in extra_bible),
        "extra_historical_verses": len(historical),
        "extra_historical_words": sum(len(r[1]) for r in historical),
        "steps": len(library),
        "modern_batches": len(replay),
        "device": DEVICE,
    }
    print(
        {k: v for k, v in provenance.items() if k != "extra_biblical_verses"},
        flush=True,
    )
    for arm in ARMS:
        fit(arm, vocab, initial, library, replay, additional[arm], dev, provenance)


if __name__ == "__main__":
    main()
