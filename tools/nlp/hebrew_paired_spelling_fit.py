"""Continue Hebrew POS with a pointed teacher aligned to bare written words."""

import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from hebrew_clitic_fit import examples, expansion, loss, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_library_source import BOOKS
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import labels_from
from train_pos import Model, batches
from transfer_pos import keys

SEED, EPOCHS, SIZE = 291236, 2, 64
TEMPERATURE = 2.0
DEVICE = "cuda"


def written_positions(groups):
    positions, start = [], 0
    for parts, index in groups:
        positions.append(start + index)
        start += len(parts)
    return positions


def views(rows, old, partial):
    """Select matched verse pairs with changes, plus a fixed stable sample."""
    changed, unchanged = [], []
    for row in rows:
        prior = [old(row[col]) for col in (1, 2)]
        proposed = [partial(row[col]) for col in (1, 2)]
        target = changed if prior != proposed else unchanged
        target.append((row, prior[1], proposed))
    stable_count = min(len(unchanged), max(1, 12000 - len(changed)))
    stable = random.Random(SEED).sample(unchanged, stable_count)
    print(
        "Selected verse pairs",
        {"changed": len(changed), "unchanged": len(stable)},
        flush=True,
    )
    return changed + stable


@torch.no_grad()
def teaching(model, vocabulary, train):
    rows = []
    ids = {tag: i - 4 for i, tag in enumerate(vocabulary["upos"]) if i >= 4}
    for ref, groups, _ in train:
        projected = examples([ref], lambda _: groups, (1,))
        if projected:
            forms, labels, _ = projected[0]
            rows.append((forms, labels, ref[0], written_positions(groups), ref[4]))
    rows.sort(key=lambda row: -len(row[0]))
    model.eval()
    result = {}
    primary = [(row[0], row[1]) for row in rows]
    for index, (features, _) in enumerate(batches(primary, vocabulary, DEVICE, SIZE)):
        logits = model(*features)[:, :, 4:]
        for j, (_, _, name, positions, tags) in enumerate(
            rows[index * SIZE : (index + 1) * SIZE]
        ):
            scores = logits[j, positions]
            gold = torch.tensor([ids.get(tag, -100) for tag in tags], device=DEVICE)
            correct = torch.nonzero(scores.argmax(dim=-1) == gold).flatten()
            result[name] = (
                correct.cpu().tolist(),
                (scores.index_select(0, correct) / TEMPERATURE).softmax(dim=-1).cpu(),
            )
    return result


def library(train, teacher, vocabulary):
    rows = []
    for row, _, proposed in train:
        for i in (0, 1):
            group = proposed[i]
            positions = written_positions(group)
            for forms, primary, auxiliary in examples([row], lambda _: group, (i,)):
                indexes, probs = (
                    teacher.get(row[0], ([], None)) if i == 0 else ([], None)
                )
                rows.append(
                    (
                        forms,
                        primary,
                        auxiliary,
                        [positions[idx] for idx in indexes],
                        probs,
                    )
                )
    rows.sort(key=lambda row: -len(row[0]))
    main = [(forms, word, parts) for forms, word, parts, _, _ in rows]
    result = []
    for i, (inputs, word, auxiliary) in enumerate(pack(main, vocabulary, DEVICE, SIZE)):
        start = i * SIZE
        active = [
            (j, positions, teacher_probs)
            for j, (_, _, _, positions, teacher_probs) in enumerate(
                rows[start : start + SIZE]
            )
            if positions
        ]
        if active:
            offsets = [
                j * word.shape[1] + p for j, positions, _ in active for p in positions
            ]
            indexes = torch.tensor(offsets, device=DEVICE)
            probs = torch.cat([probs for _, _, probs in active]).to(DEVICE)
        else:
            indexes, probs = None, None
        result.append((inputs, word, auxiliary, indexes, probs))
    return result


def modern_rows(panels):
    path = Path("he.soft.jsonl")
    check(
        digest(path) == read(V3.parent / "distilled/distillation.json")["he"]["input"],
        "wrong modern replay",
    )
    excluded = {
        k for part in BOOKS.values() for row in panels[part] for k in keys(row[1])
    }
    rows = []
    with path.open(encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            if json.loads(line)[0] == "train":
                words, tags = labels_from(line)
                if excluded.isdisjoint(keys(words)):
                    rows.append([str(i), words, words, tags, tags, [None] * len(words)])
    return random.Random(SEED).sample(rows, 2400)


def fit(arm, vocabulary, initial, training, replay, development, source):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Model(vocabulary).to(DEVICE)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00003)
    class_weights = torch.ones(len(vocabulary["upos"]) - 4, device=DEVICE)
    class_weights[vocabulary["upos"].index("PROPN") - 4] = 1.4
    out = Path(arm)
    out.mkdir()
    best = (-1, -1)
    report = dict(
        arm=arm,
        epochs=EPOCHS,
        seed=SEED,
        temperature=TEMPERATURE,
        training_batches=len(training),
    )
    history = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            order = list(range(len(training)))
            rng.shuffle(order)
            for i in order:
                inputs, word, components, positions, target = training[i]
                opt.zero_grad(set_to_none=True)
                scores = model(*inputs)[:, :, 4:]
                objective = loss(scores, word, class_weights)
                if (components >= 4).any():
                    objective = objective + 0.35 * loss(scores, components)
                if arm == "paired-teacher" and positions is not None:
                    student = scores.flatten(0, 1).index_select(0, positions)
                    objective = objective + 0.5 * TEMPERATURE**2 * F.kl_div(
                        F.log_softmax(student / TEMPERATURE, dim=-1),
                        target,
                        reduction="batchmean",
                    )
                modern, labels, _ = replay[rng.randrange(len(replay))]
                objective = objective + 0.35 * loss(model(*modern)[:, :, 4:], labels)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                opt.step()
            scheduler.step()
        scores = measure(model, development)
        history.append(scores)
        print(arm, epoch, scores, flush=True)
        criterion = (
            sum(x["word_correct"] for x in scores.values()),
            sum(x["clitic_correct"] for x in scores.values()),
        )
        if criterion > best:
            best = criterion
            report["selected_epoch"] = epoch
            pin = hashlib.sha256((source + arm).encode()).hexdigest()
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    epoch=epoch,
                    parent=digest(Path("released.gguf")),
                    source=pin,
                ),
                out / "final.pt",
            )
        report["history"] = history
        report["weights"] = digest(out / "final.pt")
        (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    receipt = read(V3.parent / "hebrew-clitics/training.json")
    partial = read(Path("partial-pack.json"))
    for name, pin in (
        ("released.gguf", partial["base"]),
        ("final.pt", receipt["weights"]),
        ("he.clitics-split.pt", receipt["splitter"]),
        ("he.partial.pt", partial["splitter"]),
    ):
        check(digest(Path(name)) == pin, f"wrong source: {name}")
    source = read(Path("he.clitics-source.json"))["partitions"]
    panels = {
        p: prepare(Path(f"he.clitics-{p}.jsonl"), pin) for p, pin in source.items()
    }
    snapshot = torch.load("final.pt", map_location="cpu", weights_only=True)
    vocabulary, initial = snapshot["vocab"], snapshot["model"]
    old, candidate = [
        expansion(Path(p)) for p in ("he.clitics-split.pt", "he.partial.pt")
    ]
    train = views(panels["train"], old, candidate)
    teacher_model = Model(vocabulary).to(DEVICE)
    teacher_model.load_state_dict(initial)
    teacher = teaching(teacher_model, vocabulary, train)
    del teacher_model
    print(
        "Teacher-aligned words",
        sum(len(indices) for indices, _ in teacher.values()),
        flush=True,
    )
    training = library(train, teacher, vocabulary)
    del train, teacher
    replay = list(
        pack(examples(modern_rows(panels), candidate, (0,)), vocabulary, DEVICE, 48)
    )
    development = {
        style: list(
            pack(examples(panels["dev"], candidate, (i,)), vocabulary, DEVICE, 48)
        )
        for i, style in enumerate(("bare", "pointed"))
    }
    run_pin = source["train"]["sha256"] + partial["splitter"] + receipt["weights"]
    for arm in ("paired-control", "paired-teacher"):
        fit(arm, vocabulary, initial, training, replay, development, run_pin)


if __name__ == "__main__":
    main()
