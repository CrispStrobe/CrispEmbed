"""Measure contextual vowel supervision on POS with spelling-matched controls."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import torch

from eval_spans import dataset
from hebrew_clitic_fit import examples, expansion, loss, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_historical_source import bare
from hebrew_vowel_fit import Vowels, component_masks, pack_vowels
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from train_pos import Model

SEEDS = (291243, 291244)
ARMS = ("control", "vowels", "within-spelling-shuffle")
EPOCHS, SIZE = 6, 32
VOWEL = re.compile(r"[\u05b0-\u05bb\u05c7]")


def vowel_batches(path, split, vocabulary, device, seed):
    pointed = [json.loads(line)[1] for line in path.read_text().splitlines()]
    words = [[bare(word) for word in forms] for forms in pointed]
    occurrences = defaultdict(list)
    patterns = defaultdict(set)
    for i, sentence in enumerate(pointed):
        for j, form in enumerate(sentence):
            spelling = words[i][j]
            if len(spelling) >= 2 and VOWEL.search(form):
                occurrences[spelling].append((i, j))
                # Distinguish vowel placements. Dagesh and shin dots alone do not qualify.
                patterns[spelling].add(
                    "".join(c for c in form if c in spelling or VOWEL.match(c))
                )
    selected = {word for word, values in patterns.items() if len(values) >= 2}
    shuffled = [row.copy() for row in pointed]
    rng = random.Random(seed)
    for word in sorted(selected):
        positions = occurrences[word]
        values = [pointed[i][j] for i, j in positions]
        rng.shuffle(values)
        for (i, j), value in zip(positions, values, strict=True):
            shuffled[i][j] = value

    arms = {"vowels": [], "within-spelling-shuffle": []}
    labeled = 0
    for raw, source, control in zip(words, pointed, shuffled, strict=True):
        groups = split(raw)
        forms = [part for pieces, _ in groups for part in pieces]
        missing = [None] * len(forms)
        both = []
        for targets in (source, control):
            masks = []
            for word, form, (pieces, _) in zip(raw, targets, groups, strict=True):
                if word in selected:
                    masks.extend(component_masks(word, form, pieces))
                else:
                    masks.extend([[-1] * len(piece) for piece in pieces])
            both.append(masks)
        valid = sum(any(mark >= 0 for mark in part) for part in both[0])
        if valid:
            for arm, masks in zip(arms, both, strict=True):
                arms[arm].append((forms, missing, missing, masks))
            labeled += valid
    check(labeled >= 2000, "too few aligned ambiguous vowel targets")
    stats = dict(
        ambiguous_spellings=len(selected),
        passages=len(arms["vowels"]),
        labeled_components=labeled,
        shuffled_occurrences=sum(
            a != b
            for row, other in zip(pointed, shuffled, strict=True)
            for a, b in zip(row, other, strict=True)
        ),
    )
    batches = {
        arm: list(
            pack_vowels(
                sorted(rows, key=lambda row: -len(row[0])), vocabulary, device, 20
            )
        )
        for arm, rows in arms.items()
    }
    return batches, stats


def pos_loss(model, batch):
    features, word, parts = batch
    scores = model(*features)[:, :, 4:]
    value = loss(scores, word)
    if (parts >= 4).any():
        value = value + 0.35 * loss(scores, parts)
    return value


def fit(
    arm, vocabulary, initial, library, history, dev, unlabeled, source, seed, device
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Model(vocabulary).to(device)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    head = Vowels().to(device)
    params = [*model.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.00025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00004
    )
    folder = Path(f"context-vowel-{seed}-{arm}")
    folder.mkdir()
    report = dict(arm=arm, seed=seed, epochs=EPOCHS, source=source, history=[])
    training_sha = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode()
    ).hexdigest()
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    best = (-1, -1)

    for epoch in range(EPOCHS + 1):
        aux_loss = []
        if epoch:
            model.train()
            order = list(range(len(library)))
            rng.shuffle(order)
            for i, index in enumerate(order):
                optimizer.zero_grad(set_to_none=True)
                value = pos_loss(model, library[index])
                if i % 3 == 0:
                    value = value + 0.40 * pos_loss(
                        model, history[(epoch + i // 3) % len(history)]
                    )
                if unlabeled:
                    features, _, _, labels = unlabeled[
                        ((epoch - 1) * len(library) + i) % len(unlabeled)
                    ]
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(seed + epoch * len(library) + i)
                        _, point = head.evaluate(model, features, labels)
                    value = value + 0.18 * point
                    aux_loss.append(point.detach().item())
                value.backward()
                torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
        scores = measure(model, dev)
        if aux_loss:
            scores["mean_vowel_loss"] = sum(aux_loss) / len(aux_loss)
        report["history"].append(scores)
        modern, historical = (
            scores[k]["word_correct"] for k in ("modern", "historical")
        )
        if epoch == 0:
            floor = modern - scores["modern"]["word_total"] // 200
        print(arm, seed, epoch, scores, flush=True)
        if modern >= floor and (historical, modern) > best:
            best = historical, modern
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
        (folder / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = args.device
    source = read(Path("he.specialist-source.json"))["partitions"]
    panels = {
        k: prepare(Path(f"he.specialist-{k}.jsonl"), source[k])
        for k in ("modern", "train", "dev")
    }
    ref = read(V3.parent / "distilled/distillation.json")["he"]
    parent, split = Path("he.soft.pt"), Path("he.split.pt")
    check(
        digest(parent) == ref["weights"] and digest(split) == ref["splitter"],
        "wrong parent",
    )
    checkpoint = torch.load(parent, map_location="cpu", weights_only=True)
    vocabulary, initial = checkpoint["vocab"], checkpoint["model"]
    expand = expansion(split)
    library, history, historical_dev = (
        list(pack(examples(panels[k], expand, (0,)), vocabulary, device, SIZE))
        for k in ("modern", "train", "dev")
    )
    modern_spec = read(MANIFEST)["iahlt-knesset"]["splits"]["dev"]
    modern_raw = read_pinned(Path("data"), modern_spec)[".conllu"]
    modern_source = [
        [str(i), [bare(w) for w in s.forms], None, None, s.tags, [None] * len(s.forms)]
        for i, s in enumerate(dataset(modern_raw)[0])
    ]
    dev = dict(
        historical=historical_dev,
        modern=list(
            pack(examples(modern_source, expand, (0,)), vocabulary, device, SIZE)
        ),
    )
    extra = Path("he.context-vowel.jsonl")
    vowel_source = read(Path("he.context-vowel-source.json"))
    check(digest(extra) == vowel_source["output_sha256"], "wrong vowel supervision")
    for seed in args.seed or SEEDS:
        unlabeled, stats = vowel_batches(extra, expand, vocabulary, device, seed)
        print(seed, stats, flush=True)
        provenance = dict(
            parent=ref["weights"],
            splitter=ref["splitter"],
            historical=source["train"]["sha256"],
            historical_dev=source["dev"]["sha256"],
            modern=source["modern"]["sha256"],
            modern_dev=hashlib.sha256(modern_raw.encode()).hexdigest(),
            vowel_dataset=vowel_source["output_sha256"],
            vowel_labels=stats,
        )
        for arm in ARMS:
            fit(
                arm,
                vocabulary,
                initial,
                library,
                history,
                dev,
                unlabeled.get(arm),
                provenance,
                seed,
                device,
            )


if __name__ == "__main__":
    main()
