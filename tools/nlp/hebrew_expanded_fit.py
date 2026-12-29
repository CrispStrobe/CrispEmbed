"""Fit matched Hebrew continuations with the original and expanded labels."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from hebrew_biblical_pos import score
from hebrew_library_fit import surfaces
from hebrew_oov_check import retained
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import labels_from, observed
from train_pos import Model, batches, lower
from train_split import load
from transfer_pos import ROOT, keys
from hebrew_library_source import BOOKS

EPOCHS = 6
SEED = 291232
ARMS = ("original", "expanded")


def prepare():
    source = read(Path("he.expanded-source.json"))
    partitions = {
        key: retained(Path(f"he.expanded-{key}.jsonl"), pin["sha256"])
        for key, pin in source["partitions"].items()
    }
    reference = read(V3.parent / "distilled/distillation.json")["he"]
    split, replay = Path("he.split.pt"), Path("he.soft.jsonl")
    check(
        digest(replay) == reference["input"] and digest(split) == reference["splitter"],
        "unexpected replay or splitter",
    )
    reserved = {
        k for part in BOOKS.values() for row in partitions[part] for k in keys(row[1])
    }
    modern = {"train": [], "dev": []}
    with replay.open(encoding="utf-8") as lines:
        for line in lines:
            part = json.loads(line)[0]
            if part in modern:
                words, labels = labels_from(line)
                if reserved.isdisjoint(keys(words)):
                    modern[part].append((words, labels))
    expand = load(split)
    modern = {part: surfaces(rows, expand) for part, rows in modern.items()}
    manifest = ROOT / "examples/wasm-nlp"
    paths = Path("baseline/library.gguf"), Path("baseline/he.gguf")
    pins = (
        read(manifest / "variants.json")["he-biblical-library"]["sha256"],
        read(manifest / "models.json")["he"]["sha256"],
    )
    check(
        all(digest(path) == pin for path, pin in zip(paths, pins, strict=True)),
        "unexpected Hebrew initialization",
    )
    teacher_vocab, teacher = model_from_gguf(gguf.GGUFReader(paths[1]))
    teacher.eval()
    return source, partitions, expand, modern, paths[0], pins[0], teacher_vocab, teacher


def fit(
    device,
    arm,
    source,
    partitions,
    expand,
    modern,
    baseline,
    sha,
    teacher_vocab,
    teacher,
    *,
    seed=SEED,
    output=Path("."),
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocabulary, previous = model_from_gguf(gguf.GGUFReader(baseline))
    original_classes = len(vocabulary["upos"])
    extra = sorted(
        source["partitions"]["train"]["new_tags"].keys() - set(vocabulary["upos"])
    )
    vocabulary["upos"] = [*vocabulary["upos"], *extra]
    model = Model(vocabulary)
    with torch.no_grad():
        state = model.state_dict()
        for key, tensor in previous.state_dict().items():
            state[key][: len(tensor)].copy_(tensor)
        model.upos_clf.weight[original_classes:].zero_()
        model.upos_clf.bias[original_classes:].fill_(-2)
    model.to(device)
    model.drop.p = 0.15
    label_col = 3 if arm == "original" else 4
    words = partitions["train"]
    training = surfaces(
        ((row[col], row[label_col]) for row in words for col in (1, 2)), expand
    )
    allowed = set(vocabulary["upos"][4:])
    check(
        {t for forms, labels in training for t in labels if t is not None} <= allowed,
        "unsupported tag",
    )
    counts = Counter(lower(w) for forms, _ in training for w in forms)
    dropout = torch.tensor(
        [0.45 * (3 / max(counts[w], 3)) ** 0.5 for w in vocabulary["word"]],
        device=device,
    )
    dropout[:4] = 0
    weights = torch.ones(len(vocabulary["upos"]) - 4, device=device)
    weights[vocabulary["upos"].index("PROPN") - 4] = 1.6
    library = list(batches(training, vocabulary, device, 64))
    replay = list(batches(modern["train"], vocabulary, device, 16))
    development = {"modern": list(batches(modern["dev"], vocabulary, device, 64))}
    for style, col in (("bare", 1), ("pointed", 2)):
        for labels, key in ((3, "original"), (4, "expanded")):
            dev = surfaces(
                ((row[col], row[labels]) for row in partitions["dev"]), expand
            )
            development[f"{key}_{style}"] = list(batches(dev, vocabulary, device, 64))
    teacher.to(device)
    with torch.no_grad():
        targets = [
            F.softmax(observed(teacher, x, y)[0] / 2, dim=-1)
            for x, y in batches(modern["train"], teacher_vocab, device, 16)
        ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0001
    )
    out = output / arm
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        arm=arm,
        parent=sha,
        seed=seed,
        epochs=EPOCHS,
        partitions=source["partitions"],
        replay_sha256=digest(Path("he.soft.jsonl")),
        splitter_sha256=digest(Path("he.split.pt")),
        torch=str(torch.__version__),
        added_classes=extra,
        history=[],
        batches=len(library),
    )
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(library)))
        rng.shuffle(order)
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            (ids, chars, lengths), labels = library[i]
            mask = torch.rand(ids.shape, device=device) < dropout[ids]
            logits, y = observed(
                model, (ids.masked_fill(mask, 1), chars, lengths), labels
            )
            loss = F.cross_entropy(logits, y, weight=weights)
            index = rng.randrange(len(replay))
            logits, y = observed(model, *replay[index])
            anchor = (
                F.kl_div(
                    F.log_softmax(logits[:, : original_classes - 4] / 2, -1),
                    targets[index],
                    reduction="batchmean",
                )
                * 4
            )
            loss = loss + 0.35 * (F.cross_entropy(logits, y) + 0.5 * anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, error_if_nonfinite=True
            )
            optimizer.step()
        scheduler.step()
        results = score(model, development)
        metadata["history"].append(results)
        # Use the same broader development panel to select both fit variants.
        rank = (
            results["expanded_bare"]["correct"] + results["expanded_pointed"]["correct"]
        )
        print(arm, epoch, results, flush=True)
        if rank > best:
            best = rank
            metadata["selected_epoch"] = epoch
            pin = (
                source["partitions"]["train"]["sha256"]
                + sha
                + metadata["replay_sha256"]
                + arm
            )
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model=model.state_dict(),
                    parent=sha,
                    epoch=epoch,
                    source=hashlib.sha256(pin.encode("ascii")).hexdigest(),
                ),
                out / "final.pt",
            )
        metadata["weights"] = digest(out / "final.pt")
        (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("arms", nargs="*", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = prepare()
    for arm in args.arms or ARMS:
        fit(args.device, arm, *data, seed=args.seed, output=args.output)


if __name__ == "__main__":
    main()
