"""Fit the Biblical Hebrew tagger with and without clitic-level supervision."""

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
from hebrew_oov_check import retained
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import labels_from
from train_pos import Model, batches, lower
from train_split import Classifier, decisions, decode, features
from transfer_pos import ROOT, keys
from hebrew_library_source import BOOKS

ARMS = ("word", "clitics")
EPOCHS = 6
SEED = 291234


def expansion(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    rules = checkpoint["rules"]
    network = Classifier(len(rules))
    network.load_state_dict(checkpoint["model"])
    network.eval()

    def expand(words):
        x = torch.tensor([features(words, i) for i in range(len(words))])
        return list(decode(words, decisions(network, x), rules, checkpoint["margin"]))

    return expand


def examples(rows, split, cols):
    result = []
    for _, bare, pointed, _, gold, components in rows:
        for i in cols:
            forms, word_tags, clitic_tags = [], [], []
            words = (bare, pointed)[i]
            for (segments, rep), tag, known in zip(
                split(words), gold, components, strict=True
            ):
                primary, auxiliary = [None] * len(segments), [None] * len(segments)
                primary[rep] = tag
                if known and segments == known[i]:
                    auxiliary = list(known[2])
                    if tag is not None:
                        # Give the representative the existing word target.
                        auxiliary[rep] = None
                forms.extend(segments)
                word_tags.extend(primary)
                clitic_tags.extend(auxiliary)
            if any(word_tags):
                result.append((forms, word_tags, clitic_tags))
    return sorted(result, key=lambda row: -len(row[0]))


def pack(rows, vocab, device, size):
    primary = [(x, y) for x, y, _ in rows]
    mapping = {t: i for i, t in enumerate(vocab["upos"])}
    for index, (features, word) in enumerate(batches(primary, vocab, device, size)):
        n = word.shape[1]
        auxiliary = []
        for _, _, tags in rows[index * size : (index + 1) * size]:
            auxiliary.append(
                [mapping.get(t, -100) for t in tags] + [-100] * (n - len(tags))
            )
        yield features, word, torch.tensor(auxiliary, device=device)


def loss(scores, labels, weight=None):
    labels = labels.masked_fill(labels < 4, -96) - 4
    return F.cross_entropy(scores.flatten(0, 1), labels.flatten(), weight=weight)


@torch.no_grad()
def measure(model, panels):
    model.eval()
    out = {}
    for name, rows in panels.items():
        word_hits, word_n, comp_hits, comp_n = 0, 0, 0, 0
        for features, word, clitic in rows:
            tags = model(*features)[:, :, 4:].argmax(-1) + 4
            word_hits += int((tags == word).sum())
            word_n += int((word >= 4).sum())
            comp_hits += int((tags == clitic).sum())
            comp_n += int((clitic >= 4).sum())
        out[name] = dict(
            word_correct=word_hits,
            word_total=word_n,
            clitic_correct=comp_hits,
            clitic_total=comp_n,
        )
    return out


def prepare():
    source = read(Path("he.clitics-source.json"))
    parts = {
        k: retained(Path(f"he.clitics-{k}.jsonl"), p["sha256"])
        for k, p in source["partitions"].items()
    }
    report = read(Path("he.clitics-split.json"))
    check(
        report["data_sha256"] == source["splitter"]["sha256"],
        "unexpected splitter train data",
    )
    split_path = Path("he.clitics-split.pt")
    split = expansion(split_path)
    replay = Path("he.soft.jsonl")
    check(
        digest(replay)
        == read(V3.parent / "distilled/distillation.json")["he"]["input"],
        "wrong replay",
    )
    excluded = {
        k for part in BOOKS.values() for row in parts[part] for k in keys(row[1])
    }
    modern = {"train": [], "dev": []}
    with replay.open(encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            part = json.loads(line)[0]
            if part in modern:
                words, tags = labels_from(line)
                if excluded.isdisjoint(keys(words)):
                    modern[part].append(
                        [str(i), words, words, tags, tags, [None] * len(words)]
                    )
    parent = Path("baseline/expanded.gguf")
    pin = read(ROOT / "examples/wasm-nlp/variants.json")["he-biblical-expanded"]
    check(digest(parent) == pin["sha256"], "unexpected parent")
    print(
        "Applying the frozen splitter to Biblical Hebrew and modern replay", flush=True
    )
    train = examples(parts["train"], split, (0, 1))
    development = {
        "bare": examples(parts["dev"], split, (0,)),
        "pointed": examples(parts["dev"], split, (1,)),
        "modern": examples(modern["dev"], split, (0,)),
    }
    return (
        parent,
        train,
        development,
        examples(modern["train"], split, (0,)),
        source,
        digest(split_path),
    )


def fit(device, arm, parent, train, panels, modern, source, splitter):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    vocab, previous = model_from_gguf(gguf.GGUFReader(parent))
    old_words = {word: i for i, word in enumerate(vocab["word"])}
    counts = Counter(lower(w) for words, _, _ in train for w in words)
    added = sorted(w for w, n in counts.items() if n >= 3 and w not in old_words)
    vocab["word"] = [*vocab["word"], *added]
    model = Model(vocab)
    with torch.no_grad():
        state = model.state_dict()
        for key, tensor in previous.state_dict().items():
            state[key][: len(tensor)].copy_(tensor)
        for index, w in enumerate(added, len(old_words)):
            plain = "".join(c for c in w if "א" <= c <= "ת")
            if plain in old_words:
                model.word.weight[index].copy_(previous.word.weight[old_words[plain]])
    model.to(device)
    model.drop.p = 0.15
    library = list(pack(train, vocab, device, 48))
    replay = list(pack(modern, vocab, device, 16))
    development = {k: list(pack(rows, vocab, device, 48)) for k, rows in panels.items()}
    weights = torch.ones(len(vocab["upos"]) - 4, device=device)
    weights[vocab["upos"].index("PROPN") - 4] = 1.4
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.0001
    )
    out = Path(arm)
    out.mkdir(exist_ok=True)
    report = dict(
        arm=arm,
        seed=SEED,
        epochs=EPOCHS,
        parent=digest(parent),
        splitter=splitter,
        source=source,
        vocabulary_added=len(added),
        history=[],
        torch=str(torch.__version__),
    )
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(library)))
        rng.shuffle(order)
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            data, primary, auxiliary = library[i]
            scores = model(*data)[:, :, 4:]
            objective = loss(scores, primary, weights)
            if arm == "clitics" and torch.any(auxiliary >= 4):
                objective = objective + 0.35 * loss(scores, auxiliary)
            inputs, labels, _ = replay[rng.randrange(len(replay))]
            objective = objective + 0.35 * loss(model(*inputs)[:, :, 4:], labels)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, error_if_nonfinite=True
            )
            optimizer.step()
        scheduler.step()
        stats = measure(model, development)
        report["history"].append(stats)
        score = sum(stats[name]["word_correct"] for name in ("bare", "pointed"))
        print(arm, epoch, stats, flush=True)
        if score > best:
            best = score
            report["selected_epoch"] = epoch
            pin = (
                source["partitions"]["train"]["sha256"]
                + report["parent"]
                + splitter
                + arm
            )
            torch.save(
                dict(
                    lang="he",
                    vocab=vocab,
                    model=model.state_dict(),
                    parent=report["parent"],
                    source=hashlib.sha256(pin.encode()).hexdigest(),
                    epoch=epoch,
                ),
                out / "final.pt",
            )
        report["weights"] = digest(out / "final.pt")
        (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("arms", nargs="*", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = prepare()
    for arm in args.arms or ARMS:
        fit(args.device, arm, *data)


if __name__ == "__main__":
    main()
