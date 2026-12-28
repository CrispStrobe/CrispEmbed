"""Reproduce the two Greek inputs and train with identical optimizer budgets."""

import argparse
from collections import Counter
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from report_refinement import V3, check, digest, read
from train_pos import train, batches


def project(raw, expanded, target):
    """Retrieve original labels by exact form, without invoking a new teacher."""
    ranks = {"test": 0, "dev": 1, "train": 2}
    with raw.open(encoding="utf-8") as stream:
        subset = [json.loads(line) for line in stream]
    subset.sort(key=lambda r: (ranks[r[0]], -sum(t is not None for t in (r[3] or []))))
    labels = {}
    counts = Counter()
    with expanded.open("rb") as stream:
        for line in stream:
            split, domain, forms, *_ = json.loads(line)
            key = split, domain, tuple(forms)
            check(key not in labels, "duplicate expanded sentence")
            labels[key] = line
            counts[split] += 1
    with target.open("xb") as out:
        for split, domain, forms, _ in subset:
            out.write(labels.pop((split, domain, tuple(forms))))
    check(all(key[0] == "train" for key in labels), "changed holdout")
    return counts


def remove_punctuation(row):
    words, tags = row
    keep = [(w, t) for w, t in zip(words, tags, strict=True) if t != "PUNCT"]
    if not keep:
        return row
    return [w for w, _ in keep], [t for _, t in keep]


def edition_batches(original, rows, vocab, seed):
    """Keep the original vocabulary, batch membership and shuffle RNG."""
    rng = random.Random(seed)
    options = []
    offset = 0
    for normal in original:
        size = len(normal[1])
        subset = [remove_punctuation(row) for row in rows[offset:offset + size]]
        subset.sort(key=lambda row: -len(row[0]))
        stripped, = batches(subset, vocab, "cuda", batch_size=size)
        options.append(lambda a=normal, b=stripped: b if rng.random() < 0.25 else a)
        offset += size
    check(offset == len(rows), "incomplete training pass")
    return options


def focused_loss(vocab):
    """Emphasize ambiguous adverbs and common nouns without changing the inputs."""
    labels = vocab["upos"]
    weight = torch.ones(len(labels), device="cuda")
    for tag in ("ADV", "NOUN"):
        weight[labels.index(tag)] = 1.5

    def criterion(logits, targets):
        return F.cross_entropy(logits, targets, weight=weight)

    return criterion


def focal_loss(_vocab):
    """Give less weight to already confident correct tags across all classes."""
    def criterion(logits, targets):
        losses = F.cross_entropy(logits, targets, reduction="none")
        return (losses * (-torch.expm1(-losses))).sum() / (targets != -100).sum().clamp_min(1)

    return criterion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("capped", "full", "edition", "focused", "focal"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    capped = read(V3 / "grc.expand.jsonl.receipt.json")
    expanded = read(V3.parent / "refinement/grc.expand.jsonl.receipt.json")
    production = read(V3.parent / "refinement/grc.pos.json")
    raw, rows = Path("../grc.raw"), Path("../grc.soft.jsonl")
    check(digest(raw) == capped["input_sha256"], "unexpected original Greek sources")
    check(digest(rows) == expanded["output_sha256"] == production["source"], "wrong full input")
    counts = project(raw, rows, Path("capped.jsonl"))
    check(digest(Path("capped.jsonl")) == capped["output_sha256"], "wrong capped input")
    check(counts["train"] == expanded["counts"]["train"]["output"], "wrong training count")
    receipt = capped if args.sample == "capped" else expanded
    path = Path("grc.expand.jsonl")
    path.symlink_to("capped.jsonl" if args.sample == "capped" else rows)
    Path(str(path) + ".receipt.json").write_text(json.dumps(receipt))
    steps = (counts["train"] + 47) // 48
    epochs = len(production["dev"])
    train(argparse.Namespace(lang="grc", seed=production["seed"] if args.seed is None else args.seed, epochs=epochs),
          steps_per_epoch=steps, alternate=edition_batches if args.sample == "edition" else None,
          objective={"focused": focused_loss, "focal": focal_loss}.get(args.sample))
    result = read(Path("grc.pos.json"))
    result.update(sample=args.sample, steps_per_epoch=steps, total_updates=steps * epochs,
                  best_sha256=digest(Path("grc.pos.pt")), final_sha256=digest(Path("grc.final.pt")),
                  rows=receipt["counts"]["train"]["output"])
    Path("budget.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
