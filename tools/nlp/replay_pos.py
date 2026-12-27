"""Average POS updates over a fixed token budget, replaying representative mistakes."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from context_pos import load_parent
from refine_pos import component_row, digest
from report_refinement import check, read
from train_pos import batches
from train_split import load


def surface_row(forms, groups, indices, tags, expand):
    """Distinguish a changed head within the same expansion from changed words."""
    words, reps = expand(forms)
    labels = [None] * len(words)
    expected, offset = [], 0
    for group, i, tag, j in zip(groups, indices, tags, reps, strict=True):
        if not 0 <= i < len(group) or not 0 <= j < len(words) or labels[j] is not None:
            raise ValueError("invalid representative")
        labels[j] = tag
        expected.append(offset + i)
        offset += len(group)
    return (words, labels), expected != reps


def training_rows(path, expand, counts, *, extra=False):
    train, dev = [], []
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            part, domain, forms, groups, indices, tags, *parts = json.loads(line)
            if extra and (part != "train" or not domain.startswith("pby-classics/")):
                raise ValueError("unexpected supplemental source")
            if part == "test":
                continue
            check(part in ("train", "dev"), "unknown partition")
            prediction, changed = surface_row(forms, groups, indices, tags, expand)
            if part == "dev":
                dev.append(prediction)
                continue
            (pieces,) = parts
            actual = component_row(groups, indices, tags, pieces)
            if len(actual[0]) > 512 or max(map(len, actual[0])) > 512:
                counts["over_limit"] += 1
                continue
            counts["surfaces"] += len(forms)
            train.append(actual)
            different = actual[0] != prediction[0]
            counts["different_words"] += different
            counts["representative_only"] += changed and not different
            if different or changed or domain == "iahlt-knesset":
                train.append(prediction)
                counts["replays"] += 1
    return train, dev


def supplemental(path, input_sha, raw_sha):
    from hebrew_classics import PBY_REVISION, KNESSET_HASH, HQ_RAW_HASH
    raw = path.with_name("he.raw")
    recipe = read(path.with_name("he.sources.json"))
    annotation = read(Path(str(path) + ".receipt.json"))
    check(recipe["revision"] == PBY_REVISION and recipe["split"] == "train", "wrong Hebrew source")
    exclusions = {r["sha256"] for r in recipe["review_exclusions"]["local_rows"]}
    check({input_sha, KNESSET_HASH, HQ_RAW_HASH} <= exclusions, "missing exclusions")
    check(digest(raw) == recipe["output_sha256"] == annotation["input_sha256"] == raw_sha,
          "unexpected classics text")
    check(annotation["language"] == "he" and annotation["output_sha256"] == digest(path),
          "unexpected annotation")
    return dict(raw=raw_sha, annotated=digest(path), source_groups=len(recipe["works"]))


def update_average(average, current, step):
    with torch.no_grad():
        for old, new in zip(average.parameters(), current.parameters(), strict=True):
            old.lerp_(new, 1 / (step + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["ar", "he", "fa"])
    parser.add_argument("--seed", type=int, default=271229)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--classics", type=Path)
    parser.add_argument("--raw-sha256")
    parser.add_argument("--selection", type=Path, help="directory written by refresh_split.py")
    args = parser.parse_args()
    lang = args.language
    if (args.budget < 1 or args.epochs < 1 or bool(args.classics) != bool(args.raw_sha256)
            or (args.classics and lang != "he")):
        parser.error("use positive epochs and budget, and supply both classics options for Hebrew")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    source, split, base, state, model = load_parent(lang)
    if args.selection:
        run = read(args.selection / "dev.json")
        check(run["language"] == lang and run["parent"] == digest(base) and
              run["input"] == digest(source), "wrong splitter experiment")
        split = args.selection / "split.pt"
        check(digest(split) == run["splitter"], "splitter changed")
    expand = load(split)
    counts = Counter()
    train, dev = training_rows(source, expand, counts)
    report = dict(language=lang, input=digest(source), parent=digest(base), seed=args.seed,
                  splitter=digest(split), budget=args.budget, counts=counts, selected=0, dev=[])
    if args.classics:
        report["supplement"] = supplemental(args.classics, report["input"], args.raw_sha256)
        more = Counter()
        new, _ = training_rows(args.classics, expand, more, extra=True)
        train.extend(new)
        report["supplement"]["counts"] = more
    for group in (train, dev):
        group.sort(key=lambda row: -len(row[0]))
    vocab = state["vocab"]
    train = [(x, y, int((y >= 0).sum())) for x, y in batches(train, vocab, "cuda")]
    dev = list(batches(dev, vocab, "cuda"))
    out = Path("context", lang)
    out.mkdir(parents=True)
    (out / "split.pt").write_bytes(split.read_bytes())
    average = copy.deepcopy(model).eval()
    model.drop.p = 0.18
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00055)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0001)
    best = -1
    for epoch in range(args.epochs + 1):
        if epoch:
            random.shuffle(train)
            optimizer.zero_grad(set_to_none=True)
            observed = 0
            for i, (x, y, n) in enumerate(train):
                logits = model(*x)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                       reduction="sum", label_smoothing=0.015)
                loss.backward()
                observed += n
                if observed < args.budget and i + 1 < len(train):
                    continue
                if observed:
                    for p in model.parameters():
                        p.grad.div_(observed)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                observed = 0
            scheduler.step()
            update_average(average, model, epoch)
        correct = total = 0
        with torch.inference_mode():
            for x, y in dev:
                pred = average(*x)[..., 4:].argmax(-1) + 4
                correct += int((pred == y).sum())
                total += int((y >= 0).sum())
        report["dev"].append(correct)
        report["total"] = total
        print(lang, epoch, correct, total, counts, flush=True)
        if correct > best:
            best = correct
            report["selected"] = epoch
            if epoch:
                torch.save(dict(state, model=average.state_dict(), epoch=epoch, parent=digest(base)),
                           out / "best.pt")
                report["weights"] = digest(out / "best.pt")
        (out / "dev.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
