"""Fit matched POS projections on frozen Hebrew features and disjoint government texts."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from eval_spans import dataset
from hebrew_biblical_source import exclusions
from hebrew_clitic_fit import examples, expansion, pack
from hebrew_clitic_prior import prepare
from hebrew_expanded_source import write_partition
from hebrew_government_source import MANIFEST as GOVERNMENT, read_metadata
from hebrew_historical_source import bare, fingerprints
from hebrew_historical_transfer import original
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from train_pos import Model

SEED, SAMPLE, EPOCHS, STEPS = 291247, 1600, 5, 64


def government_partitions(path):
    spec = read(GOVERNMENT)
    source = read(path.with_suffix(".json"))
    check(
        source["complete_snapshot"] and digest(path) == source["output_sha256"],
        "wrong government snapshot",
    )
    publishers, metadata_sha = read_metadata(Path("acad-full-meta.json"), spec)
    check(source["metadata_sha256"] == metadata_sha, "wrong government provenance")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = defaultdict(set)
    for row in rows:
        doc = row[0].partition(".")[0]
        groups[publishers[doc]].add(doc)
    assignment = {}
    for docs in groups.values():
        ordered = sorted(
            docs, key=lambda doc: hashlib.sha256(f"{SEED}/{doc}".encode()).digest()
        )
        check(
            len(ordered) >= 8, "one publisher has too few documents for all three folds"
        )
        n = len(ordered) // 8
        assignment.update((doc, "test") for doc in ordered[:n])
        assignment.update((doc, "dev") for doc in ordered[n : 2 * n])

    candidates = defaultdict(list)
    for row in rows:
        group = assignment.get(row[0].partition(".")[0], "train")
        candidates[group].append((row, tuple(fingerprints(row[1]))))
    forbidden = {key for words in exclusions() for key in fingerprints(words)}
    for _, _, keys in original():
        forbidden.update(keys)
    # Reserve both document folds even when an external overlap removes a sentence.
    folds, specs = {}, {}
    for part in ("test", "dev", "train"):
        excluded, punctuation_only, seen, selected = 0, 0, set(), []
        for row, keys in candidates[part]:
            if not keys:
                punctuation_only += 1
            elif keys[0] in seen or not forbidden.isdisjoint(keys):
                excluded += 1
            else:
                selected.append(row)
                seen.add(keys[0])
        if part != "train":
            for _, keys in candidates[part]:
                forbidden.update(keys)
        else:
            rng = random.Random(SEED)
            rng.shuffle(selected)
            selected = selected[:SAMPLE]
        check(len(selected) >= 40, f"not enough disjoint government sentences: {part}")
        split = Path(f"he.government-{part}.jsonl")
        specs[part] = dict(
            sha256=write_partition(split, selected),
            documents=len({r[0].partition(".")[0] for r in selected}),
            sentences=len(selected),
            discarded_overlap_or_duplicate=excluded,
            discarded_no_lexical_words=punctuation_only,
            tags=sum(sum(t is not None for t in r[4]) for r in selected),
        )
        folds[part] = selected
    report = dict(
        snapshot=source["output_sha256"],
        seed=SEED,
        documents=Counter(
            assignment.get(doc, "train") for docs in groups.values() for doc in docs
        ),
        partitions=specs,
    )
    Path("he.government-partitions.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report, flush=True)
    return folds, report


def knesset_dev():
    spec = read(MANIFEST)["iahlt-knesset"]["splits"]["dev"]
    source = read_pinned(Path("data"), spec)[".conllu"]
    return [
        [str(i), [bare(w) for w in s.forms], None, None, s.tags, [None] * len(s.forms)]
        for i, s in enumerate(dataset(source)[0])
    ]


@torch.no_grad()
def cache(model, rows, vocabulary, expand, train):
    features, targets, weights = [], [], []
    captured = []
    device = next(model.parameters()).device
    hook = model.upos_clf.register_forward_pre_hook(
        lambda module, args: captured.append(args[0])
    )
    try:
        for inputs, word, parts in pack(
            examples(rows, expand, (0,)), vocabulary, device, 32
        ):
            model(*inputs)
            labels = torch.where(word >= 4, word, parts) if train else word
            valid = labels >= 4
            features.append(captured.pop()[valid].cpu())
            targets.append(labels[valid].cpu())
            weights.append(torch.where(word[valid] >= 4, 1.0, 0.35).cpu())
    finally:
        hook.remove()
    return torch.cat(features), torch.cat(targets), torch.cat(weights)


def batch_loss(head, data, rng):
    features, tags, weights = data
    sample = torch.randint(len(tags), (256,), generator=rng)
    loss = F.cross_entropy(
        head(features[sample])[:, 4:], tags[sample] - 4, reduction="none"
    )
    return (loss * weights[sample]).mean()


@torch.no_grad()
def score(head, data):
    features, tags, _ = data
    chosen = head(features)[:, 4:].argmax(-1) + 4
    return dict(correct=int((chosen == tags).sum()), total=len(tags))


def fit(
    arm,
    model,
    initial,
    vocabulary,
    library,
    extra,
    dev,
    source,
    *,
    government_score=score,
    criterion="correct",
):
    head = deepcopy(model.upos_clf).requires_grad_(True)
    replay = torch.Generator().manual_seed(SEED)
    sample = torch.Generator().manual_seed(SEED + 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0007)
    folder = Path(f"government-head-{arm}")
    folder.mkdir()
    report = dict(
        arm=arm, epochs=EPOCHS, steps=STEPS, seed=SEED, source=source, history=[]
    )
    training_sha = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode()
    ).hexdigest()
    best = (-1, -1, -1)

    for epoch in range(EPOCHS + 1):
        for _ in range(STEPS if epoch else 0):
            optimizer.zero_grad(set_to_none=True)
            value = 0.60 * batch_loss(head, library, replay) + 0.40 * batch_loss(
                head, extra, sample
            )
            value += 0.10 * (head.weight - model.upos_clf.weight).square().mean()
            value.backward()
            optimizer.step()
        scores = dict(
            government=government_score(head, dev["government"]),
            modern=score(head, dev["modern"]),
        )
        govt, modern = (scores[k]["correct"] for k in ("government", "modern"))
        if epoch == 0:
            floor = modern - scores["modern"]["total"] // 200
        report["history"].append(scores)
        print(arm, epoch, scores, flush=True)
        rank = scores["government"][criterion], govt, modern
        if modern >= floor and rank > best:
            best = rank
            report["selected_epoch"] = epoch
            path = folder / "final.pt"
            state = {
                **initial,
                **{f"upos_clf.{k}": t for k, t in head.state_dict().items()},
            }
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model=state,
                    source=training_sha,
                    parent=source["parent"],
                    epoch=epoch,
                ),
                path,
            )
            report["weights"] = digest(path)
        (folder / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source = read(Path("he.specialist-source.json"))["partitions"]["modern"]
    replay = prepare(Path("he.specialist-modern.jsonl"), source)
    folds, gov = government_partitions(Path("he.government.jsonl"))
    ref = read(V3.parent / "distilled/distillation.json")["he"]
    parent, split = Path("he.soft.pt"), Path("he.split.pt")
    check(
        digest(parent) == ref["weights"] and digest(split) == ref["splitter"],
        "wrong published training inputs",
    )
    previous = torch.load(parent, map_location="cpu", weights_only=True)
    vocabulary, state = previous["vocab"], previous["model"]
    model = Model(vocabulary)
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    expand = expansion(split)
    library, government = (
        cache(model, rows, vocabulary, expand, True)
        for rows in (replay, folds["train"])
    )
    dev = {
        name: cache(model, rows, vocabulary, expand, False)
        for name, rows in (("government", folds["dev"]), ("modern", knesset_dev()))
    }
    provenance = dict(
        parent=ref["weights"],
        splitter=ref["splitter"],
        modern=source["sha256"],
        government=gov["partitions"]["train"]["sha256"],
        development=gov["partitions"]["dev"]["sha256"],
    )
    for arm, extra in (("control", library), ("government", government)):
        fit(arm, model, state, vocabulary, library, extra, dev, provenance)


if __name__ == "__main__":
    main()
