"""Fit matched Arabic POS residuals on permitted training sentences."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arabic_morph_pos import DB_SHA, EXPECTED
from arabic_morph_rerank import DATABASE, PROPOSALS, capture
from arabic_split_choice import (
    MODELS, TRAINING, development, infer, screen, split, validate, vocabulary,
)
from eval_spans import Sentence
from paired_pos import compare
from prepare_ud import MANIFEST
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs, overlaps


SEALED = Path("ar.context-rank-fit.json")
SEEDS = (301230, 301231)
ARMS = {"linear": "morphology", "local": "morphology", "context": "context"}
THRESHOLDS = (0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
TOKEN_BUDGET = 48000
EPOCHS, BATCH, WIDTH = 8, 1024, 48
LR, DECAY = 0.003, 0.01


@dataclass
class Panel:
    gold: np.ndarray
    positions: list
    tags: np.ndarray
    features: dict
    margins: torch.Tensor


def training_rows():
    pools = defaultdict(list)
    with TRAINING.open(encoding="utf-8") as source:
        for i, line in enumerate(source):
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train" or not 4 <= len(forms) <= 128:
                continue
            group = "modern" if work == "iahlt-ar" else "books"
            key = hashlib.sha256(f"ar-context-rank-30:{i}".encode()).digest()
            pools[group].append((key, i, Sentence(forms, tags, None, None, work)))
    chosen, report = [], {}
    for group, rows in sorted(pools.items()):
        selected, left = [], TOKEN_BUDGET
        for _, i, row in sorted(rows):
            if len(row.forms) <= left:
                selected.append((i, row))
                left -= len(row.forms)
            if left < 4:
                break
        check(left < 4, "training token budget not met")
        row_digest = hashlib.sha256("".join(f"{i}\n" for i, _ in selected).encode())
        report[group] = dict(rows=len(selected), tokens=TOKEN_BUDGET - left,
                             works=len({r.work for _, r in selected}), row_ids=row_digest.hexdigest())
        chosen.extend(row for _, row in selected)
    check(set(report) == {"books", "modern"}, "both permitted training registers required")
    return chosen, report


def dev_rows():
    works = defaultdict(list)
    for row in development():
        works[row.work].append(row)
    check(len(works) == 2, "expected two distinct permitted development works")
    for work, rows in sorted(works.items()):
        other = (r.forms for key, group in works.items() if key != work for r in group)
        hits = overlaps((row.forms for row in rows),
                        (json.dumps(["train", None, forms]) for forms in other))
        screen_train, _ = screen(rows, {"train"})
        excluded = screen_train | hits["sentence"] | hits["phrase"]
        yield work, [r for i, r in enumerate(rows) if i not in excluded], len(excluded)


def encode(rows, columns, raw=False):
    captured, coverage = capture(rows, columns, raw=raw, context=True)
    local = captured["morphology"]
    features = {
        name: torch.from_numpy(np.stack([captured[name].features[k] for k in PROPOSALS], axis=1)
                               .astype(np.float32))
        for name in dict.fromkeys(ARMS.values())
    }
    # Candidate log-probability minus incumbent log-probability. An untrained
    # residual leaves the original ranking exactly intact.
    margins = -features["morphology"][:, :, 3].contiguous()
    tags = np.stack([local.tags[k] for k in ("released", *PROPOSALS)], axis=1)
    return Panel(local.gold, local.positions, tags, features, margins), coverage


def make_model(arm, width):
    model = nn.Linear(width, 1) if arm == "linear" else nn.Sequential(
        nn.Linear(width, WIDTH), nn.GELU(), nn.Dropout(0.10), nn.Linear(WIDTH, 1)
    )
    output = model if arm == "linear" else model[-1]
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return model


def target_rows(panel):
    match = panel.gold[:, None] == panel.tags
    valid = match.any(axis=1) & (panel.tags[:, 1] != panel.tags[:, 0])
    labels = match[valid].argmax(axis=1)
    check((labels > 0).sum() >= 200, "too few recoverable training errors")
    return valid, torch.from_numpy(labels)


@torch.inference_mode()
def score_candidates(panel, arm, models, center, scale):
    x = (panel.features[ARMS[arm]] - center) / scale
    residual = torch.stack([model.eval()(x).squeeze(-1) for model in models]).mean(0)
    return (panel.margins + residual).numpy()


def select(panel, values, threshold):
    base = panel.tags[:, 0]
    best = values.argmax(axis=1)
    rows = np.arange(len(base))
    alternate = panel.tags[rows, best + 1]
    allowed = (values[rows, best] > threshold) & (panel.tags[:, 1] != base)
    return np.where(allowed, alternate, base)


def write_models(arm, models):
    weights = {
        str(seed): {key: value.detach().tolist() for key, value in model.state_dict().items()}
        for seed, model in zip(SEEDS, models, strict=True)
    }
    path = Path(f"ar.context-{arm}.json")
    path.write_text(json.dumps(weights, separators=(",", ":"), allow_nan=False) + "\n")
    return dict(path=path.name, sha256=digest(path))


def fit_arm(arm, train, dev):
    eligible, labels = target_rows(train)
    raw = train.features[ARMS[arm]][eligible]
    center = raw.mean(dim=(0, 1))
    scale = raw.std(dim=(0, 1)).clamp_min(0.10)
    features = (raw - center) / scale
    reference = train.margins[eligible]
    check(torch.isfinite(features).all(), "nonfinite training features")
    weights = torch.where(labels > 0, 3.0, 1.0)
    models, optimizers, orders = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = make_model(arm, features.shape[-1])
        models.append(model)
        optimizers.append(torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY))
        orders.append(torch.Generator().manual_seed(seed))
    best, history = None, []
    baseline = {name: int((panel.gold == panel.tags[:, 0]).sum()) for name, panel in dev.items()}
    for epoch in range(1, EPOCHS + 1):
        for model, opt, order, seed in zip(models, optimizers, orders, SEEDS, strict=True):
            model.train()
            torch.manual_seed(seed + epoch)
            for batch in torch.randperm(len(labels), generator=order).split(BATCH):
                alt = reference[batch] + model(features[batch]).squeeze(-1)
                logits = F.pad(alt, (1, 0))
                losses = F.cross_entropy(logits, labels[batch], reduction="none")
                loss = (losses * weights[batch]).sum() / weights[batch].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
                opt.step()
        native = {name: score_candidates(panel, arm, models, center, scale) for name, panel in dev.items()}
        for threshold in reversed(THRESHOLDS):
            correct = {name: int((panel.gold == select(panel, native[name], threshold)).sum())
                       for name, panel in dev.items()}
            gains = {name: count - baseline[name] for name, count in correct.items()}
            trial = dict(epoch=epoch, threshold=threshold, gains=gains)
            history.append(trial)
            if min(gains.values()) < 0 or sum(gains.values()) <= 0:
                continue
            if best is None or sum(gains.values()) > sum(best["gains"].values()):
                best = dict(trial, artifact=write_models(arm, models))
        print(arm, epoch, best and best["gains"], flush=True)
    return dict(center=center.tolist(), scale=scale.tolist(), history=history, selected=best,
                baseline=baseline, training_tokens=len(labels), alternative_targets=int((labels > 0).sum()))


def fit_and_seal(columns):
    rows, source = training_rows()
    train, train_counts = encode(rows, columns)
    dev, dev_counts = {}, {}
    for work, clean, excluded in dev_rows():
        dev[work], counts = encode(clean, columns)
        dev_counts[work] = dict(counts, rows=len(clean), excluded=excluded)
    arms = {name: fit_arm(name, train, dev) for name in ARMS}
    record = dict(model=digest(MODELS["released"]), data=digest(TRAINING),
                  morphology=digest(DATABASE), columns=columns.tolist(), source=source,
                  feature_width={key: x.shape[-1] for key, x in train.features.items()},
                  training=train_counts, development=dev_counts, arms=arms, seeds=SEEDS)
    SEALED.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("sealed", digest(SEALED), flush=True)


def restore(arm, config):
    selected = config["selected"]
    if selected is None:
        return None
    artifact = selected["artifact"]
    path = Path(artifact["path"])
    check(digest(path) == artifact["sha256"], "reranker weight changed after sealing")
    weights = read(path)
    center, scale = map(torch.tensor, (config["center"], config["scale"]))
    models = []
    for seed in SEEDS:
        model = make_model(arm, len(center))
        model.load_state_dict({k: torch.tensor(v) for k, v in weights[str(seed)].items()}, strict=True)
        models.append(model.eval())
    return models, center, scale, selected["threshold"]


def predictions(panel, models):
    tags = {"released": panel.tags[:, 0]}
    for arm, fitted in models.items():
        if fitted is None:
            tags[arm] = tags["released"]
        else:
            structs, center, scale, threshold = fitted
            tags[arm] = select(panel, score_candidates(panel, arm, structs, center, scale), threshold)
    return tags


def evaluate_surface(panel, models, exclude):
    gold = [r for i, r in enumerate(split(panel.gold, panel.positions)) if i not in exclude]
    guessed = {k: [r for i, r in enumerate(split(v, panel.positions)) if i not in exclude]
               for k, v in predictions(panel, models).items()}
    output = {k: compare(gold, guessed["released"], v) for k, v in guessed.items()}
    output["context_vs_local"] = compare(gold, guessed["local"], guessed["context"])
    return output


def evaluate_raw(rows, panel, models):
    aligned = [row for row in rows if row.spans is not None]
    counts = {}
    for arm, tags in predictions(panel, models).items():
        hits = expected = returned = 0
        for row, spans, pred in zip(aligned, panel.positions, split(tags, panel.positions), strict=True):
            ref = {(a, b, t) for (a, b), t in zip(row.spans, row.tags, strict=True) if t}
            masks = [(a, b) for (a, b), t in zip(row.spans, row.tags, strict=True) if not t]
            given = {(a, b, t) for (a, b), t in zip(spans, pred, strict=True)
                     if not any(start <= a < b <= end for start, end in masks)}
            hits += len(ref & given)
            expected += len(ref)
            returned += len(given)
        counts[arm] = dict(hits=hits, gold=expected, predicted=returned,
                           f1=(2 * hits) / (expected + returned))
    return counts


def verify_grouping(columns):
    texts = ["هذا اختبار. وهذه جملة ثانية!", "وهنا سطر آخر"]
    old = infer(MODELS["released"], texts, len(columns) + 4, True)
    new = infer(MODELS["released"], texts, len(columns) + 4, True, sentence_groups=True)
    check(len(new[3]) == 3 and new[3][0] < len(new[1][0]), "raw sentence boundary missing")
    check(new[1] == old[1] and np.array_equal(new[0], old[0])
          and np.array_equal(new[2], old[2]), "raw grouping changed native decisions")


def evaluate(columns, expected, audit_archive):
    check(digest(SEALED) == expected, "reranking fit changed before evaluation")
    sealed = read(SEALED)
    check(sealed["model"] == digest(MODELS["released"]) and sealed["data"] == digest(TRAINING)
          and sealed["morphology"] == digest(DATABASE) and sealed["columns"] == columns.tolist(),
          "sealed inputs changed")
    models = {arm: restore(arm, config) for arm, config in sealed["arms"].items()}
    verify_grouping(columns)
    specs = {"padt": read(MANIFEST)["padt"], "ar_pud": read(SOURCES)["ar_pud"]}
    panels = defaultdict(list)
    with TRAINING.open(encoding="utf-8") as source:
        for line in source:
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part == "test":
                panels["hindawi"].append(Sentence(forms, tags, None, None, work))
    for name, spec in specs.items():
        panels[name], _ = inputs(spec, Path("data"))
    report = {}
    for name, rows in panels.items():
        panel, coverage = encode(rows, columns)
        excluded, overlap = screen(rows, {"train", "dev"})
        all_rows = evaluate_surface(panel, models, set())
        result = dict(all=all_rows, screened=evaluate_surface(panel, models, excluded),
                      coverage=coverage, overlap=overlap)
        if name in EXPECTED:
            native = all_rows["released"]
            check((native["candidate_correct"], native["tokens"]) == EXPECTED[name],
                  f"{name}: published control does not match")
            raw, _ = encode(rows, columns, raw=True)
            result.update(source=specs[name], raw=evaluate_raw(rows, raw, models))
        report[name] = result
        print(name, [(k, v["candidate_correct"]) for k, v in all_rows.items()], flush=True)
    Path("ar.context-rank-scores.json").write_text(
        json.dumps(dict(fit=expected, panels=report), indent=2, allow_nan=False) + "\n"
    )
    if audit_archive:
        evaluate_passages(audit_archive, columns, models, expected)


def evaluate_passages(archive, columns, models, expected):
    from arabic_passage_audit import SHA, SOURCE, native_components, score, source_rows

    check(digest(archive) == SHA, "wrong case archive")
    rows, counts = source_rows(archive)
    panel, _ = encode(rows, columns, raw=True)
    guesses = predictions(panel, models)
    pieces = native_components(rows)
    excluded, overlap = screen(rows, {"train", "dev"})
    screened = score(rows, panel.positions, guesses, pieces, excluded)
    receipt = dict(source=SOURCE, archive_sha256=SHA, fit=expected,
                   inventory=counts, overlap=overlap, screened=screened,
                   all=score(rows, panel.positions, guesses, pieces, set()))
    Path("ar.context-rank-passages.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print("screened passages", screened["totals"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal", help="SHA-256 of the completed permissive fit")
    parser.add_argument("--audit-archive", type=Path, help="pinned Al-Ansari 2.0 evaluation archive")
    args = parser.parse_args()
    if args.audit_archive and not args.evaluate_seal:
        parser.error("--audit-archive requires --evaluate-seal")
    torch.set_num_threads(2)
    validate()
    check(digest(DATABASE) == DB_SHA, "wrong analyzer database")
    columns = vocabulary()
    if args.evaluate_seal:
        evaluate(columns, args.evaluate_seal, args.audit_archive)
    else:
        fit_and_seal(columns)


if __name__ == "__main__":
    main()
