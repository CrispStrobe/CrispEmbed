"""Fit matched Arabic splitters with and without compatible-rule supervision."""

import argparse
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np
import torch
from torch.nn import functional as F

import arabic_literal_selection as literal
import arabic_paired_pos as paired
import arabic_single_pass_split as single
import arabic_split_reach as reach
from eval_spans import Sentence, dataset
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from train_split import IDENTITY, apply, features
from transfer_pos import SOURCES, summarize

ROOT = Path("ar-compatible-training")
FIT = ROOT / "fit.json"
SCORES = ROOT / "scores.json"
PARENT = Path("distilled-3.pt")
PRIOR = V3.parent / "arabic-split-reach" / "scores.json"
SEEDS = (270104, 270105)
ARMS = ("dense", "compatible")
EPOCHS = 3
LR = 0.0007
RETENTION = 0.25
SPLIT_WEIGHT = 2.0


def pins(paths):
    return dict(paired.pins(paths), trainer=digest(Path(__file__)), parent=digest(PARENT),
                reach_scorer=digest(Path(reach.__file__)), sampler=digest(Path(single.__file__)),
                previous_scores=digest(PRIOR))


def training_batch(rows, rules):
    check(tuple(rules[0]) == IDENTITY, "identity must be the first split rule")

    @lru_cache(maxsize=16384)
    def choices(form):
        outputs = {0: ((form,), 0)}
        if not (1 <= len(form) <= 64 and len(form.encode()) <= 256):
            return outputs
        for index, rule in enumerate(rules[1:], 1):
            left, right, _, _, _ = rule
            if len(left) + len(right) < len(form) and form.startswith(left) and form.endswith(right):
                parts, representative = apply(form, rule)
                outputs[index] = (tuple(parts), representative)
        return outputs

    inputs, candidates, targets, weights = [], [], [], []
    counts = Counter()
    for words, groups, reps in rows:
        for i, (word, parts, representative) in enumerate(zip(words, groups, reps, strict=True)):
            if not parts:
                counts["unlabelled"] += 1
                continue
            outputs = choices(word)
            if len(outputs) == 1:
                counts["identity_only"] += 1
                continue
            target = [key for key, expansion in outputs.items() if expansion == (tuple(parts), representative)]
            if not target:
                counts["unrepresented"] += 1
                continue
            inputs.append(features(words, i))
            candidates.append(list(outputs))
            targets.append(target)
            counts["equivalent_targets"] += len(target) > 1
            if len(parts) > 1:
                counts["split"] += 1
                weights.append(SPLIT_WEIGHT)
            else:
                counts["whole"] += 1
                weights.append(1.0)
    check(counts["split"] and counts["whole"], "both split and intact supervision are required")
    x = torch.tensor(inputs, dtype=torch.long)
    support = torch.zeros((len(x), len(rules)), dtype=torch.bool)
    positive = torch.zeros_like(support)
    for i, (eligible, accepted) in enumerate(zip(candidates, targets, strict=True)):
        support[i, eligible] = True
        positive[i, accepted] = True
    check(bool((~positive | support).all()), "labels outside applicable rules")
    return (x, support, positive, torch.tensor(weights)), dict(counts)


def decoder(path, texts, raw, compatible):
    return (reach.compatible(path, texts, raw) if compatible
            else literal.trace_rows(literal.native.BINARY, path, texts, raw))


def calibration(path, folds, compatible):
    return {name: literal.calibration_counts(examples, texts, decoder(path, texts, False, compatible))
            for name, (examples, texts) in folds.items()}


def train(run, method, seed, parent, state, batch, teacher, folds, released):
    model = deepcopy(parent).train()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.001)
    x, support, positives, weights = batch
    epochs, best, chosen = {}, None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for indices in order.split(1024):
            scores = model(x[indices])
            original = teacher[indices]
            if method == "compatible":
                invalid = ~support[indices]
                scores = scores.masked_fill(invalid, -1e9)
                original = original.masked_fill(invalid, -1e9)
            selected = scores.masked_fill(~positives[indices], -1e9)
            label_loss = torch.logsumexp(scores, dim=1) - torch.logsumexp(selected, dim=1)
            distill_loss = F.kl_div(scores.log_softmax(dim=1), original.log_softmax(dim=1),
                                    reduction="none", log_target=True).sum(dim=1)
            loss = ((label_loss + RETENTION * distill_loss) * weights[indices]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        stem = ROOT / f"{run}-{epoch}"
        checkpoint, exported = stem.with_suffix(".pt"), stem.with_suffix(".gguf")
        torch.save(dict(model=model.state_dict(), rules=state["rules"], margin=state["margin"], epoch=epoch), checkpoint)
        receipt = literal.replace_split(literal.native.MODELS["released"], checkpoint, exported)
        check(receipt["preserved_tensors"] == 42, "export changed deployed POS or syntax tensor bits")
        measures = calibration(exported, folds, compatible=True)
        deltas = {key: dict(pos=row["pos_correct"] - released[key]["pos_correct"],
                            boundaries=row["boundary_correct"] - released[key]["boundary_correct"])
                  for key, row in measures.items()}
        pos = [m["pos"] for m in deltas.values()]
        boundaries = [m["boundaries"] for m in deltas.values()]
        qualifies = min(pos) >= 0 and min(boundaries) >= 0 and sum(boundaries) > 0
        key = (qualifies, min(0, min(pos)), min(0, min(boundaries)), sum(boundaries), sum(pos), -epoch)
        epochs[str(epoch)] = dict(checkpoint=checkpoint.name, gguf=exported.name, export=receipt,
                                  compatible_calibration=measures, delta_vs_release=deltas, qualifies=qualifies)
        if best is None or key > best:
            best, chosen = key, epoch
        print(run, epoch, deltas, "qualifies", qualifies, flush=True)
    return dict(chosen=chosen, epochs=epochs)


def fit(paths):
    parent, state = single.load(PARENT)
    calibrated = literal.partitions()
    rows, sample = single.sample(calibrated)
    folds = {name: (examples, [" ".join(row.forms) for row, _ in examples])
             for name, (examples, _) in calibrated.items()}
    released = calibration(paths["released"], folds, compatible=False)
    frozen = calibration(paths["distilled"], folds, compatible=True)
    batch, counts = training_batch(rows, state["rules"])
    with torch.no_grad():
        teacher = torch.cat([parent(block) for block in batch[0].split(4096)])
    print("sample", sample, "represented training", counts, flush=True)
    fits = {}
    for seed in SEEDS:
        for method in ARMS:
            key = f"{method}-{seed}"
            fits[key] = train(key, method, seed, parent, state, batch, teacher, folds, released)
    report = dict(pins=pins(paths), seeds=SEEDS, epochs=EPOCHS, learning_rate=LR, retention=RETENTION,
                  split_weight=SPLIT_WEIGHT, sample=sample, supervision=counts, released_calibration=released,
                  parent_compatible_calibration=frozen, runs=fits)
    FIT.write_text(json.dumps(report, indent=2) + "\n")
    print("sealed", digest(FIT), {key: run["chosen"] for key, run in fits.items()}, flush=True)


def quantization(path, checkpoint):
    original = gguf.GGUFReader(path)
    types = {t.name: t.tensor_type.name for t in original.tensors}
    check(types["arc.weight"] == "F16" and
          all(types[f"split.{name}"] == "F32" for name in ("head", "bias", "table")), "wrong retained precision")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")["model"]
    split_arrays = dict(table="lookup.weight", head="output.weight", bias="output.bias")
    by_name = {tensor.name: tensor for tensor in original.tensors}
    for suffix, key in split_arrays.items():
        check(np.array_equal(by_name[f"split.{suffix}"].data.reshape(-1), state[key].numpy().reshape(-1)),
              f"split.{suffix} differs from training weights")
    quantized = path.with_suffix(".requant.gguf")
    precision = [item for name, tag in types.items() if tag in ("F32", "F16")
                 for item in ("--tensor-type", f"{name}={tag.lower()}")]
    subprocess.run(["build/crispembed-quantize", path, quantized, "q8_0", *precision], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    other = {tensor.name: tensor for tensor in gguf.GGUFReader(quantized).tensors}
    check(other.keys() == by_name.keys(), "requantization changed tensor names")
    for n, a in by_name.items():
        b = other[n]
        check(a.tensor_type == b.tensor_type and np.array_equal(a.shape, b.shape)
              and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)), f"requantization changed {n}")
    panel = [row for examples, _ in literal.partitions().values() for row, _ in examples[:5]]
    texts = [" ".join(row.forms) for row in panel]
    matches = decoder(path, texts, False, True) == decoder(quantized, texts, False, True)
    check(matches, "native compatible traces changed under Q8 rewrite")
    return dict(tensors_equal=len(types), types=types, bytes=path.stat().st_size,
                original=digest(path), requantized=digest(quantized), matching_trace_sentences=len(panel))


def bank(arms, key, source, archived):
    conllu = read_pinned(Path("data"), source["splits"]["test"])[".conllu"]
    rows, _ = dataset(conllu)
    groups = literal.ud_groups(conllu, rows)
    omitted, overlap = literal.native.screen(rows, {"train", "dev"})
    texts = [" ".join(row.forms) for row in rows]
    ids, aligned, refs = zip(*[(i, row, group) for i, (row, group) in enumerate(zip(rows, groups, strict=True))
                                if row.spans is not None], strict=True)
    raw_texts = [row.text for row in aligned]
    omitted_raw = {i for i, original in enumerate(ids) if original in omitted}
    result = {}
    for label, (path, compat) in arms.items():
        supplied = [[item.tag for item in row.values()] for row in decoder(path, texts, False, compat)]
        raw = decoder(path, raw_texts, True, compat)
        metrics = result[label] = dict(all=summarize(rows, supplied, ()), screened=summarize(rows, supplied, omitted),
                                       raw=literal.raw_ud(aligned, refs, raw),
                                       raw_screened=literal.raw_ud(aligned, refs, raw, omitted_raw))
        if label == "released":
            for scope in ("all", "screened"):
                check(reach.same(metrics[scope], archived["supplied"][scope][label]), f"{key}: supplied release drift")
        if label in ("released", "distilled", "distilled_compatible"):
            for scope in ("raw", "raw_screened"):
                check(metrics[scope] == archived["raw"][scope]["scores"][label], f"{key}: raw baseline drift")
        print(key, label, metrics["all"]["correct"], metrics["raw"]["piece"]["joint_f1"], flush=True)
    return dict(overlap=overlap, arms=result)


def external(arms, groups, scorer):
    texts = [" ".join(form for form, _ in group) for group in groups]
    rows = [Sentence([form for form, _ in group], [], None, None, None) for group in groups]
    omitted, overlap = literal.native.screen(rows, {"train", "dev"})
    return dict(overlap=overlap, arms={name: scorer(groups, texts, decoder(path, texts, True, compat), omitted)
                                     for name, (path, compat) in arms.items() if not name.endswith("_ordinary")})


def evaluate(paths, seal):
    fit_record = read(FIT)
    check(digest(FIT) == seal and fit_record["pins"] == pins(paths), "trained fit or inputs changed")
    arms = dict(released=(paths["released"], False), distilled=(paths["distilled"], False),
                distilled_compatible=(paths["distilled"], True))
    precision = {}
    for label, run in fit_record["runs"].items():
        selected = run["epochs"][str(run["chosen"])]
        checkpoint, path = ROOT / selected["checkpoint"], ROOT / selected["gguf"]
        check(digest(path) == selected["export"]["sha256"] and digest(checkpoint) == selected["export"]["splitter"],
              "selected export differs from sealed run")
        precision[label] = quantization(path, checkpoint)
        arms.update({label: (path, True), f"{label}_ordinary": (path, False)})
    sources, previous = read(MANIFEST) | read(SOURCES), read(PRIOR)["treebanks"]
    treebanks = {key: bank(arms, key, sources[key], previous[key]) for key in ("padt", "ar_pud")}
    news, _ = literal.wiki.load(Path("WikiNews.pos.ref"))
    words, _ = literal.noor.load(Path("NoorGhateh_wordsxml.xml"))
    groups = [words[i:i + literal.noor.CHUNK] for i in range(0, len(words), literal.noor.CHUNK)]
    wikinews = external(arms, news, literal.wiki.evaluate)
    noorghateh = external(arms, groups, lambda g, _, t, e: literal.noor.score(g, t, e))
    passes = {name: all(panel["arms"][name][scope]["correct"] > panel["arms"]["released"][scope]["correct"]
                        and panel["arms"][name][raw]["piece"]["joint_f1"] > panel["arms"]["distilled"][raw]["piece"]["joint_f1"]
                        for panel in treebanks.values() for scope, raw in (("all", "raw"), ("screened", "raw_screened")))
              for name in fit_record["runs"]}
    report = dict(seal=seal, precision=precision, treebanks=treebanks, wikinews=wikinews, noorghateh=noorghateh,
                  improves_both_metrics_on_both_treebanks=passes)
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ROOT.mkdir(exist_ok=True)
    paths = paired.models()
    if args.evaluate_seal:
        evaluate(paths, args.evaluate_seal)
    else:
        fit(paths)


if __name__ == "__main__":
    main()
