"""Measure targeted unpointed-word replay on the matched Tafsir splits."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from augment_ar import plain
from compact_gguf import model_from_gguf
from report_refinement import check, digest, read
from sequence_pos import ROOT
from tafsir_encoder_fit import ARMS, BATCH, modern_dev, observed, packed
from tafsir_grammar import (COARSE, GENERAL, GROUPS, PARENT, SEEDS, SOURCE, SPLITTER, category_results,
                            development, emit_mixed, key, load_verses, loss_for, pins, precision_panel,
                            q8_audit, views)
from tafsir_pos_check import evaluate
from tafsir_retention import OUT as PRIOR, evaluate_passages, evaluate_treebanks
from train_pos import Model, SPECIAL, batches
from train_split import load
from transfer_pos import keys


PRIOR_REPORT = ROOT / "docs/validation/nlp/tafsir-retention/fit.json"
PRIOR_SHA = "4483bb02a928212a91cc01c97e1a3103c53653083dd094c60168b583a95f17a0"
OUT = Path("tafsir-rare-forms")
SEAL = Path("ar.tafsir-rare-forms-fit.json")
STEPS = 512
ARMS_TO_FIT = ("uniform", "rare")
AUX_PER_GROUP = 12
AUX_BATCH = AUX_PER_GROUP * len(COARSE)
MAX_FREQUENCY = 2
CONFIDENCE = 0.8
LENGTHS = (8, 16, 32, 64, 128, 256)


def prior_paths(expected):
    check(digest(PRIOR_REPORT) == PRIOR_SHA, "unexpected starting fit receipt")
    receipt = read(PRIOR_REPORT)
    check(receipt["inputs"] == expected, "starting fit has different source files")
    paths = {}
    for seed in SEEDS:
        folder = PRIOR / str(seed) / "retention"
        info = receipt["arms"][f"{seed}-retention"]
        check(digest(folder / "final.pt") == info["checkpoint"]
              and digest(folder / "ar-mixed.gguf") == info["export"]["model"],
              "starting checkpoint bytes changed")
        paths[seed] = folder
    return paths


def frequencies(rows):
    return Counter(key(word) for _, forms, tags in rows for word, tag in zip(forms, tags, strict=True) if tag)


def unseen(rows, counts):
    return [(s, forms, [tag if key(word) not in counts else None
                        for word, tag in zip(forms, tags, strict=True)]) for s, forms, tags in rows]


@torch.no_grad()
def replay_pools(rows, counts, expand, weak, initial, classes, device):
    encoded = []
    for _, words, tags in rows:
        forms, reps = expand([plain(w) for w in words])
        if len(forms) > 512 or max(map(len, forms)) > 512:
            continue
        targets = [None] * len(forms)
        stems = []
        for word, label, r in zip(words, tags, reps, strict=True):
            if label in COARSE:
                targets[r] = label
                stems.append((r, label, counts[key(word)] <= MAX_FREQUENCY))
        if stems:
            check(all(a[0] < b[0] for a, b in zip(stems, stems[1:])), "splitter changed token order")
            encoded.append((forms, targets, stems))
    encoded.sort(key=lambda row: -len(row[0]))
    stream = batches([(forms, tags) for forms, tags, _ in encoded], weak, device, BATCH)
    all_words, difficult = defaultdict(list), defaultdict(list)
    for begin, batch in enumerate(stream):
        logits, gold = observed(initial, *batch)
        groups = classes[gold]
        mass = (logits.softmax(-1) * groups).sum(-1)
        correct = groups.gather(1, logits.argmax(-1, keepdim=True)).squeeze(1)
        hard = iter((~correct | (mass < CONFIDENCE)).tolist())
        for forms, _, stems in encoded[begin * BATCH:(begin + 1) * BATCH]:
            size = bisect_left(LENGTHS, len(forms))
            for position, label, infrequent in stems:
                item = (forms, position)
                all_words[label, size].append(item)
                if next(hard) and infrequent:
                    difficult[label, size].append(item)
        check(next(hard, None) is None, "unaligned bare word scores")
    strata = {tag: [k for k in sorted(difficult) if k[0] == tag] for tag in COARSE}
    check(all(sum(len(difficult[k]) for k in strata[tag]) >= 100 for tag in COARSE),
          "too few difficult rare words")
    inventory = {f"{g}/{n}": dict(uniform=len(all_words[g, n]), rare=len(v))
                 for (g, n), v in sorted(difficult.items())}
    return all_words, difficult, strata, inventory


def auxiliary_batches(pools, strata, weights, rng, vocab, device):
    items = []
    for _ in range(STEPS):
        batch = []
        for group in COARSE:
            buckets = strata[group]
            for bucket in rng.choices(buckets, weights=[len(weights[k]) for k in buckets], k=AUX_PER_GROUP):
                pool = pools[bucket]
                forms, index = pool[int(rng.random() * len(pool))]
                target = [None] * len(forms)
                target[index] = group
                batch.append((forms, target))
        items.extend(sorted(batch, key=lambda row: -len(row[0])))
    unknown_id = vocab["word"].index("<UNK>")
    for (words, chars, lengths), y in batches(items, vocab, device, AUX_BATCH):
        # The selected token keeps its characters and sentence context.
        yield (words.masked_fill(y >= len(SPECIAL), unknown_id), chars, lengths), y


def train(arm, model, vocab, replay, priors, source, anchor, aux, schedule, dev, classes, meta, *, output=OUT):
    student = copy.deepcopy(model)
    for module in student.modules():
        if isinstance(module, torch.nn.LSTM):
            module.train()
    head, body = [], []
    for name, parameter in student.named_parameters():
        enabled = name.startswith(ARMS["encoder"])
        parameter.requires_grad_(enabled)
        if enabled:
            (head if name.startswith("upos_clf.") else body).append(parameter)
    optimizer = torch.optim.AdamW([{"params": head, "lr": 0.00045},
                                   {"params": body, "lr": 0.0001}])
    history = [dict(step=0, development=development(student, dev, classes))]
    for step, ((i, j), auxiliary) in enumerate(zip(schedule, aux, strict=True), 1):
        optimizer.zero_grad(set_to_none=True)
        modern, tags = observed(student, *replay[i])
        logits, gold = observed(student, *source[j])
        lexical, group = observed(student, *auxiliary)
        allowed = logits.masked_fill(~classes[gold], -torch.inf)
        lexical_allowed = lexical.masked_fill(~classes[group], -torch.inf)
        partial = logits.logsumexp(1) - allowed.logsumexp(1)
        aux_loss = (lexical.logsumexp(1) - lexical_allowed.logsumexp(1)).mean()
        legacy = gold < len(COARSE)
        modern_anchor = 4 * F.kl_div(F.log_softmax(modern / 2, dim=-1),
                                     priors[i], reduction="batchmean")
        guide, keep = anchor[j]
        retention = F.kl_div(logits.log_softmax(-1), guide, reduction="none").sum(-1)
        loss = (F.cross_entropy(modern, tags) + modern_anchor
                + 0.5 * loss_for(partial, legacy) + 0.35 * loss_for(partial, ~legacy)
                + 0.25 * loss_for(retention, keep) + 0.6 * aux_loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head + body, 3.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 128 == 0:
            progress = development(student, dev, classes)
            history.append(dict(step=step, development=progress))
            print(meta["seed"], arm, step, {
                mode: sum(c["correct"] for c in values.values()) for mode, values in progress.items()
            }, flush=True)
    folder = output / str(meta["seed"]) / arm
    folder.mkdir(parents=True)
    saved = folder / "final.pt"
    torch.save(dict(lang="ar", vocab=vocab, source=meta["alignment"],
                    model={k: t.detach().cpu() for k, t in student.state_dict().items()}), saved)
    result = dict(meta, arm=arm, checkpoint=digest(saved), history=history)
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


@torch.no_grad()
def source_anchor(model, source, classes):
    targets = []
    for x, y in source:
        logits, gold = observed(model, x, y)
        group = classes[gold]
        probabilities = logits.softmax(-1)
        keep = (probabilities * group).sum(-1) >= CONFIDENCE
        keep &= group.gather(1, probabilities.argmax(-1, keepdim=True)).squeeze(1)
        targets.append((probabilities, keep))
    return targets


def fit(aligned, resume):
    device = "cuda"
    expected = pins(aligned)
    starting = prior_paths(expected)
    vocab, general = model_from_gguf(gguf.GGUFReader(GENERAL))
    general.to(device).eval()
    expand = load(SPLITTER)
    tags = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[tag in options for tag in tags] for options in GROUPS.values()],
                           dtype=torch.bool, device=device)
    weak = dict(vocab, upos=[*SPECIAL, *GROUPS])
    verses, held_dev, reserved, removed = load_verses(aligned)
    counts = frequencies(verses)
    source = [batch for view in views(verses, weak, expand, device).values() for batch in view]
    dev = views(held_dev, weak, expand, device)
    dev.update({f"{name}-unseen": batch for name, batch in views(unseen(held_dev, counts), weak, expand, device).items()})
    dev["modern"] = packed(modern_dev(SOURCE, reserved), vocab, expand, device)
    precision = precision_panel(held_dev)
    replay_rows = []
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            part, _, words, *_ = json.loads(line)
            if part == "train" and reserved.isdisjoint(keys(words)):
                replay_rows.append(line)
    report = {}
    for seed in SEEDS:
        rng = random.Random(seed + 200)
        chosen = [json.loads(line) for line in rng.sample(replay_rows, 8000)]
        replay = packed(((r[2], r[5]) for r in chosen), vocab, expand, device)
        with torch.no_grad():
            priors = [F.softmax(observed(general, x, y)[0] / 2, dim=-1) for x, y in replay]
        original = torch.load(starting[seed] / "final.pt", map_location="cpu", weights_only=True)
        check(original["vocab"] == vocab, "starting vocabulary changed")
        initial = Model(vocab)
        initial.load_state_dict(original["model"])
        initial.to(device).eval()
        uniform, rare, strata, inventory = replay_pools(verses, counts, expand, weak, initial, classes, device)
        print(seed, "bare auxiliary pools", inventory, flush=True)
        anchor = source_anchor(initial, source, classes)
        schedule = [(rng.randrange(len(replay)), rng.randrange(len(source))) for _ in range(STEPS)]
        for arm, pool in zip(ARMS_TO_FIT, (uniform, rare), strict=True):
            folder = OUT / str(seed) / arm
            torch.manual_seed(seed + 200)
            metadata = dict(seed=seed, steps=STEPS, auxiliary_pool=inventory, torch=str(torch.__version__),
                            replay_batches=len(replay), quran_batches=len(source), alignment=expected[str(aligned)],
                            initial=digest(starting[seed] / "final.pt"))
            if resume and (folder / "training.json").exists():
                result = read(folder / "training.json")
                check(all(result[name] == value for name, value in metadata.items())
                      and result["arm"] == arm and digest(folder / "final.pt") == result["checkpoint"],
                      "invalid saved checkpoint")
            else:
                auxiliary = auxiliary_batches(pool, strata, rare, random.Random(seed + 201), weak, device)
                result = train(arm, initial, vocab, replay, priors, source, anchor, auxiliary,
                               schedule, dev, classes, metadata)
            report[f"{seed}-{arm}"] = dict(
                result, export=emit_mixed(folder, precision, extra_precision=("pos.char.weight",)),
            )
    receipt = dict(inputs=expected, prerequisite=PRIOR_SHA, training_verses=len(verses),
                   development_verses=len(held_dev), removed=removed, arms=report)
    SEAL.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("sealed", digest(SEAL), flush=True)


def score(aligned, expected_seal, archive):
    check(digest(SEAL) == expected_seal, "fit changed before evaluation")
    receipt = read(SEAL)
    expected = pins(aligned)
    starting = prior_paths(expected)
    check(receipt["inputs"] == expected and receipt["prerequisite"] == PRIOR_SHA, "input changed")
    old_scores = read(PRIOR_REPORT.with_name("scores.json"))
    check(old_scores["seal"] == PRIOR_SHA, "wrong prerequisite evaluation")
    paths = {"general": GENERAL, "published": PARENT}
    refs = {}
    for seed, folder in starting.items():
        name = f"{seed}-prior"
        paths[name] = folder / "ar-mixed.gguf"
        refs[f"{seed}-rare"] = {"vs_prior": name, "vs_uniform": f"{seed}-uniform"}
    train_rows, dev, _, _ = load_verses(aligned)
    panels = precision_panel(dev)
    quantization = {}
    for name, value in receipt["arms"].items():
        folder = OUT / str(value["seed"]) / value["arm"]
        model = folder / "ar-mixed.gguf"
        check(digest(model) == value["export"]["model"]
              and digest(folder / "final.pt") == value["checkpoint"], "sealed checkpoint changed")
        paths[name] = model
        if value["arm"] == "rare":
            quantization[name] = q8_audit(folder, panels)
    report = dict(seal=expected_seal, quran={}, unseen={}, modern={}, raw={}, quantization=quantization)
    benchmark(aligned, train_rows, report, paths, refs, old_scores, "retention", archive)
    Path("ar.tafsir-rare-forms-scores.json").write_text(json.dumps(report, indent=2) + "\n")


def benchmark(aligned, train_rows, report, paths, refs, previous, previous_arm, archive):
    held = load_verses(aligned, test=True)
    labels = [tags for _, _, tags in held]
    unseen_labels = [tags for _, _, tags in unseen(held, frequencies(train_rows))]
    for mode, transform in (("pointed", lambda w: w), ("without-vowels", plain)):
        rows = [(s, [transform(w) for w in forms]) for s, forms, _ in held]
        guesses = evaluate(paths, rows, labels)
        report["quran"][mode] = category_results(rows, labels, guesses, refs)
        report["unseen"][mode] = category_results(
            rows, unseen_labels, guesses, refs, scopes={"extended": tuple(GROUPS), "legacy": COARSE},
        )
        for panel in ("quran", "unseen"):
            results = report[panel][mode]["extended"]
            for seed in SEEDS:
                old = previous[panel][mode]["extended"][f"{seed}-{previous_arm}"]
                actual = results[f"{seed}-prior"]
                check((actual["candidate_correct"], actual["tokens"]) == (old["candidate_correct"], old["tokens"]),
                      "prior Quran benchmark moved")
            print(panel, mode, [(name, r["candidate_correct"]) for name, r in results.items()], flush=True)
    evaluate_treebanks(report, paths, refs)
    if archive:
        report["passages"] = evaluate_passages(archive, paths, train_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--audit-archive", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.evaluate_seal:
        score(args.aligned, args.evaluate_seal, args.audit_archive)
    else:
        fit(args.aligned, args.resume)


if __name__ == "__main__":
    main()
