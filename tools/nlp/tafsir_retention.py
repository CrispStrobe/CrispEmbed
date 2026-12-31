"""Test whether matching Quranic word targets across spellings preserves POS gains."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
import subprocess

import gguf
import torch
from torch.nn import functional as F

from arabic_morph_pos import EXPECTED
from arabic_passage_audit import SHA as PASSAGE_SHA, SOURCE as PASSAGE_SOURCE, source_rows
from arabic_split_choice import screen
from augment_ar import plain
from compact_gguf import model_from_gguf
from eval_spans import evaluate as evaluate_spans, invoke, metrics, parse_spans, total
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import check, digest, read
from sequence_pos import ROOT
from tafsir_encoder_fit import ARMS, BATCH, modern_dev, observed, packed
from tafsir_grammar import (COARSE, GENERAL, GROUPS, OUT as PRIOR, PARENT, PRECISION, SEEDS, SOURCE, SPLITTER,
                            category_results, development, emit_mixed, key, load_verses, loss_for,
                            pins, precision_logits, precision_panel, q8_audit, same_payload, views)
from tafsir_pos_check import evaluate
from train_pos import Model, SPECIAL, batches
from train_split import load
from transfer_pos import SOURCES, inputs, keys


PREVIOUS = ROOT / "docs/validation/nlp/tafsir-grammar/fit.json"
PREVIOUS_SHA = "03473a7e489bb849b3d6a70d3a8161b13a8be4a1e82682500cd125c4c3153628"
OUT = Path("tafsir-retention")
SEALED = Path("ar.tafsir-retention-fit.json")
STEPS = 512
ARMS_TO_FIT = ("repeat", "retention")
MIN_MASS = 0.7


def previous_models(expected):
    check(digest(PREVIOUS) == PREVIOUS_SHA, "wrong prerequisite fit")
    previous = read(PREVIOUS)
    check(previous["inputs"] == expected, "prerequisite input hashes changed")
    for result in previous["arms"].values():
        folder = PRIOR / str(result["seed"]) / result["arm"]
        check(digest(folder / "final.pt") == result["checkpoint"]
              and digest(folder / "ar-mixed.gguf") == result["export"]["model"],
              "prerequisite weights changed")
    return previous


def load_student(seed, arm, vocab, device):
    checkpoint = torch.load(PRIOR / str(seed) / arm / "final.pt", map_location="cpu", weights_only=True)
    check(checkpoint["vocab"] == vocab, "unexpected checkpoint vocabulary")
    model = Model(vocab)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def paired_training(rows, vocab, expand, device):
    """Align predictions by original written word through each spelling's splits."""
    forms_by_view = ([], [])
    word_id = 0
    for _, words, labels in rows:
        expanded = [expand(words), expand([plain(w) for w in words])]
        if any(len(forms) > 512 or max(map(len, forms)) > 512 for forms, _ in expanded):
            continue
        ids = [i for i, label in enumerate(labels, word_id) if label is not None]
        word_id += len(words)
        for view, (forms, reps) in zip(forms_by_view, expanded, strict=True):
            check(len(reps) == len(labels) and all(a < b for a, b in zip(reps, reps[1:])),
                  "splitter changed the source word order")
            targets = [None] * len(forms)
            for rep, gold in zip(reps, labels, strict=True):
                targets[rep] = gold
            view.append((forms, targets, ids))
    result = []
    for view in forms_by_view:
        view.sort(key=lambda row: -len(row[0]))
        sequence = batches([(forms, tags) for forms, tags, _ in view], vocab, device, BATCH)
        for begin, batch in enumerate(sequence):
            ids = [i for _, _, row in view[begin * BATCH:(begin + 1) * BATCH] for i in row]
            result.append((*batch, torch.tensor(ids, device=device)))
    return result, word_id


@torch.no_grad()
def teachers(control, grammar, training, words, classes):
    tags = classes.shape[-1]
    device = classes.device
    quality = torch.full((words,), -1.0, device=device)
    targets = torch.zeros((words, tags), device=device)
    accepted = []
    for x, y, ids in training:
        old, labels = observed(control, x, y)
        new, _ = observed(grammar, x, y)
        bits = classes[labels]
        scores = torch.where((labels < len(COARSE))[:, None], old, new).softmax(-1)
        mass = (scores * bits).sum(-1)
        correct = bits.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
        better = correct & (mass >= MIN_MASS) & (mass > quality[ids])
        update = ids[better]
        quality[update] = mass[better]
        targets[update] = scores[better]
        accepted.append((ids, labels, correct & (mass >= MIN_MASS)))
    coverage = Counter()
    for ids, labels, own in accepted:
        for i, name in enumerate(GROUPS):
            group = labels == i
            coverage[name] += int((group & (quality[ids] >= 0)).sum())
            coverage[name + "_other_view_only"] += int((group & ~own & (quality[ids] >= 0)).sum())
    return targets, quality >= 0, dict(coverage)


def train_arm(arm, model, vocab, replay, priors, training, guide, schedule, dev, classes, metadata):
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
    optimizer = torch.optim.AdamW([{"params": head, "lr": 0.00055},
                                   {"params": body, "lr": 0.000125}])
    history = [dict(step=0, development=development(student, dev, classes))]
    teacher, known = guide
    for step, (i, j) in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        modern, tags = observed(student, *replay[i])
        x, y, ids = training[j]
        logits, gold = observed(student, x, y)
        allowed = logits.masked_fill(~classes[gold], -torch.inf)
        partial = logits.logsumexp(1) - allowed.logsumexp(1)
        legacy = gold < len(COARSE)
        anchor = 4 * F.kl_div(F.log_softmax(modern / 2, dim=-1),
                              priors[i], reduction="batchmean")
        loss = (F.cross_entropy(modern, tags) + anchor
                + 0.5 * loss_for(partial, legacy) + 0.35 * loss_for(partial, ~legacy))
        if arm == "retention":
            kl = F.kl_div(logits.log_softmax(-1), teacher[ids], reduction="none").sum(-1)
            valid = known[ids]
            loss += 0.6 * loss_for(kl, valid & legacy) + 0.35 * loss_for(kl, valid & ~legacy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head + body, 3.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 128 == 0:
            progress = development(student, dev, classes)
            history.append(dict(step=step, development=progress))
            print(metadata["seed"], arm, step, {
                mode: (sum(c["correct"] for c in values.values()),
                       sum(values[c]["correct"] for c in COARSE) if mode != "modern" else None)
                for mode, values in progress.items()
            }, flush=True)
    folder = OUT / str(metadata["seed"]) / arm
    folder.mkdir(parents=True)
    checkpoint = folder / "final.pt"
    torch.save(dict(lang="ar", vocab=vocab, source=metadata["alignment"],
                    model={k: t.detach().cpu() for k, t in student.state_dict().items()}), checkpoint)
    result = dict(metadata, arm=arm, checkpoint=digest(checkpoint), history=history)
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def fit(aligned, resume):
    device = "cuda"
    expected = pins(aligned)
    previous = previous_models(expected)
    vocab, general = model_from_gguf(gguf.GGUFReader(GENERAL))
    general.to(device).eval()
    expand = load(SPLITTER)
    tags = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[tag in options for tag in tags] for options in GROUPS.values()],
                           dtype=torch.bool, device=device)
    weak = dict(vocab, upos=[*SPECIAL, *GROUPS])
    verses, held_dev, reserved, removed = load_verses(aligned)
    training, words = paired_training(verses, weak, expand, device)
    dev = views(held_dev, weak, expand, device)
    dev["modern"] = packed(modern_dev(SOURCE, reserved), vocab, expand, device)
    forms = precision_panel(held_dev)
    replay_rows = []
    with SOURCE.open(encoding="utf-8") as lines:
        for line in lines:
            part, _, words_modern, *_ = json.loads(line)
            if part == "train" and reserved.isdisjoint(keys(words_modern)):
                replay_rows.append(line)
    report = {}
    for seed in SEEDS:
        rng = random.Random(seed + 100)
        chosen = [json.loads(line) for line in rng.sample(replay_rows, 8000)]
        replay = packed(((r[2], r[5]) for r in chosen), vocab, expand, device)
        with torch.no_grad():
            priors = [F.softmax(observed(general, x, y)[0] / 2, dim=-1) for x, y in replay]
        initial = load_student(seed, "grammar", vocab, device)
        control = load_student(seed, "control", vocab, device)
        target, known, coverage = teachers(control, initial, training, words, classes)
        print(seed, "training teacher coverage", coverage, flush=True)
        schedule = [(rng.randrange(len(replay)), rng.randrange(len(training))) for _ in range(STEPS)]
        for arm in ARMS_TO_FIT:
            folder = OUT / str(seed) / arm
            torch.manual_seed(seed + 100)
            metadata = dict(seed=seed, steps=STEPS, teacher_coverage=coverage, torch=str(torch.__version__),
                            replay_batches=len(replay), quran_batches=len(training),
                            alignment=expected[str(aligned)],
                            initial=previous["arms"][f"{seed}-grammar"]["checkpoint"],
                            legacy_teacher=previous["arms"][f"{seed}-control"]["checkpoint"])
            if resume and (folder / "training.json").exists():
                result = read(folder / "training.json")
                check(all(result[name] == value for name, value in metadata.items())
                      and result["arm"] == arm and digest(folder / "final.pt") == result["checkpoint"],
                      "invalid saved checkpoint")
            else:
                result = train_arm(arm, initial, vocab, replay, priors, training, (target, known),
                                   schedule, dev, classes, metadata)
            report[f"{seed}-{arm}"] = dict(result, export=emit_mixed(folder, forms))
    receipt = dict(inputs=expected, prerequisite=PREVIOUS_SHA, training_verses=len(verses),
                   development_verses=len(held_dev), removed=removed, arms=report)
    SEALED.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("sealed", digest(SEALED), flush=True)


def evaluate_treebanks(report, paths, references):
    manifest = read(MANIFEST) | read(SOURCES)
    report["modern_inputs"] = {name: manifest[name]["splits"]["test"] for name in EXPECTED}
    for name, expected in EXPECTED.items():
        sentences, coverage = inputs({"splits": {"test": report["modern_inputs"][name]}}, Path("data"))
        gold = [[tag if tag in POS else None for tag in s.tags] for s in sentences]
        guesses = evaluate(paths, [(0, s.forms) for s in sentences], gold)
        native = compare(gold, guesses["general"], guesses["general"], draws=1)
        check((native["candidate_correct"], native["tokens"]) == expected, "baseline did not reproduce")
        report["modern"][name] = {
            k: dict(compare(gold, guesses["published"], pred),
                    vs_general=compare(gold, guesses["general"], pred),
                    **{label: compare(gold, guesses[ref], pred)
                       for label, ref in references.get(k, {}).items()})
            for k, pred in guesses.items()
        }
        print(name, [(k, r["candidate_correct"]) for k, r in report["modern"][name].items()], flush=True)
        report["raw"][name] = {
            arm: metrics(total(evaluate_spans(Path("build/eval-crisp-ar"), model, "ar", sentences,
                                              tag_rows=guesses[arm]).values()),
                         total(coverage.values()))["span_pos"]
            for arm, model in paths.items()
        }


def evaluate_passages(archive, paths, train):
    check(digest(archive) == PASSAGE_SHA, "wrong independent passage archive")
    rows, _ = source_rows(archive)
    excluded, overlap = screen(rows, {"train", "dev"})
    train_keys = {k for _, forms, _ in train for k in keys(forms)}
    quran_overlap = {i for i, row in enumerate(rows) if not train_keys.isdisjoint(keys(row.forms))}
    reserved = excluded | quran_overlap
    report = dict(source=PASSAGE_SOURCE, sha256=PASSAGE_SHA, overlap=overlap,
                  quran_excluded=len(quran_overlap), screened={})
    for register in ("classical", "modern"):
        scoped = [row for i, row in enumerate(rows)
                  if i not in reserved and (row.work.startswith("CB-") == (register == "classical"))]
        texts = [row.text for row in scoped]
        gold = [dict(zip(row.spans, row.tags, strict=True)) for row in scoped]
        predictions = {}
        for arm, model in paths.items():
            native = invoke(Path("build/eval-crisp-ar"), model, "ar", texts, raw=True)
            predictions[arm] = [
                {(start, end): "CONJ" if tag in ("CCONJ", "SCONJ") else tag
                 for start, end, tag in parse_spans(line, text)}
                for line, text in zip(native, texts, strict=True)
            ]
        spans = [[span for span in ref if all(span in predictions[arm][i] for arm in paths)]
                 for i, ref in enumerate(gold)]
        targets = [[ref[span] for span in shared] for ref, shared in zip(gold, spans, strict=True)]
        guesses = {arm: [[p[span] for span in shared] for p, shared in zip(found, spans, strict=True)]
                   for arm, found in predictions.items()}
        report["screened"][register] = dict(
            passages=len(scoped), aligned=sum(map(len, gold)), common=sum(map(len, spans)),
            scores={arm: compare(targets, guesses["published"], guess) for arm, guess in guesses.items()},
        )
    return report


def precision_ablation(folder, panels):
    full, checkpoint = folder / "ar-f32.gguf", folder / "final.pt"
    batches = {
        "without-character": ("pos.chars.weight", "pos.trans.weight"),
        "without-context": tuple(n for n in PRECISION if n.startswith(("pos.l", "pos.gate", "pos.highway"))),
        "without-classifier": ("pos.upos_hid.weight", "pos.upos_clf.weight"),
        "with-character-table": (),
    }
    paths = {name: folder / f"ar-{name}.gguf" for name in batches}
    published = {t.name: t for t in gguf.GGUFReader(PARENT).tensors}
    recipes = {}
    for name, removed in batches.items():
        overrides = [n for n in PRECISION if n not in removed]
        if name == "with-character-table":
            overrides.append("pos.char.weight")
        path = paths[name]
        subprocess.run(
            ["build/crispembed-quantize", full, path, "q8_0",
             *(arg for n in overrides for arg in ("--tensor-type", f"{n}=f16"))],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        stored = {t.name: t for t in gguf.GGUFReader(path).tensors}
        for n in overrides:
            check(stored[n].tensor_type == gguf.GGMLQuantizationType.F16, f"lost F16 override for {n}")
        for n in removed:
            check(stored[n].tensor_type == gguf.GGMLQuantizationType.Q8_0, f"expected Q8 for {n}")
        for n, tensor in stored.items():
            if not n.startswith("pos.") or n == "pos.word.weight":
                check(same_payload(published[n], tensor), f"ablation changed frozen tensor {n}")
        recipes[name] = dict(sha256=digest(path), bytes=path.stat().st_size, f16=overrides)
    details = folder / "precision-ablation.json"
    subprocess.run(
        ["python", "tools/nlp/pos_parity.py", "build/eval-crisp-ar", "ar", details, *paths.values(),
         "--compact", checkpoint, "--split", SPLITTER, "--diff", "build/crispembed-diff-arabic"],
        check=True,
    )
    receipt = read(details)
    for name, path in paths.items():
        recipes[name]["fixed_precision"] = receipt["models"][str(path)]
    return dict(recipes=recipes, development_precision=precision_logits(checkpoint, paths, panels))


def score(aligned, seal, archive):
    check(digest(SEALED) == seal, "fit changed before evaluation")
    receipt = read(SEALED)
    expected = pins(aligned)
    previous_models(expected)
    prior_scores = read(PREVIOUS.with_name("scores.json"))
    check(prior_scores["seal"] == PREVIOUS_SHA, "wrong prerequisite evaluation")
    check(receipt["inputs"] == expected and receipt["prerequisite"] == PREVIOUS_SHA, "input changed")
    paths = {"general": GENERAL, "published": PARENT}
    refs = {}
    for seed in SEEDS:
        previous_key = f"{seed}-prior"
        paths[previous_key] = PRIOR / str(seed) / "grammar" / "ar-mixed.gguf"
        refs[f"{seed}-retention"] = {"vs_prior": previous_key, "vs_repeat": f"{seed}-repeat"}
    train, dev, _, _ = load_verses(aligned)
    forms_seen = {key(w) for _, forms, tags in train for w, tag in zip(forms, tags, strict=True) if tag}
    quantization = {}
    precision = precision_panel(dev)
    for arm, result in receipt["arms"].items():
        folder = OUT / str(result["seed"]) / result["arm"]
        path = folder / "ar-mixed.gguf"
        check(digest(path) == result["export"]["model"]
              and digest(folder / "final.pt") == result["checkpoint"], "sealed weights changed")
        paths[arm] = path
        if result["arm"] == "retention":
            quantization[arm] = dict(q8=q8_audit(folder, precision), ablation=precision_ablation(folder, precision))
    held = load_verses(aligned, test=True)
    labels = [tags for _, _, tags in held]
    novel = [[tag if key(w) not in forms_seen else None for w, tag in zip(forms, tags, strict=True)]
             for _, forms, tags in held]
    report = dict(seal=seal, quran={}, unseen={}, modern={}, raw={}, quantization=quantization)
    for view, transform in (("pointed", lambda w: w), ("without-vowels", plain)):
        rows = [(surah, [transform(w) for w in forms]) for surah, forms, _ in held]
        guesses = evaluate(paths, rows, labels)
        report["quran"][view] = category_results(rows, labels, guesses, refs)
        for seed in SEEDS:
            expected_name = f"{seed}-grammar"
            original = prior_scores["quran"][view]["extended"][expected_name]
            actual = report["quran"][view]["extended"][f"{seed}-prior"]
            check((actual["candidate_correct"], actual["tokens"])
                  == (original["candidate_correct"], original["tokens"]), "prior Quran score drifted")
        print(view, [(name, r["candidate_correct"]) for name, r in report["quran"][view]["extended"].items()],
              flush=True)
        report["unseen"][view] = category_results(
            rows, novel, guesses, refs, scopes={"extended": tuple(GROUPS), "legacy": COARSE}
        )
    evaluate_treebanks(report, paths, refs)
    if archive:
        report["passages"] = evaluate_passages(archive, paths, train)
    Path("ar.tafsir-retention-scores.json").write_text(json.dumps(report, indent=2) + "\n")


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
