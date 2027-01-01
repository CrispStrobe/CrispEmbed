"""Distill the Arabic clitic consensus into a single native splitter."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import arabic_literal_selection as literal
from cheikho_clitic_projection import trace_rows
from eval_spans import Sentence
from hebrew_specialist_ablation import replace_split
from prepare_ud import MANIFEST
from report_refinement import V3, check, digest, read
from train_split import Classifier, decisions, decode, edit, inputs
from transfer_pos import SOURCES, keys

FOLDER = Path("ar-single-pass")
FIT = FOLDER / "fit.json"
SCORES = FOLDER / "scores.json"
CHECKPOINT = Path("ar.split.pt")
REFERENCE = V3.parent / "arabic-literal-selection"
TRAIN_TOKENS = 50000
EPOCHS = 3
SEED = 270101
ARMS = ("gold", "distilled")
TEACHER_WEIGHT = .45


def sample(folds):
    blocked = {key for examples, _ in folds.values() for row, _ in examples for key in keys(row.forms)}
    pool = defaultdict(list)
    excluded = Counter()
    with literal.native.TRAINING.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            part, work, forms, groups, reps, *_ = json.loads(line)
            if part != "train" or not 4 <= len(forms) <= 64:
                continue
            register = "modern" if work == "iahlt-ar" else "literary"
            if any(key in blocked for key in keys(forms)):
                excluded[register] += 1
                continue
            rank = hashlib.sha256(f"{SEED}:{index}".encode()).digest()
            pool[register].append((rank, forms, groups, reps))
    result, counts = [], {}
    for register, values in sorted(pool.items()):
        selected, words = [], 0
        for _, forms, groups, reps in sorted(values, key=lambda row: row[0]):
            if words + len(forms) <= TRAIN_TOKENS:
                selected.append((forms, groups, reps))
                words += len(forms)
        result.extend(selected)
        counts[register] = dict(words=words, sentences=len(selected), overlapping_sentences_excluded=excluded[register])
    check(set(counts) == {"modern", "literary"}, "both permitted registers are required")
    return result, counts


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Classifier(len(checkpoint["rules"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def written(form, output):
    parts, _ = output
    return tuple(parts) if "".join(parts) == form else (form,)


def expanded(rows, features, model, state):
    guesses = decisions(model, features)
    result = []
    offset = 0
    for words, _, _ in rows:
        stop = offset + len(words)
        result.extend(decode(words, guesses[offset:stop], state["rules"], state["margin"]))
        offset = stop
    check(offset == len(guesses), "unconsumed teacher guesses")
    return result


def choose_teacher(words, release, ordinary, affix):
    result = []
    changed = 0
    for form, baseline, first, second in zip(words, release, ordinary, affix, strict=True):
        agreed = written(form, first) == written(form, second) != written(form, baseline)
        result.append(second if agreed else baseline)
        changed += agreed
    return result, changed


def training_tensors(rows, models):
    words = [form for forms, _, _ in rows for form in forms]
    x = inputs(rows, "cpu")
    release = models["released"]
    rule_ids = {tuple(rule): i for i, rule in enumerate(release[1]["rules"])}
    true = [rule_ids.get(edit(word, tuple(parts), rep), -1) if parts else -1
            for forms, groups, reps in rows for word, parts, rep in zip(forms, groups, reps, strict=True)]
    traces = {name: expanded(rows, x, model, checkpoint) for name, (model, checkpoint) in models.items()}
    predictions, changed = choose_teacher(words, traces["released"], traces["ordinary"], traces["affix"])
    soft = [rule_ids.get(edit(word, tuple(parts), rep), -1)
            for word, (parts, rep) in zip(words, predictions, strict=True)]
    check(len(words) == len(true) == len(soft), "trainer targets changed written boundaries")
    known = torch.tensor(true) >= 0
    y, z = torch.tensor(true)[known], torch.tensor(soft)[known]
    return (x[known], y, z), dict(total=len(words), representable_gold=int(known.sum()),
                                 representable_teacher=int((z >= 0).sum()),
                                 consensus_changes=changed,
                                 gold_teacher_disagreements=int(((z >= 0) & (y != z)).sum()))


def teacher_parity(folds, models, paths):
    result = {}
    for name, checkpoint in models.items():
        rows = [row for examples, _ in folds.values() for row, _ in examples[:35]]
        texts = [" ".join(row.forms) for row in rows]
        gold = [(row.forms, None, None) for row in rows]
        decoded = expanded(gold, inputs(gold, "cpu"), *checkpoint)
        native = trace_rows(literal.native.BINARY, paths[name], texts, raw=False)
        words = [word for row in rows for word in row.forms]
        traces = [item for sent in native for item in sent.values()]
        agrees = sum(written(word, parts) == literal.expanded(word, item)
                     for word, parts, item in zip(words, decoded, traces, strict=True))
        check(agrees == len(words), f"{name} teacher and native literal components disagree")
        result[name] = dict(tokens=len(words), literal_partitions_equal=agrees)
    return result


def calibration(paths, folds):
    result = {name: {} for name in paths}
    usable = {key: (examples, [" ".join(row.forms) for row, _ in examples])
              for key, (examples, _) in folds.items()}
    for name, model in paths.items():
        for key, (examples, texts) in usable.items():
            output = trace_rows(literal.native.BINARY, model, texts, raw=False)
            result[name][key] = literal.calibration_counts(examples, texts, output)
    return result


def train_arm(arm, release, tensors, paths, folds, base):
    torch.manual_seed(SEED)
    model = deepcopy(release[0]).train()
    original = release[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    x, hard, soft = tensors
    weight = torch.where(soft >= 0, TEACHER_WEIGHT if arm == "distilled" else 0., 0.)
    outputs, best, chosen = {}, None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED + epoch))
        for idx in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            expert = F.cross_entropy(logits, hard[idx], reduction="none")
            agreement = F.cross_entropy(logits, soft[idx].clamp_min(0), reduction="none")
            loss = torch.lerp(expert, agreement, weight[idx]).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        stem = FOLDER / f"{arm}-{epoch}"
        checkpoint, gguf = stem.with_suffix(".pt"), stem.with_suffix(".gguf")
        torch.save(dict(model=model.state_dict(), rules=original["rules"], margin=original["margin"],
                        epoch=epoch), checkpoint)
        export = replace_split(paths["released"], checkpoint, gguf)
        check(export["preserved_tensors"] == 42, "export changed frozen tagger")
        result = calibration({arm: gguf}, folds)[arm]
        edits = {key: {metric: values[metric] - base[key][metric] for metric in ("pos_correct", "boundary_correct")}
                 for key, values in result.items()}
        pos = [delta["pos_correct"] for delta in edits.values()]
        bounds = [delta["boundary_correct"] for delta in edits.values()]
        safe = min(pos) >= 0 and min(bounds) >= 0 and sum(bounds) > 0
        quality = (safe, min(0, min(pos)), min(0, min(bounds)), sum(bounds), sum(pos), -epoch)
        outputs[str(epoch)] = dict(export=export, calibration=result, deltas=edits, passes_calibration=safe)
        if best is None or quality > best:
            best, chosen = quality, epoch
        print(arm, epoch, edits, "calibration", safe, flush=True)
    return dict(chosen=chosen, epochs=outputs)


def fit():
    torch.manual_seed(SEED)
    literal.native.validate()
    source_digest = read(V3.parent / "distilled/distillation.json")["ar"]["splitter"]
    check(digest(CHECKPOINT) == source_digest, "wrong loaded release splitter")
    paths, _ = literal.models()
    models = {name: load(path) for name, path in dict(literal.native.CHECKPOINTS, released=CHECKPOINT).items()}
    reference = read(REFERENCE / "fit.json")
    check(reference["gate"] == dict(arm="affix", mode="any", same_pos=False, votes=2),
          "unexpected archived clitic consensus")
    folds = literal.partitions()
    rows, counts = sample(folds)
    parity = teacher_parity(folds, models, paths)
    tensors, supervision = training_tensors(rows, models)
    print("sample", counts, supervision, "teacher parity", parity, flush=True)
    base = calibration({"released": paths["released"]}, folds)["released"]
    FOLDER.mkdir(exist_ok=True)
    result = dict(seed=SEED, maximum_train_words_per_register=TRAIN_TOKENS, teacher_weight=TEACHER_WEIGHT,
                  pins=dict(replay=digest(literal.native.TRAINING), native=digest(literal.native.BINARY),
                            scorer=digest(Path(__file__)), clitic_fit=digest(REFERENCE / "fit.json"),
                            checkpoints={name: digest(path) for name, path in
                                         dict(literal.native.CHECKPOINTS, released=CHECKPOINT).items()},
                            models={name: digest(path) for name, path in paths.items()}),
                  sampling=counts, supervision=supervision, teacher_parity=parity, released_calibration=base,
                  arms={arm: train_arm(arm, models["released"], tensors, paths, folds, base) for arm in ARMS})
    FIT.write_text(json.dumps(result, indent=2) + "\n")
    print("sealed", digest(FIT), {arm: result["arms"][arm]["chosen"] for arm in ARMS}, flush=True)


def candidates(seal):
    check(digest(FIT) == seal, "changed single-pass training seal")
    fit_record = read(FIT)
    release = literal.native.MODELS["released"]
    check(digest(release) == fit_record["pins"]["models"]["released"]
          and digest(literal.native.TRAINING) == fit_record["pins"]["replay"]
          and digest(literal.native.BINARY) == fit_record["pins"]["native"]
          and digest(Path(__file__)) == fit_record["pins"]["scorer"], "sealed inputs changed")
    result = {literal.RELEASED: release}
    for arm, variant in fit_record["arms"].items():
        epoch = variant["chosen"]
        path = FOLDER / f"{arm}-{epoch}.gguf"
        check(digest(path) == variant["epochs"][str(epoch)]["export"]["sha256"], "changed fitted GGUF")
        result[arm] = path
    return result


def outside(groups, paths, scorer, key):
    texts = [" ".join(form for form, _ in group) for group in groups]
    rows = [Sentence([form for form, _ in group], [], None, None, key) for group in groups]
    excluded, overlap = literal.native.screen(rows, {"train", "dev"})
    traces = literal.traces(paths, texts, raw=True)
    return dict(overlap=overlap, arms={arm: scorer(groups, texts, traced, excluded)
                                      for arm, traced in traces.items()})


def evaluate(seal, wiki_path, noor_path):
    paths = candidates(seal)
    report = dict(seal=seal, treebanks={})
    manifest = read(MANIFEST) | read(SOURCES)
    previous = read(REFERENCE / "scores.json")["treebanks"]
    protected = read(REFERENCE / "composition.json")["treebanks"]
    for name in ("padt", "ar_pud"):
        treebank = literal.evaluate_ud(paths, None, manifest[name], name)
        treebank["arms"].pop("selected")
        actual = json.dumps(treebank["arms"]["released"], sort_keys=True)
        archived = json.dumps(previous[name]["arms"]["released"], sort_keys=True)
        check(actual == archived, f"{name}: released literal trace drift")
        treebank["consensus"] = {scope: previous[name]["arms"]["selected"][scope]
                                 for scope in ("all", "screened", "raw", "raw_screened")}
        treebank["archived_pos"] = protected[name]["written"]
        report["treebanks"][name] = treebank
    groups, _ = literal.wiki.load(wiki_path)
    report["wikinews"] = outside(groups, paths, literal.wiki.evaluate, "wikinews")
    words, _ = literal.noor.load(noor_path)
    groups = [words[i:i + literal.noor.CHUNK] for i in range(0, len(words), literal.noor.CHUNK)]
    report["noorghateh"] = outside(groups, paths, lambda g, _, t, e: literal.noor.score(g, t, e), "noorghateh")
    report["both_treebanks_written_improved"] = {
        arm: all(entry["arms"][arm][scope]["correct"] > entry["archived_pos"][scope]["correct"]
                 for entry in report["treebanks"].values() for scope in ("all", "screened")) for arm in ARMS}
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    parser.add_argument("--wikinews", type=Path)
    parser.add_argument("--noorghateh", type=Path)
    args = parser.parse_args()
    if any((args.evaluate_seal, args.wikinews, args.noorghateh)) and not all((args.evaluate_seal, args.wikinews,
                                                                             args.noorghateh)):
        parser.error("evaluation requires the sealed fit and both independent reference files")
    torch.set_num_threads(1)
    if args.evaluate_seal:
        evaluate(args.evaluate_seal, args.wikinews, args.noorghateh)
    else:
        fit()


if __name__ == "__main__":
    main()
