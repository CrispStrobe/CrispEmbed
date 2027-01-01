"""Recalibrate Arabic written POS on actual native splitter activations."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np
import torch
from torch.nn import functional as F

import arabic_contrast_pos as export
import arabic_literal_selection as literal
from arabic_single_pass_split import outside
from eval_spans import Sentence
from hebrew_specialist_ablation import replace_split
from prepare_ud import MANIFEST
from report_refinement import V3, check, digest, read
from transfer_pos import SOURCES, keys

FOLDER = Path("ar-native-pos")
FIT = FOLDER / "fit.json"
SCORES = FOLDER / "scores.json"
SPLITTER = Path("distilled-3.pt")
PREVIOUS = V3.parent / "arabic-single-pass"
TRAIN_WORDS = 34000
SEED = 270102
STEPS = (80, 160, 240)
ARMS = ("released_context", "distilled_context")
PRECISIONS = ("f32", "f16", "q8_0")
REP = "distilled_splitter"
RETENTION = .99


@dataclass
class Panel:
    written: torch.Tensor
    written_logits: torch.Tensor
    clitics: torch.Tensor
    clitic_logits: torch.Tensor


def models():
    literal.native.validate()
    FOLDER.mkdir(exist_ok=True)
    release = literal.native.MODELS["released"]
    earlier = read(PREVIOUS / "fit.json")["arms"]["distilled"]
    epoch = str(earlier["chosen"])
    prior = earlier["epochs"][epoch]["export"]
    check(SPLITTER.stem == f"distilled-{epoch}" and digest(SPLITTER) == prior["splitter"], "wrong distilled splitter")
    adapted = FOLDER / "distilled-q8.gguf"
    exported = replace_split(release, SPLITTER, adapted)
    check(exported["sha256"] == prior["sha256"] and exported["preserved_tensors"] == 42,
          "distilled splitter changed")
    columns = literal.native.vocabulary()
    return {literal.RELEASED: release, REP: adapted}, columns


def sample(folds):
    blocked = {key for examples, _ in folds.values() for row, _ in examples for key in keys(row.forms)}
    pool = defaultdict(list)
    skipped = Counter()
    with literal.native.TRAINING.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            part, work, forms, _, _, tags, *_ = json.loads(line)
            if part != "train" or not 4 <= len(forms) <= 64:
                continue
            register = "modern" if work == "iahlt-ar" else "literary"
            if any(key in blocked for key in keys(forms)):
                skipped[register] += 1
                continue
            order = hashlib.sha256(f"{SEED}:{i}".encode()).digest()
            pool[register].append((order, Sentence(forms, tags, None, None, work)))
    chosen, counts = [], {}
    for register, records in sorted(pool.items()):
        words, rows = 0, []
        for _, row in sorted(records, key=lambda r: r[0]):
            if words + len(row.forms) <= TRAIN_WORDS:
                rows.append(row)
                words += len(row.forms)
        counts[register] = dict(words=words, sentences=len(rows), overlap_removed=skipped[register],
                                proper_names=sum(row.tags.count("PROPN") for row in rows))
        chosen.extend(rows)
    check(set(counts) == {"modern", "literary"}, "missing training register")
    return chosen, counts


def activations(path, rows, columns):
    model = gguf.GGUFReader(path)
    matrix = next(t for t in model.tensors if t.name == export.CLASSIFIER[0])
    width = int(matrix.shape[0])
    labels = len(columns) + 4
    written, written_y, clitics, clitic_y = [], [], [], []
    # Small blocks limit the memory used by the text diagnostic.
    for offset in range(0, len(rows), 256):
        group = rows[offset:offset + 256]
        texts = [" ".join(row.forms) for row in group]
        completed = subprocess.run([literal.native.BINARY, path, "ar", "--pos-activations"],
                                   input="\n".join(texts) + "\n", encoding="utf-8",
                                   stdout=subprocess.PIPE, check=True)
        for row, line in zip(group, completed.stdout.splitlines(), strict=True):
            representatives, hidden, scores = line.split("|")
            representative = np.fromstring(representatives, sep=" ", dtype=np.int64)
            x = np.fromstring(hidden, sep=" ", dtype=np.float32).reshape(-1, width)
            y = np.fromstring(scores, sep=" ", dtype=np.float32).reshape(-1, labels)
            check(len(representative) == len(row.forms) and len(x) == len(y)
                  and np.all(np.diff(representative) > 0) and representative[-1] < len(x)
                  and representative[0] >= 0 and np.isfinite(x).all() and np.isfinite(y).all(),
                  "invalid native activation alignment")
            other = np.ones(len(x), dtype=bool)
            other[representative] = False
            written.append(x[representative])
            written_y.append(y[representative, 4:])
            clitics.append(x[other])
            clitic_y.append(y[other, 4:])
    return Panel(*(torch.from_numpy(np.concatenate(group)) for group in (written, written_y, clitics, clitic_y)))


def parity(path, rows, columns):
    captured = activations(path, rows, columns)
    expected, _, _ = literal.native.infer(path, [" ".join(row.forms) for row in rows], len(columns) + 4, False)
    check(np.array_equal(captured.written_logits.numpy(), expected.astype(np.float32)),
          "native representative readout changed the logits")
    return dict(written_words=len(captured.written), extra_components=len(captured.clitics))


def label_ids(rows, columns):
    lookup = {name: i for i, name in enumerate(columns)}
    return torch.tensor([lookup.get(tag, -100) for row in rows for tag in row.tags])


def load_head(path):
    source = gguf.GGUFReader(path)
    fields = {t.name: t for t in source.tensors}
    return tuple(torch.from_numpy(gguf.quants.dequantize(fields[key].data, fields[key].tensor_type).copy())
                 for key in export.CLASSIFIER)


def write_head(source, path, head):
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(path, "crisp_nlp_v3")
    for name, field in reader.fields.items():
        if not name.startswith("GGUF.") and name != "general.architecture":
            writer.add_key_value(name, field.contents(), *field.types)
    changed = {key: value.detach().cpu().contiguous().numpy() for key, value in zip(export.CLASSIFIER, head, strict=True)}
    for tensor in reader.tensors:
        if tensor.name in changed:
            writer.add_tensor(tensor.name, changed[tensor.name])
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    fitted = {tensor.name: tensor for tensor in gguf.GGUFReader(path).tensors}
    for tensor in reader.tensors:
        if tensor.name not in changed:
            reproduced = fitted[tensor.name]
            check(reproduced.tensor_type == tensor.tensor_type
                  and np.array_equal(reproduced.data.view(np.uint8), tensor.data.view(np.uint8)),
                  f"frozen tensor changed: {tensor.name}")


def metrics(y, written, parts, baseline):
    valid = y >= 0
    before = baseline.written_logits.argmax(1)
    after = written.argmax(1)
    matches = int((parts.argmax(1) == baseline.clitic_logits.argmax(1)).sum())
    return dict(correct=int((after == y).sum()), tokens=int(valid.sum()),
                delta=int((after == y).sum() - (before == y).sum()),
                nonrepresentative_agreement=matches / len(parts), nonrepresentative_total=len(parts))


def quality(folds):
    deltas = [row["delta"] for row in folds.values()]
    retained = min(row["nonrepresentative_agreement"] for row in folds.values())
    passes = min(deltas) >= 0 and sum(deltas) > 0 and retained >= RETENTION
    return passes, min(min(deltas), 0), sum(deltas), retained


def checkpoint_fit(view, anchor, teacher, y, head, development):
    weight, bias = head[0][4:], head[1][4:]
    shift = torch.zeros_like(weight, requires_grad=True)
    intercept = torch.zeros_like(bias, requires_grad=True)
    optimizer = torch.optim.AdamW((shift, intercept), lr=.00025, weight_decay=0)
    rng = torch.Generator().manual_seed(SEED)
    valid = torch.where(y >= 0)[0]
    changed = teacher.written_logits.argmax(1) != anchor.written_logits.argmax(1)
    emphasis = torch.where(changed, 3.0, 1.0)
    soft_labels = F.softmax(teacher.written_logits / 2, dim=1)
    clitic_labels = F.softmax(anchor.clitic_logits / 2, dim=1)
    reports, best, chosen = {}, None, None
    for step in range(1, STEPS[-1] + 1):
        ids = valid[torch.randint(len(valid), (256,), generator=rng)]
        others = torch.randint(len(anchor.clitics), (128,), generator=rng)
        w, b = weight + shift, bias + intercept
        logits = F.linear(view.written[ids], w, b)
        loss = (emphasis[ids] * F.cross_entropy(logits, y[ids], reduction="none")).mean()
        retained = 4 * F.kl_div(F.log_softmax(logits / 2, dim=1), soft_labels[ids], reduction="batchmean")
        other = F.linear(anchor.clitics[others], w, b)
        clitic = 4 * F.kl_div(F.log_softmax(other / 2, dim=1), clitic_labels[others], reduction="batchmean")
        optimizer.zero_grad(set_to_none=True)
        (loss + 2.0 * retained + 2.0 * clitic).backward()
        optimizer.step()
        if step not in STEPS:
            continue
        with torch.no_grad():
            w, b = weight + shift, bias + intercept
            folds = {name: metrics(gold, F.linear(panel.written, w, b),
                                  F.linear(panel.clitics, w, b), panel)
                     for name, (gold, panel) in development.items()}
            score = quality(folds)
            reports[str(step)] = dict(folds=folds, qualifies=score[0])
            if best is None or score > best:
                best = score
                chosen = (step, (torch.cat((head[0][:4], w)), torch.cat((head[1][:4], b))))
    check(chosen is not None, "no trained classifier")
    return chosen, reports


def finish_arm(name, reference, head, folds, columns, dev, source):
    src = FOLDER / f"{name}-f32.gguf"
    write_head(source, src, head)
    frozen = {tensor.name: tensor for tensor in gguf.GGUFReader(source).tensors}
    paths, results = {"f32": src}, {}
    for recipe in PRECISIONS[1:]:
        path = FOLDER / f"{name}-{recipe}.gguf"
        export.quantize(src, path, recipe, frozen)
        paths[recipe] = path
    for recipe, path in paths.items():
        data = {}
        for key, rows in folds.items():
            readout = activations(path, rows, columns)
            gold, original = dev[key]
            data[key] = metrics(gold, readout.written_logits, readout.clitic_logits, original)
        results[recipe] = dict(sha256=digest(path), folds=data, qualifies=quality(data)[0])
    chosen = max(reversed(PRECISIONS), key=lambda recipe: quality(results[recipe]["folds"]))
    chosen_path = paths[chosen]
    export.OUTPUT = FOLDER
    receipt = export.precision(reference, src, {chosen: chosen_path}, columns)
    print(name, "precision", chosen, "development deltas",
          {key: value["delta"] for key, value in results[chosen]["folds"].items()}, flush=True)
    return dict(chosen=chosen, versions=results, diff=receipt)


def fit():
    paths, columns = models()
    calibration = literal.partitions()
    folds = {name: [row for row, _ in examples] for name, (examples, _) in calibration.items()}
    reference = [row for rows in folds.values() for row in rows[:20]]
    checks = {name: parity(path, reference, columns) for name, path in paths.items()}
    rows, counts = sample(calibration)
    print("sample", counts, "native parity", checks, flush=True)
    released, distilled = (activations(path, rows, columns) for path in paths.values())
    train_gold = label_ids(rows, columns)
    dev = {name: (label_ids(group, columns), activations(paths[REP], group, columns))
           for name, group in folds.items()}
    first_head = load_head(paths[REP])
    f32 = FOLDER / "untrained-f32.gguf"
    write_head(paths[REP], f32, first_head)
    f32_panel = activations(f32, reference, columns)
    logits = F.linear(f32_panel.written, first_head[0][4:], first_head[1][4:])
    error = float((logits - f32_panel.written_logits).abs().max())
    check(error < .001 and torch.equal(logits.argmax(1), f32_panel.written_logits.argmax(1)),
          "analytic head does not match the native F32 export")
    print("native F32 head maximum logit difference", error, flush=True)
    record = dict(pins=dict(replay=digest(literal.native.TRAINING), native=digest(literal.native.BINARY),
                           scorer=digest(Path(__file__)), splitter=digest(SPLITTER),
                           models={name: digest(path) for name, path in paths.items()}),
                  sampling=counts, seed=SEED, readout_parity=checks, analytic_f32_max_abs=error,
                  untrained_f32=digest(f32), retention_floor=RETENTION,
                  activation_counts=dict(labelled_written=int((train_gold >= 0).sum()),
                                         nonrepresentatives=len(distilled.clitics),
                                         teacher_disagrees=int((released.written_logits.argmax(1) !=
                                                                 distilled.written_logits.argmax(1)).sum())),
                  arms={})
    for name, view in zip(ARMS, (released, distilled), strict=True):
        (step, head), checkpoints = checkpoint_fit(view, distilled, released, train_gold, first_head, dev)
        record["arms"][name] = dict(step=step, checkpoints=checkpoints,
                                    **finish_arm(name, reference, head, folds, columns, dev, paths[REP]))
    FIT.write_text(json.dumps(record, indent=2) + "\n")
    print("sealed", digest(FIT), flush=True)


def evaluate(seal):
    check(digest(FIT) == seal, "changed native POS seal")
    fit_record = read(FIT)
    paths, _ = models()
    check(fit_record["pins"] == dict(replay=digest(literal.native.TRAINING), native=digest(literal.native.BINARY),
                                     scorer=digest(Path(__file__)), splitter=digest(SPLITTER),
                                     models={name: digest(path) for name, path in paths.items()}),
          "changed sealed native POS inputs")
    baseline = FOLDER / "untrained-f32.gguf"
    check(digest(baseline) == fit_record["untrained_f32"], "changed precision control")
    paths["untrained_f32"] = baseline
    for arm, result in fit_record["arms"].items():
        recipe = result["chosen"]
        path = FOLDER / f"{arm}-{recipe}.gguf"
        check(digest(path) == result["versions"][recipe]["sha256"], "changed chosen native classifier")
        paths[arm] = path
    report = dict(seal=seal, treebanks={})
    manifest = read(MANIFEST) | read(SOURCES)
    previous = read(PREVIOUS / "scores.json")["treebanks"]
    for name in ("padt", "ar_pud"):
        report["treebanks"][name] = trial = literal.evaluate_ud(paths, None, manifest[name], name)
        trial["arms"].pop("selected")
        prior = json.dumps(previous[name]["arms"]["distilled"], sort_keys=True)
        check(json.dumps(trial["arms"][REP], sort_keys=True) == prior, f"{name}: distilled baseline drift")
        trial["archived_pos"] = previous[name]["archived_pos"]
    report["both_treebanks_written_improved"] = {
        arm: all(entry["arms"][arm][scope]["correct"] > entry["archived_pos"][scope]["correct"]
                 for entry in report["treebanks"].values() for scope in ("all", "screened")) for arm in ARMS}
    groups, _ = literal.wiki.load(Path("WikiNews.pos.ref"))
    report["wikinews"] = outside(groups, paths, literal.wiki.evaluate, "wikinews")
    words, _ = literal.noor.load(Path("NoorGhateh_wordsxml.xml"))
    groups = [words[i:i + literal.noor.CHUNK] for i in range(0, len(words), literal.noor.CHUNK)]
    report["noorghateh"] = outside(groups, paths, lambda g, _, t, e: literal.noor.score(g, t, e), "noorghateh")
    SCORES.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate_seal:
        evaluate(args.evaluate_seal)
    else:
        fit()


if __name__ == "__main__":
    main()
