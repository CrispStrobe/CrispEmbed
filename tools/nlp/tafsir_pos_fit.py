"""Fit an Arabic classifier residual from Tafsir Center stem categories."""

import argparse
import json
from pathlib import Path
import random
import shutil

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from augment_ar import plain
from compact_gguf import model_from_gguf
from report_refinement import V3, check, digest, read
from sequence_pos import ROOT
from tafsir_pos_audit import ALIGNED_SHA, NOMINAL, VERBAL, coarse_gold
from train_pos import SPECIAL, batches
from train_split import load
from transfer_pos import keys

STEPS = 256
BATCH = 1024
WEIGHT = 0.25
CATEGORIES = ("nominal", "finite-verb")


def quran_rows(path, source):
    panels = {"fit": [], "dev": [], "test": []}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            entry = json.loads(line)
            forms = [w["form"] for w in entry["words"]]
            labels = [coarse_gold(w["morphology"]) for w in entry["words"]]
            surah = int(entry["ref"].split(".")[0])
            part = {0: "test", 1: "dev"}.get(surah % 5, "fit")
            panels[part].append((forms, labels))
    blocked = {k for part in ("test", "dev") for forms, _ in panels[part] for k in keys(forms)}
    training = []
    removed = 0
    for forms, labels in panels["fit"]:
        fingerprint = set(keys(forms))
        if not fingerprint.isdisjoint(blocked):
            removed += 1
        elif any(labels):
            training.append((forms, labels))
            blocked.update(fingerprint)
    # Screen permitted replay against the verses used for development and evaluation.
    reserved = {k for part in ("test", "dev") for forms, _ in panels[part] for k in keys(forms)}

    replay_rows = []
    with source.open(encoding="utf-8") as replay:
        for line in replay:
            part, _, words, *_ = json.loads(line)
            if part == "train" and reserved.isdisjoint(keys(words)):
                replay_rows.append(line)
    return panels, training, replay_rows, removed


def projected(rows, expand, categories):
    data = []
    for forms, labels in rows:
        parts, reps = expand(forms)
        if len(parts) <= 512 and max(map(len, parts)) <= 512:
            data.append((parts, reps, np.asarray([categories.get(t, -1) for t in labels])))
    return sorted(data, key=lambda row: -len(row[0]))


@torch.inference_mode()
def cache(model, vocab, rows):
    captured = []
    xout, scores, target = [], [], []
    features = [(parts, [None] * len(parts)) for parts, _, _ in rows]
    size = 48
    with model.upos_clf.register_forward_pre_hook(lambda module, x: captured.append(x[0])):
        for j, (x, _) in enumerate(batches(features, vocab, "cuda", size)):
            logits = model(*x)
            hidden = captured.pop()
            for i, (_, reps, y) in enumerate(rows[j * size:(j + 1) * size]):
                valid = y >= 0
                ix = np.asarray(reps)[valid]
                xout.append(hidden[i, ix])
                scores.append(logits[i, ix, len(SPECIAL):])
                target.append(y[valid])
    return torch.cat(xout), torch.cat(scores), torch.tensor(np.concatenate(target), device="cuda")


def fit(train, stems, classes, seed, weight):
    torch.manual_seed(seed)
    layer = torch.nn.Linear(train[0].shape[-1], train[1].shape[-1], device="cuda")
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.002)
    original = torch.Generator(device="cuda").manual_seed(seed)
    extra = torch.Generator(device="cuda").manual_seed(seed + 1)
    for _ in range(STEPS):
        opt.zero_grad()
        i = torch.randint(len(train[0]), (BATCH,), generator=original, device="cuda")
        delta = layer(train[0][i])
        loss = F.cross_entropy(train[1][i] + delta, train[2][i]) + 0.05 * delta.square().mean()
        if weight:
            j = torch.randint(len(stems[0]), (BATCH,), generator=extra, device="cuda")
            logits = stems[1][j] + layer(stems[0][j])
            coarse = logits.masked_fill(~classes[stems[2][j]], -torch.inf)
            loss += weight * (logits.logsumexp(1) - coarse.logsumexp(1)).mean()
        loss.backward()
        opt.step()
    return layer.state_dict()


def patch(baseline, folder, delta, metadata):
    folder.mkdir()
    path = folder / "ar-q8.gguf"
    shutil.copyfile(baseline, path)
    reader = gguf.GGUFReader(path, "r+")
    tensors = {t.name: t for t in reader.tensors}
    w, b = tensors["pos.upos_clf.weight"], tensors["pos.upos_clf.bias"]
    check(w.tensor_type == gguf.GGMLQuantizationType.Q8_0 and
          b.tensor_type == gguf.GGMLQuantizationType.F32, "unexpected classifier precision")
    k = len(SPECIAL)
    old = gguf.quants.dequantize(w.data[k:], w.tensor_type)
    w.data[k:] = gguf.quants.quantize(old + delta["weight"].cpu().numpy(), w.tensor_type)
    b.data[k:] += delta["bias"].cpu().numpy()
    weights = folder / "delta.pt"
    torch.save({k: v.cpu() for k, v in delta.items()}, weights)
    field = reader.get_field("pos.sha256")
    field.parts[field.data[0]][:] = np.frombuffer(digest(weights).encode("ascii"), dtype=np.uint8)
    reader.data.flush()
    (folder / "fit.json").write_text(json.dumps(
        dict(metadata, weights=digest(weights), model=digest(path)), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--seed", type=int, default=281226)
    args = parser.parse_args()
    baseline, source, splitter = Path("baseline/ar.gguf"), Path("ar.soft.jsonl"), Path("ar.split.pt")
    asset = read(ROOT / "examples/wasm-nlp/models.json")["ar"]
    receipt = read(V3.parent / "distilled/distillation.json")["ar"]
    check(digest(baseline) == asset["sha256"] and digest(source) == receipt["input"]
          and digest(splitter) == receipt["splitter"] and digest(args.aligned) == ALIGNED_SHA,
          "unexpected frozen model or source")
    vocab, model = model_from_gguf(gguf.GGUFReader(baseline))
    model.cuda().eval()
    expand = load(splitter)
    panels, quran, lines, removed = quran_rows(args.aligned, source)
    tags = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[t in group for t in tags] for group in (NOMINAL, VERBAL)], device="cuda")
    rng = random.Random(args.seed)
    anchor = []
    for line in rng.sample(lines, 8000):
        _, _, forms, _, _, labels, *_ = json.loads(line)
        anchor.append((forms, labels))
    quran += [([plain(word) for word in forms], labels) for forms, labels in quran]
    train = cache(model, vocab, projected(anchor, expand, {t: i for i, t in enumerate(tags)}))
    stem = cache(model, vocab, projected(quran, expand, {t: i for i, t in enumerate(CATEGORIES)}))
    metadata = dict(
        seed=args.seed, steps=STEPS, anchor_tokens=len(train[0]), stem_targets=len(stem[0]),
        tafsir_verses=len(quran)//2, removed_tafsir=removed,
        split_verses={part: len(rows) for part, rows in panels.items()},
        aligned=ALIGNED_SHA, parent=asset["sha256"], replay=receipt["input"],
    )
    print(metadata, flush=True)
    for name, weight in (("matched", 0.0), ("tafsir", WEIGHT)):
        delta = fit(train, stem, classes, args.seed, weight)
        patch(baseline, Path(name), delta, dict(metadata, stem_weight=weight))
        print(name, "exported", flush=True)


if __name__ == "__main__":
    main()
