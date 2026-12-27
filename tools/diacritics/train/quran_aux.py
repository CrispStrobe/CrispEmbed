"""Arabic vowel restoration with a training-only traditional word class objective."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F

from arabic import IDS, LABELS, SOURCES, WINDOW, Tagger, keys, prepare, tensors, windows, words, write

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "nlp"))
import tafsir_rows

CLASSES = ("اسم", "فعل", "حرف")


def coarse(analysis):
    label = re.sub("[ً-ْ]", "", analysis.partition(": ")[2]).split(" ")[0].strip("،.")
    return CLASSES.index(label)


def examples(splits, path):
    excluded = set()
    for role, rows in splits.values():
        for row in rows:
            excluded.update(keys(row))
    stats = Counter()
    training = []
    seen = set()
    for line in path.open():
        data = json.loads(line)
        # Keep whole chapters outside training. No verse is used for model selection.
        if int(data["ref"].split(".")[0]) % 10 == 0:
            stats["reserved"] += 1
            continue
        row, labels = [], []
        for term in data["words"]:
            parsed = list(words(term["form"].replace("ۦ", "")))
            if len(parsed) != 1:
                break
            row.append(parsed[0])
            labels.append(coarse(term["morphology"]))
        if len(row) != len(data["words"]) or any(min(y) < 0 for _, y in row):
            stats["unsupported"] += 1
            continue
        plain = " ".join(w for w, _ in row)
        if plain in seen or keys(row) & excluded:
            stats["overlap"] += 1
            continue
        seen.add(plain)
        stats["verses"] += 1
        stats["words"] += len(row)
        labels = iter(labels)
        for x, y, final in windows([row]):
            aux = [next(labels) if flag else -100 for flag in final]
            if max(y) > 0:
                training.append((x, y, final, aux))
        if next(labels, None) is not None:
            raise ValueError("unconsumed labels")
    if not training:
        raise ValueError("no aligned rows")
    return training, stats


def fit(args):
    groups, counts = prepare(args.folder)
    records = json.loads(tafsir_rows.SOURCES.read_text())
    rows = {r["id"].split("/")[1]: r for r in records}
    with (args.out / "verses.jsonl").open("x") as f:
        corpus = tafsir_rows.align(args.tafsir, rows, f)
    extra, stats = examples(groups, args.out / "verses.jsonl")
    print(stats, flush=True)
    device = "cuda"
    torch.manual_seed(291226)
    torch.set_num_threads(1)
    original = [row for role, source in groups.values() if role == "train" for row in source]
    training = [(x, y, end, [-100]*len(x)) for x, y, end in windows(original) if max(y)>0]
    training.extend(extra)
    X, Y, E, C = [torch.tensor([a + [pad]*(WINDOW-len(a)) for a in values], device=device)
                  for values, pad in zip(zip(*training), [0, -100, False, -100], strict=True)]
    dx, dy, end = tensors([row for role, source in groups.values() if role == "dev"
                           for row in source], device)
    width = 192
    model = Tagger(len(IDS)+1, width, [len(LABELS)], 0.18).cuda()
    classifier = torch.nn.Linear(width, 3).cuda()
    parameters = [*model.parameters(), *classifier.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 24, eta_min=0.00015)
    best, history = -1, []
    weights = args.out / "arabic.pt"
    for epoch in range(24):
        model.train()
        activations = []
        with model.heads[0].register_forward_pre_hook(lambda _, x: activations.append(x[0])):
            for i in torch.randperm(len(X), device=device).split(64):
                optimizer.zero_grad(set_to_none=True)
                scores = model(X[i])[0]
                aux = classifier(activations.pop())
                raw = F.cross_entropy(scores.transpose(1, 2), Y[i], reduction="none")
                loss = (raw * (1 + 0.5 * E[i])).sum() / (Y[i] >= 0).sum()
                secondary = F.cross_entropy(aux.transpose(1, 2), C[i], reduction="sum")
                loss = loss + 0.05 * secondary / (C[i] >= 0).sum().clamp_min(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
                optimizer.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x)[0].argmax(-1) for x in dx.split(128)])
            hits = int((pred == dy).sum())
            history.append(dict(epoch=epoch+1, hits=hits, total=int((dy >= 0).sum()),
                                final_hits=int(((pred == dy) & end).sum()),
                                final_total=int(((dy >= 0) & end).sum())))
            print(history[-1], flush=True)
            if hits > best:
                best = hits
                torch.save(model.state_dict(), weights)
    model.cpu().load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for kind in ("f32", "f16", "q8_0"):
        write(model, args.out / f"arabic-{kind}.gguf", weights, kind)
    report = dict(counts=counts, source_manifest=hashlib.sha256(SOURCES.read_bytes()).hexdigest(),
                  tafsir_manifest=hashlib.sha256(tafsir_rows.SOURCES.read_bytes()).hexdigest(),
                  aligned=corpus, extra=stats, width=width, history=history)
    (args.out/"train.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "tafsir", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    fit(args)
