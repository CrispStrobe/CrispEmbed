"""Matched continuations from the released Latin parent using permitted editions."""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from context_pos import load_parent
from distill_pos import read_rows
from latin_editions import WORKS
from replay_pos import update_average
from report_refinement import check, digest, read
from train_pos import batch_stream, batches

RAW = "f4caddc86fc1e47e7b7a65a3231a037987cd0d01ef3a386931042512414fc95e"
ANNOTATED = "d06976002a65e00441c766e112a0f33416514994de673221afbe774ef473aedb"
ARMS = ("control", "editions", "names")
EPOCHS = 4
TITLES = set(("dominus domini domino dominum imperator imperatoris rex regis regem "
              "regi papa pape episcopus episcopi dux ducis comes comitis frater ecclesia "
              "ecclesie ecclesiam ecclesiae sanctus sancti sancto sanctum sancta sancte "
              "deus dei deum deo amen anno").split())


def evidence(rows):
    # No sentence-initial evidence. Require recurrence in distinct passages.
    titles, other = Counter(), set()
    for words, _ in rows:
        first = True
        seen = set()
        for w in words:
            if not w.isalpha():
                continue
            if not first and len(w) >= 3:
                key = w.lower()
                if w.istitle():
                    seen.add(key)
                else:
                    other.add(key)
            first = False
        titles.update(seen)
    return {w for w, count in titles.items() if count >= 3 and w not in other
            and w not in TITLES and not set(w) <= set("ivxlcdm")}


def relabel(rows, eligible):
    changed = Counter()
    result = []
    for words, tags in rows:
        labels = list(tags)
        for i, (word, tag) in enumerate(zip(words, tags, strict=True)):
            if word.istitle() and word.lower() in eligible and tag in ("NOUN", "X"):
                labels[i] = "PROPN"
                changed[tag] += 1
        result.append((words, labels))
    return result, changed


def supplement():
    path = Path("latin/la.expand.jsonl")
    receipt = read(Path(str(path) + ".receipt.json"))
    check(digest(path) == ANNOTATED == receipt["output_sha256"], "wrong automatic labels")
    check(digest(Path("latin/la.raw")) == RAW == receipt["input_sha256"], "wrong source text")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            part, doc, forms, groups, reps, tags = json.loads(line)
            provider, key, block = doc.split("/")
            check(part == "train" and provider == "openmgh" and key in WORKS
                  and block.isdecimal(), "unexpected training example")
            check(groups == [[w] for w in forms] and not any(reps)
                  and len(forms) == len(tags), "unexpected expansion")
            rows.append((forms, tags))
    return rows


def train(arm, seed):
    dest = Path(arm)
    dest.mkdir()
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    source, _, parent, state, model = load_parent("la")
    train, dev = read_rows(source, None)
    more = supplement()
    eligible, changed = set(), Counter()
    if arm == "names":
        eligible = evidence(more)
        more, changed = relabel(more, eligible)
    # The control cycles the original set for the same number of optimizer steps.
    steps = (len(train) + len(more) + 47) // 48
    if arm != "control":
        train.extend(more)
        train.sort(key=lambda row: -len(row[0]))
    vocab = state["vocab"]
    train_batches = list(batches(train, vocab, "cuda"))
    dev_batches = list(batches(dev, vocab, "cuda"))
    check(all(t in vocab["upos"] for _, tags in train for t in tags if t), "unknown tag")
    report = dict(arm=arm, seed=seed, parent=digest(parent), original=digest(source),
                  supplement=ANNOTATED if arm != "control" else None,
                  name_forms=len(eligible), changed=changed, rows=len(train), dev=[],
                  steps=steps, epochs=EPOCHS, updates=steps * EPOCHS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    average = copy.deepcopy(model).eval()
    model.drop.p = 0.18
    model.train()
    stream = batch_stream(train_batches)
    observed = 0
    for epoch in range(EPOCHS + 1):
        if epoch:
            for _ in range(steps):
                x, y = next(stream)
                optimizer.zero_grad(set_to_none=True)
                scores = model(*x)
                loss = F.cross_entropy(scores.flatten(0, 1), y.flatten(), label_smoothing=0.015)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
                optimizer.step()
                observed += sum(x[2])
            schedule.step()
            update_average(average, model, epoch)
        correct = total = 0
        with torch.inference_mode():
            for x, y in dev_batches:
                prediction = average(*x)[..., 4:].argmax(-1) + 4
                correct += int((prediction == y).sum())
                total += int((y >= 0).sum())
        report["dev"].append(correct)
        report["total"] = total
        print(arm, epoch, correct, total, flush=True)
    # Always assess the last averaged checkpoint. No selection on the cross-checks.
    path = dest / "final.pt"
    torch.save(dict(state, model=average.state_dict(), epoch=EPOCHS, parent=digest(parent)), path)
    report.update(weights=digest(path), surface_exposures=observed)
    (dest / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=271232)
    args = p.parse_args()
    train(args.arm, args.seed)
