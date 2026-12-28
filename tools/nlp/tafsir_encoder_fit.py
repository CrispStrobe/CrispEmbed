"""Compare character and sentence encoder adaptation on the same Qurʾanic splits."""

import argparse
import copy
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from augment_ar import plain
from compact_gguf import model_from_gguf
from report_refinement import V3, check, digest, read
from sequence_pos import ROOT
from tafsir_pos_audit import ALIGNED_SHA, NOMINAL, VERBAL
from tafsir_pos_fit import CATEGORIES, quran_rows
from train_pos import SPECIAL, batches
from train_split import load
from transfer_pos import keys

STEPS = 384
PROBE = 128
BATCH = 16
HEAD_RATE = 0.001
ENCODER_RATE = 0.0002
STEM_WEIGHT = 0.5
TEMPERATURE = 2.0
ARMS = {
    "head": ("upos_clf.",),
    "characters": ("upos_clf.", "char.", "chars.", "attn.", "trans."),
    "encoder": ("upos_clf.", "char.", "chars.", "attn.", "trans.", "layers.",
                "gate.", "highway.", "upos_hid."),
}


def packed(rows, vocab, expand, device):
    mapped = []
    known = set(vocab["upos"][len(SPECIAL):])
    for words, labels in rows:
        forms, reps = expand(words)
        if len(forms) > 512 or max(map(len, forms)) > 512:
            continue
        targets = [None] * len(forms)
        for rep, tag in zip(reps, labels, strict=True):
            if tag in known:
                targets[rep] = tag
        if any(targets):
            mapped.append((forms, targets))
    check(bool(mapped), "no labelled rows")
    mapped.sort(key=lambda r: -len(r[0]))
    return list(batches(mapped, vocab, device, BATCH))


def labels_from(line):
    _, _, words, _, _, labels, *_ = json.loads(line)
    return words, labels


def modern_dev(path, reserved):
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if json.loads(line)[0] == "dev":
                words, labels = labels_from(line)
                if reserved.isdisjoint(keys(words)):
                    yield words, labels


def observed(model, x, y):
    mask = y >= len(SPECIAL)
    return model(*x)[mask][:, len(SPECIAL):], y[mask] - len(SPECIAL)


@torch.no_grad()
def measure(model, panels, classes):
    result = {}
    for name, pack in panels.items():
        total = correct = 0
        for x, y in pack:
            logits, gold = observed(model, x, y)
            tags = logits.argmax(1)
            correct += int(((gold == tags) if name == "modern" else classes[gold, tags]).sum())
            total += gold.numel()
        result[name] = dict(correct=correct, tokens=total)
    return result


def fit(arm, frozen, vocab, replay, stems, schedule, knowledge, panels, classes, metadata):
    student = copy.deepcopy(frozen)
    # cuDNN needs backward reserves in the LSTMs. Keep Model's word dropout
    # and the surrounding dropout layers disabled in all three arms.
    for module in student.modules():
        if isinstance(module, torch.nn.LSTM):
            module.train()
    head, encoder = [], []
    for name, p in student.named_parameters():
        enabled = name.startswith(ARMS[arm])
        p.requires_grad_(enabled)
        if enabled:
            (head if name.startswith("upos_clf.") else encoder).append(p)
    optimizer = torch.optim.AdamW([
        {"params": head, "lr": HEAD_RATE},
        {"params": encoder, "lr": ENCODER_RATE},
    ])
    history = [{"step": 0, "development": measure(student, panels, classes)}]
    for step, (i, j) in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        logits, targets = observed(student, *replay[i])
        stem, stem_targets = observed(student, *stems[j])
        anchored = F.kl_div(F.log_softmax(logits / TEMPERATURE, dim=-1),
                            knowledge[i], reduction="batchmean") * TEMPERATURE ** 2
        coarse = stem.masked_fill(~classes[stem_targets], -torch.inf)
        coarse_loss = (stem.logsumexp(1) - coarse.logsumexp(1)).mean()
        objective = F.cross_entropy(logits, targets) + anchored + STEM_WEIGHT * coarse_loss
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head + encoder, 3.0, error_if_nonfinite=True)
        optimizer.step()
        if step % PROBE == 0:
            progress = {"step": step, "development": measure(student, panels, classes)}
            history.append(progress)
            print(arm, progress, flush=True)
    folder = Path(arm)
    folder.mkdir()
    path = folder / "final.pt"
    torch.save(dict(lang="ar", vocab=vocab, source=metadata["aligned_sha256"],
                    parent=metadata["parent_sha256"], model={
                        k: t.detach().cpu() for k, t in student.state_dict().items()
                    }), path)
    result = dict(metadata, arm=arm, trainable=sum(p.numel() for p in head + encoder),
                  checkpoint_sha256=digest(path), history=history)
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("--seed", type=int, default=281228)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path("ar.soft.jsonl")
    splitter = Path("ar.split.pt")
    parent = Path("baseline/ar-tafsir.gguf")
    receipt = read(V3.parent / "distilled/distillation.json")["ar"]
    pin = read(ROOT / "examples/wasm-nlp/variants.json")["ar-tafsir"]
    check(digest(parent) == pin["sha256"] and digest(source) == receipt["input"]
          and digest(splitter) == receipt["splitter"] and digest(args.aligned) == ALIGNED_SHA,
          "unexpected frozen model, splitter or training data")
    vocab, frozen = model_from_gguf(gguf.GGUFReader(parent))
    frozen.to(args.device).eval()
    expand = load(splitter)
    weak = dict(vocab, upos=[*SPECIAL, *CATEGORIES])
    labels = vocab["upos"][len(SPECIAL):]
    classes = torch.tensor([[t in group for t in labels] for group in (NOMINAL, VERBAL)], device=args.device)
    panels, quran, lines, removed = quran_rows(args.aligned, source)
    reserved = {k for part in ("test", "dev") for forms, _ in panels[part] for k in keys(forms)}
    rng = random.Random(args.seed)
    replay = packed(map(labels_from, rng.sample(lines, 8000)), vocab, expand, args.device)
    stems = []
    dev = {"modern": packed(modern_dev(source, reserved), vocab, expand, args.device)}
    for name, transform in (("pointed", lambda word: word), ("without-vowels", plain)):
        stems += packed([([transform(w) for w in forms], y) for forms, y in quran], weak, expand, args.device)
        dev[name] = packed([([transform(w) for w in forms], y) for forms, y in panels["dev"]], weak, expand, args.device)
    with torch.no_grad():
        knowledge = [F.softmax(observed(frozen, x, y)[0] / TEMPERATURE, dim=-1) for x, y in replay]
    schedule = [(rng.randrange(len(replay)), rng.randrange(len(stems))) for _ in range(STEPS)]
    metadata = dict(
        seed=args.seed, steps=STEPS, head_rate=HEAD_RATE, encoder_rate=ENCODER_RATE,
        temperature=TEMPERATURE, stem_weight=STEM_WEIGHT, batch=BATCH,
        device=args.device, threads=args.threads, torch_version=str(torch.__version__),
        aligned_sha256=ALIGNED_SHA, replay_sha256=receipt["input"],
        splitter_sha256=receipt["splitter"], parent_sha256=pin["sha256"],
        replay_batches=len(replay), stem_batches=len(stems),
        fit_verses=len(quran), removed_tafsir=removed,
        split_verses={part: len(rows) for part, rows in panels.items()},
    )
    print(metadata, flush=True)
    for arm in args.arms:
        fit(arm, frozen, vocab, replay, stems, schedule, knowledge, dev, classes, metadata)


if __name__ == "__main__":
    main()
