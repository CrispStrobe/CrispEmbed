"""Compare Genesis to a broader supplement with matched Hebrew updates."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from hebrew_biblical_pos import score
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import ARMS, BATCH, labels_from, observed, packed
from train_split import load
from transfer_pos import keys

STEPS = 192
SEED = 291228
HEAD_RATE = 0.0007
ENCODER_RATE = 0.0002
SUPPLEMENT_WEIGHT = 0.5
TEMPERATURE = 2.0
BOOKS = ("genesis", "broader")


def fit(arm, frozen, vocab, replay, extras, schedule, knowledge, panels, inputs):
    student = copy.deepcopy(frozen)
    recurrent = [module for module in student.modules() if isinstance(module, torch.nn.LSTM)]
    head, encoder = [], []
    for name, p in student.named_parameters():
        enabled = name.startswith(ARMS["encoder"])
        p.requires_grad_(enabled)
        if enabled:
            (head if name.startswith("upos_clf.") else encoder).append(p)
    opt = torch.optim.AdamW([
        {"params": head, "lr": HEAD_RATE},
        {"params": encoder, "lr": ENCODER_RATE},
    ])
    history = [score(student, panels)]
    for module in recurrent:
        module.train()
    for step, (index, extra) in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        logits, targets = observed(student, *replay[index])
        stem, stem_targets = observed(student, *extras[extra])
        anchor = F.kl_div(F.log_softmax(logits / TEMPERATURE, -1), knowledge[index],
                          reduction="batchmean") * TEMPERATURE ** 2
        loss = F.cross_entropy(logits, targets) + anchor + SUPPLEMENT_WEIGHT * F.cross_entropy(
            stem, stem_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head + encoder, 3.0, error_if_nonfinite=True)
        opt.step()
        if step % 64 == 0:
            history.append(score(student, panels))
            for module in recurrent:
                module.train()
            print(arm, step, history[-1], flush=True)
    folder = Path(arm)
    folder.mkdir()
    path = folder / "final.pt"
    pins = [inputs["sources"]["train"]]
    if arm == "broader":
        pins.append(inputs["sources"]["extra"])
    training_sha = hashlib.sha256("".join(pins).encode("ascii")).hexdigest()
    torch.save(dict(lang="he", vocab=vocab, source=training_sha,
                    parent=inputs["parent"], model=student.state_dict()), path)
    result = dict(inputs, arm=arm, steps=STEPS, head_rate=HEAD_RATE, encoder_rate=ENCODER_RATE,
                  temperature=TEMPERATURE, supplement_weight=SUPPLEMENT_WEIGHT,
                  supplement_batches=len(extras), history=history, weights=digest(path))
    (folder / "training.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    source, split = Path("he.soft.jsonl"), Path("he.split.pt")
    parent = Path("baseline/he-biblical.gguf")
    receipt = read(V3.parent / "distilled/distillation.json")["he"]
    based = read(V3.parents[3] / "examples/wasm-nlp/variants.json")["he-biblical"]
    check(digest(parent) == based["sha256"] and digest(source) == receipt["input"]
          and digest(split) == receipt["splitter"], "unexpected Hebrew model or input")
    biblical = read(Path("he.broader-source.json"))
    rows = {}
    for part, pin in biblical["sha256"].items():
        path = Path(f"he.broader-{part}.jsonl")
        check(digest(path) == pin, "wrong Hebrew partition")
        rows[part] = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    reserved = {k for part in ("dev", "test", "esther") for row in rows[part]
                for k in keys(row[1])}
    train, dev = [], []
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            part = json.loads(line)[0]
            if part in ("train", "dev"):
                words, labels = labels_from(line)
                if reserved.isdisjoint(keys(words)):
                    (train if part == "train" else dev).append((words, labels))
    vocab, frozen = model_from_gguf(gguf.GGUFReader(parent))
    frozen.eval()
    expand = load(split)
    rng = random.Random(args.seed)
    replay = packed(rng.sample(train, min(3200, len(train))), vocab, expand, "cpu")
    panels = {"modern": packed(dev, vocab, expand, "cpu")}
    for name, col in (("bare", 1), ("pointed", 2)):
        panels[name] = packed(((row[col], row[3]) for row in rows["dev"]), vocab, expand, "cpu")
    with torch.no_grad():
        knowledge = [F.softmax(observed(frozen, x, y)[0] / TEMPERATURE, dim=-1)
                     for x, y in replay]
    primary = [rng.randrange(len(replay)) for _ in range(STEPS)]
    spellings = [rng.choice((1, 2)) for _ in range(STEPS)]
    inputs = dict(seed=args.seed, batch=BATCH, threads=args.threads, torch=str(torch.__version__),
                  parent=based["sha256"], replay=receipt["input"], splitter=receipt["splitter"],
                  replay_batches=len(replay), replay_retained=len(train),
                  sources=biblical["sha256"])
    for arm in BOOKS:
        supplement = rows["train"] if arm == "genesis" else rows["train"] + rows["extra"]
        extra = {col: packed(((row[col], row[3]) for row in supplement), vocab, expand, "cpu")
                 for col in (1, 2)}
        # Keep each supplement update the same number of verses in each arm.
        for col in extra:
            extra[col] = [batch for batch in extra[col] if batch[1].size(0) == BATCH]
            check(bool(extra[col]), "no complete supplement batch")
        start = len(extra[1])
        sampler = random.Random(args.seed + 1)
        schedule = [(i, (start if col == 2 else 0) + sampler.randrange(len(extra[col])))
                    for i, col in zip(primary, spellings, strict=True)]
        fit(arm, frozen, vocab, replay, extra[1] + extra[2], schedule, knowledge, panels, inputs)


if __name__ == "__main__":
    main()
