"""Fit the deployed BiLSTM with book-disjoint Hebrew data and modern replay."""

import argparse
from collections import Counter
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
from hebrew_library_source import BOOKS
from report_refinement import V3, check, digest, read
from tafsir_encoder_fit import labels_from, observed
from train_pos import Model, batches, lower
from train_split import load
from transfer_pos import ROOT, keys

EPOCHS = 10
SEEDS = (291229, 291230)


def surfaces(rows, expand):
    mapped = []
    for words, labels in rows:
        forms, reps = expand(words)
        targets = [None] * len(forms)
        for rep, tag in zip(reps, labels, strict=True):
            targets[rep] = tag
        if any(targets):
            mapped.append((forms, targets))
    return sorted(mapped, key=lambda row: -len(row[0]))


def extend(vocab, parent, train):
    # The modern vocabulary can collapse distinct vowel signs to one UNK.
    # Only training spellings may add rows. Initialize new pointed words
    # from the matching bare embedding if it exists in the modern model.
    new = copy.deepcopy(vocab)
    words = Counter(lower(w) for x, _ in train for w in x)
    old = {w: i for i, w in enumerate(vocab["word"])}
    extra = sorted(w for w, count in words.items() if count >= 3 and w not in old)
    new["word"].extend(extra)
    new["char"].extend(sorted({c for w in words for c in w} - set(new["char"])))
    student = Model(new)
    with torch.no_grad():
        state = student.state_dict()
        for key, weights in parent.state_dict().items():
            state[key][:len(weights)].copy_(weights)
        for index, word in enumerate(extra, len(old)):
            bare = "".join(c for c in word if "א" <= c <= "ת")
            if bare in old:
                student.word.weight[index].copy_(parent.word.weight[old[bare]])
    student.drop.p = 0.15
    return new, student


def prepare():
    source, split, parent = Path("he.soft.jsonl"), Path("he.split.pt"), Path("baseline/he.gguf")
    receipt = read(V3.parent / "distilled/distillation.json")["he"]
    based = read(ROOT / "examples/wasm-nlp/models.json")["he"]
    check(digest(parent) == based["sha256"] and digest(source) == receipt["input"]
          and digest(split) == receipt["splitter"], "unexpected Hebrew model or input")
    biblical = read(Path("he.library-source.json"))
    check(set(biblical["sha256"]) == {"train", *BOOKS.values()}, "unexpected book split")
    rows = {}
    for part, pin in biblical["sha256"].items():
        path = Path(f"he.library-{part}.jsonl")
        check(digest(path) == pin, "wrong Hebrew partition")
        rows[part] = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    reserved = {k for part in BOOKS.values() for row in rows[part] for k in keys(row[1])}
    check(all(reserved.isdisjoint(keys(r[1])) for r in rows["train"]), "book overlap")
    replay = {"train": [], "dev": []}
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            part = json.loads(line)[0]
            if part in replay:
                words, labels = labels_from(line)
                if reserved.isdisjoint(keys(words)):
                    replay[part].append((words, labels))
    vocab, frozen = model_from_gguf(gguf.GGUFReader(parent))
    frozen.eval()
    expand = load(split)
    print("Expanding training and development words", flush=True)
    train = surfaces(((row[col], row[3]) for row in rows["train"] for col in (1, 2)), expand)
    panels = {"modern": surfaces(replay["dev"], expand)}
    for name, col in (("bare", 1), ("pointed", 2)):
        panels[name] = surfaces(((row[col], row[3]) for row in rows["dev"]), expand)
    modern = surfaces(replay["train"], expand)
    inputs = dict(parent=based["sha256"], replay=receipt["input"], splitter=receipt["splitter"],
                  replay_retained=len(modern), sources=biblical["sha256"])
    return vocab, frozen, train, panels, modern, inputs


def fit(seed, device, vocab, frozen, train, panels, modern, inputs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    new, student = extend(vocab, frozen, train)
    student.to(device)
    def pack(rows, n=64):
        return list(batches(rows, new, device, n))
    dev = {name: pack(rows) for name, rows in panels.items()}
    library, replay = pack(train), pack(modern, 16)
    frozen.to(device)
    # Anchor replay with the parent vocabulary, even for newly known words.
    with torch.no_grad():
        teacher = [F.softmax(observed(frozen, x, y)[0] / 2, dim=-1)
                   for x, y in batches(modern, vocab, device, 16)]
    opt = torch.optim.AdamW([
        {"params": [p for name, p in student.named_parameters()
                    if name not in ("char.weight", "word.weight")], "lr": 0.0015},
        {"params": [student.word.weight, student.char.weight], "lr": 0.006},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00015)
    folder = Path(str(seed))
    folder.mkdir(exist_ok=True)
    path = folder / "final.pt"
    metadata = dict(inputs, seed=seed, torch=str(torch.__version__), epochs=EPOCHS,
                    train_batches=len(library), replay_batches=len(replay),
                    new_words=len(new["word"]) - len(vocab["word"]),
                    new_characters=new["char"][len(vocab["char"]):], history=[])
    best = -1
    print(seed, metadata, flush=True)
    for epoch in range(1, EPOCHS + 1):
        student.train()
        rng.shuffle(library)
        for batch in library:
            opt.zero_grad(set_to_none=True)
            logits, y = observed(student, *batch)
            loss = F.cross_entropy(logits, y)
            index = rng.randrange(len(replay))
            logits, y = observed(student, *replay[index])
            anchor = F.kl_div(F.log_softmax(logits / 2, -1), teacher[index],
                              reduction="batchmean") * 4
            loss = loss + 0.25 * (F.cross_entropy(logits, y) + 0.5 * anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
        sched.step()
        current = score(student, dev)
        metadata["history"].append(current)
        rank = current["bare"]["correct"] + current["pointed"]["correct"]
        print(seed, epoch, current, flush=True)
        if rank > best:
            best = rank
            metadata["selected_epoch"] = epoch
            pin = inputs["sources"]["train"] + inputs["replay"]
            torch.save(dict(lang="he", vocab=new, model=student.state_dict(),
                            parent=inputs["parent"], epoch=epoch,
                            source=hashlib.sha256(pin.encode("ascii")).hexdigest()), path)
        metadata["weights"] = digest(path)
        (folder / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = prepare()
    for seed in args.seeds:
        fit(seed, args.device, *data)


if __name__ == "__main__":
    main()
