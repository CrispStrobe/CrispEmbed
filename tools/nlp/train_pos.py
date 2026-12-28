"""Train a compact character and sentence BiLSTM from scratch on expanded rows."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SPECIAL = ["<PAD>", "<UNK>", "<EMPTY>", "<ROOT>"]


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.word = nn.Embedding(len(vocab["word"]), 64, padding_idx=0)
        self.char = nn.Embedding(len(vocab["char"]), 32, padding_idx=0)
        self.chars = nn.LSTM(32, 96, batch_first=True)
        self.attn = nn.Linear(96, 1, bias=False)
        self.trans = nn.Linear(96, 128, bias=False)
        self.layers = nn.ModuleList(
            nn.LSTM(n, 128, bidirectional=True, batch_first=True) for n in (192, 256)
        )
        self.gate = nn.ModuleList(nn.Linear(n, 256) for n in (192, 256))
        self.highway = nn.ModuleList(nn.Linear(n, 256) for n in (192, 256))
        self.upos_hid = nn.Linear(256, 256)
        self.upos_clf = nn.Linear(256, len(vocab["upos"]))
        self.drop = nn.Dropout(0.25)

    def forward(self, words, chars, lengths):
        if self.training:
            words = words.masked_fill(
                torch.rand_like(words, dtype=torch.float) < 0.20, 1
            )
        h, _ = self.chars(self.drop(self.char(chars)))
        pooled = (h * torch.sigmoid(self.attn(h)) * (chars != 0).unsqueeze(-1)).sum(1)
        x = torch.cat((self.word(words), self.trans(pooled).view(*words.shape, 128)), 2)
        for layer, gate, highway in zip(self.layers, self.gate, self.highway):
            x = self.drop(x)
            h, _ = layer(pack_padded_sequence(x, lengths, batch_first=True))
            h, _ = pad_packed_sequence(h, batch_first=True)
            x = h + torch.sigmoid(gate(x)) * torch.tanh(highway(x))
        return self.upos_clf(self.drop(torch.relu(self.upos_hid(x))))


def lower(s):
    return "".join(c.lower() for c in s)


def batches(rows, vocab, device, batch_size=48):
    ids = {k: {w: i for i, w in enumerate(v)} for k, v in vocab.items()}
    for begin in range(0, len(rows), batch_size):
        batch = rows[begin : begin + batch_size]
        lengths = [len(x) for x, _ in batch]
        n = lengths[0]
        m = max(len(w) for x, _ in batch for w in x)
        words = []
        chars = []
        labels = []
        for x, y in batch:
            words.append([ids["word"].get(lower(w), 1) for w in x] + [0] * (n - len(x)))
            labels.append([ids["upos"].get(t, -100) for t in y] + [-100] * (n - len(x)))
            chars.extend(
                [[ids["char"].get(c, 1) for c in w] + [0] * (m - len(w)) for w in x]
            )
            chars.extend([[0] * m] * (n - len(x)))
        yield (
            (
                torch.tensor(words, device=device),
                torch.tensor(chars, device=device),
                lengths,
            ),
            torch.tensor(labels, device=device),
        )


def read(path):
    data = {"train": [], "dev": []}
    with path.open() as f:
        for line in f:
            part, _, forms, groups, indices, tags = json.loads(line)
            if part not in data:
                continue
            x = []
            y = []
            for group, i, t in zip(groups, indices, tags, strict=True):
                x.extend(group)
                target = [None] * len(group)
                target[i] = t
                y.extend(target)
            if len(x) <= 512 and max(map(len, x)) <= 512:
                data[part].append((x, y))
    for rows in data.values():
        rows.sort(key=lambda row: -len(row[0]))
    return data


def batch_stream(training):
    """Shuffle each full pass, carrying the unused tail across validation steps."""
    if not training:
        raise ValueError("empty training split")
    while True:
        random.shuffle(training)
        yield from training


def train(args, *, steps_per_epoch=None, alternate=None, objective=None):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    path = Path(args.lang + ".expand.jsonl")
    receipt = json.loads(Path(str(path) + ".receipt.json").read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != receipt["output_sha256"] or receipt["language"] != args.lang:
        raise ValueError("input receipt mismatch")
    data = read(path)
    words = Counter(lower(w) for x, _ in data["train"] for w in x)
    vocab = {
        "word": SPECIAL
        + [w for w, n in words.most_common() if n >= 2 and w not in SPECIAL],
        "char": SPECIAL + sorted({c for x, _ in data["train"] for w in x for c in w}),
        "upos": SPECIAL + sorted({t for _, y in data["train"] for t in y if t}),
    }
    criterion = nn.functional.cross_entropy if objective is None else objective(vocab)
    model = Model(vocab).cuda()
    train_batches = list(batches(data["train"], vocab, "cuda"))
    if alternate is not None:
        train_batches = alternate(train_batches, data["train"], vocab, args.seed)
    dev = list(batches(data["dev"], vocab, "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0003)
    best = -1
    history = []
    stream = batch_stream(train_batches)
    steps = len(train_batches) if steps_per_epoch is None else steps_per_epoch
    if steps < 1:
        raise ValueError("positive step count required")
    for epoch in range(args.epochs):
        model.train()
        for _ in range(steps):
            batch = next(stream)
            inputs, y = batch() if alternate is not None else batch
            opt.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = criterion(logits.flatten(0, 1), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            correct = total = 0
            for inputs, y in dev:
                pred = model(*inputs).argmax(-1)
                correct += (pred == y).sum().item()
                total += (y != -100).sum().item()
        history.append(dict(epoch=epoch + 1, correct=correct, total=total))
        print(epoch + 1, correct / total, flush=True)
        final = steps_per_epoch is not None and epoch + 1 == args.epochs
        if correct > best or final:
            checkpoint = dict(
                lang=args.lang,
                vocab=vocab,
                model={k: v.cpu() for k, v in model.state_dict().items()},
                epoch=epoch + 1,
                source=sha,
            )
            if correct > best:
                best = correct
                torch.save(checkpoint, args.lang + ".pos.pt")
            if final:
                torch.save(checkpoint, args.lang + ".final.pt")
    Path(args.lang + ".pos.json").write_text(
        json.dumps(
            dict(language=args.lang, source=sha, seed=args.seed, dev=history), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=("ar", "he", "grc", "la", "fa"))
    p.add_argument("--seed", type=int, default=261226)
    p.add_argument("--epochs", type=int, default=12)
    train(p.parse_args())
