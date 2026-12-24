#!/usr/bin/env python3
"""Train vowel points for older Hebrew, and write a GGUF.

  python tools/diacritics/panels.py PANELS --only hebrew
  python tools/diacritics/train/hebrew.py PANELS OUT.gguf [--texts bible,mishnah] [--epochs 30] [--width 384] [--minutes 60]

Reads hebrew-bible-train.txt and, to choose the epoch, hebrew-bible-dev.txt, or
those of the other texts. It never opens a test panel. After every epoch the state is stored beside OUT;
the same command goes on from there. The network is the one of Nakdimon 2: two
bidirectional LSTM layers, the directions added up, a dense layer and three
heads. The labels are the sets of marks that occur in the training text.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("convert", ROOT / "models/convert-diacritizer-to-gguf.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

LETTERS = [chr(c) for c in range(0x5D0, 0x5EB)]
PUNCTUATION = [" ", "-", ",", ".", ":", ";", "?", "!", '"', "'", "(", ")"]
ALPHABET = ["", "O", "5", *PUNCTUATION, *LETTERS]  # nothing, unknown, digit
IDS = {c: i for i, c in enumerate(ALPHABET)}
DAGESH, SIN = {"\u05bc"}, {"\u05c1", "\u05c2"}
WINDOW, OVERLAP = 128, 64


def split(text: str):
    """Letters, and for each the marks for the three heads."""
    out = []
    for c in unicodedata.normalize("NFD", text):
        if unicodedata.combining(c):
            out[-1][1 + (0 if c not in DAGESH | SIN else 1 if c in DAGESH else 2)] += c
        else:
            out.append([c, "", "", ""])
    return out


class Tagger(nn.Module):
    def __init__(self, width: int, labels: list[int], dropout: float) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(ALPHABET), width)
        self.rnn = nn.ModuleList(nn.LSTM(width, width, batch_first=True, bidirectional=True) for _ in range(2))
        self.dense = nn.Linear(width, width)
        self.heads = nn.ModuleList(nn.Linear(width, n) for n in labels)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):
        x = self.drop(self.embed(ids))
        for layer in self.rnn:
            y = layer(x)[0]
            x = self.drop(y[..., : y.shape[-1] // 2] + y[..., y.shape[-1] // 2 :])
        x = self.drop(self.dense(x))
        return [h(x) for h in self.heads]


class Corpus:
    def __init__(self, paths: list[Path], labels=None) -> None:
        verses = [split(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
        if labels is None:
            seen = [Counter(l[1 + h] for v in verses for l in v) for h in range(3)]
            labels = [["", *sorted(m for m, n in s.items() if m and n >= 20)] for s in seen]
        self.labels = labels
        number = [{m: i for i, m in enumerate(names)} for names in labels]
        self.verses = []
        for v in verses:
            ids = np.array([IDS.get(l[0], 1) for l in v], np.int64)
            # -1: not scored. A set of marks that is too rare for a label is not learnt.
            y = np.array([[number[h].get(l[1 + h], -1) if l[0] in LETTERS else -1 for h in range(3)] for l in v], np.int64)
            self.verses.append((ids, y))

    def batches(self, rng: random.Random, letters: int):
        """Equal lengths, so that nothing is padded. Some start inside a verse,
        and verses follow each other with and without punctuation."""
        order = list(range(len(self.verses)))
        total = sum(len(v[0]) for v in self.verses)
        nothing = np.full((1, 3), -1)
        for _ in range(total // letters):
            length = rng.choice((48, 64, 96, 128, 128, 160))
            xs, ys = [], []
            for _ in range(letters // length):
                at, n, x, y = rng.choice(order), 0, [], []
                while n < length:
                    ids, marks = self.verses[at % len(order)]
                    if not n and rng.random() < 0.5:
                        spaces = np.flatnonzero(ids == IDS[" "])
                        if len(spaces):
                            cut = rng.choice(spaces) + 1
                            ids, marks = ids[cut:], marks[cut:]
                    ids = ids.copy()
                    if rng.random() < 0.3:  # Editions write a hyphen or a comma here and there.
                        spaces = np.flatnonzero(ids == IDS[" "])
                        for s in spaces:
                            if rng.random() < 0.15:
                                ids[s] = IDS["-"]
                    end = rng.choice(([" "], [".", " "], [":", " "], [",", " "]))
                    x += [ids, [IDS[c] for c in end]]
                    y += [marks, *[nothing] * len(end)]
                    n += len(ids) + len(end)
                    at += 1
                x, y = np.concatenate(x)[:length], np.concatenate(y)[:length].copy()
                spaces = np.flatnonzero(x < IDS["\u05d0"])
                y[spaces[-1] if len(spaces) else 0 :] = -1  # The last word may be cut.
                xs.append(x)
                ys.append(y)
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


@torch.no_grad()
def words_right(model, corpus: Corpus) -> float:
    model.eval()
    right = words = 0
    for ids, marks in corpus.verses:
        best = np.stack([h[0].argmax(-1).numpy() for h in model(torch.from_numpy(ids)[None])], -1)
        letter = ids >= IDS["\u05d0"]
        wrong = (best != marks).any(-1) & letter
        word = np.cumsum(ids == IDS[" "])
        right += word[-1] + 1 - len(set(word[wrong]))
        words += word[-1] + 1
    model.train()
    return 100 * right / words


def write(model: Tagger, labels, out: str, kind: str, source: Path, name: str = "Biblical Hebrew points") -> None:
    w = convert.Writer(out, kind)
    w.header(
        name=name, author="CrispStrobe", licence="MIT",
        url="https://github.com/CrispStrobe/CrispEmbed", language="hbo", source=source,
        **{"rnn.kind": "lstm", "rnn.layers": len(model.rnn), "rnn.merge": "sum"},
        window=WINDOW, overlap=OVERLAP, unknown_id=IDS["O"],
    )  # fmt: skip
    same = {"\u05be": "-", "\u2013": "-", "\u2014": "-", "\u05f3": "'", "\u2019": "'", "\u05f4": '"', "\u201c": '"', "\u201d": '"',
            "\u05c3": ":", "\n": " ", "\t": " ", "\u00a0": " ", "[": "(", "]": ")"}  # fmt: skip
    ids = {c: i for c, i in IDS.items() if c in PUNCTUATION or c in LETTERS} | {c: IDS[to] for c, to in same.items()}
    ids |= {c: IDS["5"] for c in "0123456789"}
    skip = {c for c in range(0x591, 0x5C8) if unicodedata.combining(chr(c))} | {0x34F, 0x200C, 0x200D, 0x200E, 0x200F, 0xFEFF}
    w.characters(ids, skip)
    # A head is asked only for letters that had one of its marks in the training text.
    letters = "".join(LETTERS)
    w.heads(list(zip(("niqqud", "dagesh", "sin"), labels, (letters, letters, "\u05e9"))))
    array = lambda t: t.detach().numpy()  # noqa: E731
    w.tensor("embed.weight", array(model.embed.weight))
    for i, layer in enumerate(model.rnn):
        for name, suffix in (("fwd", ""), ("bwd", "_reverse")):
            x, h, bx, bh = (array(getattr(layer, f"{p}_l0{suffix}")) for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
            w.tensor(f"rnn.{i}.{name}.wx", x, matrix=True)
            w.tensor(f"rnn.{i}.{name}.wh", h.T)
            w.tensor(f"rnn.{i}.{name}.bx", bx + bh)
    w.tensor("dense.weight", array(model.dense.weight), matrix=True)
    w.tensor("dense.bias", array(model.dense.bias))
    for name, head in zip(("niqqud", "dagesh", "sin"), model.heads):
        w.tensor(f"head.{name}.weight", array(head.weight))
        w.tensor(f"head.{name}.bias", array(head.bias))
    w.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("panels", type=Path)
    p.add_argument("out")
    p.add_argument("--texts", default="bible", help="of bible and mishnah, with commas")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--minutes", type=float, default=1e9, help="stop after this time and keep the best epoch")
    p.add_argument("--width", type=int, default=384, help="a multiple of 32 can be stored as q8_0")
    p.add_argument("--smaller", default="", help="also write these types: f16, q8_0, with commas. Works after the training too")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--letters", type=int, default=8192, help="in a batch")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    texts = a.texts.split(",")
    sources = [a.panels / f"hebrew-{t}-train.txt" for t in texts]
    train = Corpus(sources)
    dev = [Corpus([a.panels / f"hebrew-{t}-dev.txt"], train.labels) for t in texts]
    model = Tagger(a.width, [len(x) for x in train.labels], a.dropout)
    average = copy.deepcopy(model)
    each = sum(len(v[0]) for v in train.verses) // a.letters
    steps = each * a.epochs
    optimizer = torch.optim.AdamW(model.parameters(), a.rate, weight_decay=0.01)
    curve = lambda s: min((s + 1) / (0.05 * steps), 0.5 + 0.5 * math.cos(math.pi * s / steps)) + 0.01  # noqa: E731
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, curve)
    print("labels", [len(x) for x in train.labels], "weights", sum(p.numel() for p in model.parameters()), "steps", steps, flush=True)
    name = "Biblical Hebrew points" if texts == ["bible"] else "Older Hebrew points"
    start, best, log = time.time(), -1.0, []
    stored = Path(a.out + ".state")
    if stored.exists():
        state = torch.load(stored, weights_only=False)
        assert state["steps"] == steps, f"{stored} is from a run with other settings"
        for part, value in zip((model, average, optimizer, schedule), state["parts"]):
            part.load_state_dict(value)
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch"])
        best, log = state["best"], state["log"]
        print("continues after epoch", len(log), flush=True)
    for epoch in range(len(log), a.epochs):
        total = n = 0
        for x, y in train.batches(rng, a.letters):
            loss = sum(nn.functional.cross_entropy(h.flatten(0, 1), y[..., i].flatten(), ignore_index=-1) for i, h in enumerate(model(x)))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                keep = min(0.995, n / (n + 10) if not epoch else 1)
                for e, m in zip(average.parameters(), model.parameters()):
                    e.lerp_(m, 1 - keep)
            total, n = total + loss.item(), n + 1
        each_right = [words_right(average, d) for d in dev]
        right = sum(each_right) / len(each_right)
        log.append({"epoch": epoch + 1, "loss": round(total / n, 4), "dev_words_right": round(right, 2)})
        if len(dev) > 1:
            log[-1] |= {t: round(x, 2) for t, x in zip(texts, each_right)}
        print(json.dumps(log[-1]), f"{time.time() - start:.0f} s", flush=True)
        if right > best:
            best = right
            write(average, train.labels, a.out, "f32", sources[0], name)
            torch.save({"model": average.state_dict(), "labels": train.labels, "width": a.width}, a.out + ".pt")
        state = {"steps": steps, "parts": [x.state_dict() for x in (model, average, optimizer, schedule)],
                 "rng": rng.getstate(), "torch": torch.get_rng_state(), "best": best, "log": log}  # fmt: skip
        torch.save(state, str(stored) + ".new")
        Path(str(stored) + ".new").replace(stored)
        if time.time() - start > a.minutes * 60:
            break
    kept = torch.load(a.out + ".pt", weights_only=False)
    average.load_state_dict(kept["model"])
    for kind in filter(None, a.smaller.split(",")):
        write(average, kept["labels"], f"{a.out.removesuffix('.gguf')}-{kind}.gguf", kind, sources[0], name)
    card = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in ("panels", "out", "threads", "smaller")}
    card |= {"train_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}, "gguf_sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}
    Path(a.out + ".json").write_text(json.dumps(card | {"best_dev_words_right": round(best, 2), "epochs_run": log}, indent=2) + "\n")


if __name__ == "__main__":
    main()
