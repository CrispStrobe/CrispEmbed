#!/usr/bin/env python3
"""Train accents, breathings, iota subscript and diaeresis for Ancient Greek.

  python tools/diacritics/panels.py PANELS --only greek
  python tools/diacritics/train/greek.py PANELS OUT.gguf [--epochs 16] [--minutes 120] [--smaller q8_0]

Learns from greek-text.txt and chooses the epoch with a part of greek-dev.txt.
It never opens the test panel, and the authors of the three texts differ. An
epoch is --round million letters. After every epoch the state is stored beside
OUT; the same command goes on from there.

A grave accent is learnt as an acute one, because it depends only on what
follows. Half of the passages lose their punctuation, some their capitals. The
model reads letters without marks: normalise text to NFD first.
"""

import argparse
import random
import unicodedata
from pathlib import Path

import numpy as np
import torch
from common import OVERLAP, WINDOW, Tagger, arguments, convert, finish, fit, write_tensors

SMALL = "αβγδεζηθικλμνξοπρστυφχψω"
CAPITALS = SMALL.upper()
PUNCTUATION = [" ", ",", ".", "\u00b7", ";", ":", "(", ")", "-", '"', "\u2019"]
ALPHABET = ["", "O", "5", *PUNCTUATION, *SMALL, *CAPITALS]  # nothing, unknown, digit
IDS = {c: i for i, c in enumerate(ALPHABET)}
SAME = {"ς": "σ", "ϲ": "σ", "Ϲ": "Σ", "\u0387": "\u00b7", "\u037e": ";", "?": ";", "!": ".", "'": "\u2019", "\u02bc": "\u2019",
        "\u1fbd": "\u2019", "\u1fbf": "\u2019", "\u2018": "\u2019", "\u2013": "-", "\u2014": "-", "[": "(", "]": ")", "\u27e8": "(", "\u27e9": ")",
        "\u201c": '"', "\u201d": '"', "\u00ab": '"', "\u00bb": '"', "\n": " ", "\t": " ", "\u00a0": " "}  # fmt: skip
SPACE, FIRST, FIRST_CAPITAL = IDS[" "], IDS["α"], IDS["Α"]
VOWELS = "αεηιουωρ"
MARKS = [0x308, 0x313, 0x314, 0x301, 0x342, 0x345]  # in the order in which a label writes them


def table() -> np.ndarray:
    ids = np.ones(0x3000, np.uint8)
    for c, i in IDS.items():
        if c and c not in "O5":
            ids[ord(c)] = i
    for c, to in SAME.items():
        ids[ord(c)] = IDS[to]
    ids[ord("0") : ord("9") + 1] = IDS["5"]
    return ids


def read(text: str):
    """For each letter its number and the set of its marks as bits."""
    codes = np.frombuffer(unicodedata.normalize("NFD", text).encode("utf-32-le"), np.uint32)
    codes = np.where(codes < 0x3000, codes, 0x2FFF)
    bit = np.zeros(0x3000, np.uint8)
    for i, m in enumerate(MARKS):
        bit[m] = 1 << i
    bit[0x300] = bit[0x301]
    combining = np.zeros(0x3000, bool)
    combining[0x300:0x370] = True
    base = ~combining[codes]
    base[0] = True
    marks = np.bitwise_or.reduceat(bit[codes], np.flatnonzero(base))
    return table()[codes[base]], marks


class Corpus:
    def __init__(self, path: Path) -> None:
        self.ids, marks = read(path.read_text(encoding="utf-8"))
        self.asked = np.isin(self.ids, [IDS[c] for c in VOWELS + VOWELS.upper()])
        n = np.bincount(marks[self.asked], minlength=64)
        self.sets = [0, *(int(s) for s in np.argsort(-n, kind="stable") if s and n[s] >= 1000)]
        self.labels = ["".join(chr(m) for i, m in enumerate(MARKS) if s >> i & 1) for s in self.sets]
        self.y = self.number(self.ids, marks)

    def number(self, ids, marks):
        """-1: not scored. A set of marks that is too rare for a label is not learnt."""
        to = np.full(64, -1, np.int8)
        to[self.sets] = np.arange(len(self.sets))
        return np.where(np.isin(ids, [IDS[c] for c in VOWELS + VOWELS.upper()]), to[marks], -1)

    def batches(self, rng: random.Random, letters: int, steps: int):
        """Equal lengths, so that nothing is padded. Rows begin with a word."""
        lower = np.arange(len(ALPHABET))
        lower[FIRST_CAPITAL:] = np.arange(FIRST, FIRST_CAPITAL)
        for _ in range(steps):
            length = rng.choice((48, 64, 96, 128, 128, 160))
            xs, ys = [], []
            for _ in range(letters // length):
                at = rng.randrange(len(self.ids) - 2 * length - 100)
                x, y = self.ids[at : at + 2 * length + 100].astype(np.int64), self.y[at : at + 2 * length + 100].astype(np.int64)
                start = np.flatnonzero(x[:100] == SPACE)
                start = start[0] + 1 if len(start) else 0
                x, y = x[start:], y[start:]
                if rng.random() < 0.5:
                    keep = (x < IDS[","]) | (x > IDS['"'])
                    x, y = x[keep], y[keep]
                if rng.random() < 0.2:
                    x = lower[x]
                x, y = x[:length], y[:length].copy()
                spaces = np.flatnonzero(x == SPACE)
                y[spaces[-1] if len(spaces) else 0 :] = -1  # The last word may be cut.
                xs.append(x)
                ys.append(y)
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))[..., None]


class Dev:
    """Every so many passages of a panel, about `words` words."""

    def __init__(self, path: Path, train: Corpus, words: int) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = [" ".join(line.split()[:60]) for line in lines]
        lines = lines[:: max(1, sum(len(line.split()) for line in lines) // words)]
        self.lines = []
        for line in sorted(lines, key=len):
            ids, marks = read(line)
            y = train.number(ids, marks)
            y[(y < 0) & np.isin(ids, [IDS[c] for c in VOWELS + VOWELS.upper()])] = -2  # rare marks: wrong
            self.lines.append((ids.astype(np.int64), y))

    @torch.no_grad()
    def right(self, model) -> float:
        model.eval()
        right = words = 0
        for ids, y in self.lines:
            best = model(torch.from_numpy(ids)[None])[0][0].argmax(-1).numpy()
            word = np.cumsum(ids == SPACE)
            wrong = (y != -1) & (best != y)
            right += word[-1] + 1 - len(set(word[wrong]))
            words += word[-1] + 1
        model.train()
        return 100 * right / words


def write(model: Tagger, labels, out: str, kind: str, source: Path) -> None:
    w = convert.Writer(out, kind)
    w.header(
        name="Ancient Greek accents", author="CrispStrobe", licence="CC-BY-SA-4.0",
        url="https://github.com/CrispStrobe/CrispEmbed", language="grc", source=source,
        **{"rnn.kind": "lstm", "rnn.layers": len(model.rnn), "rnn.merge": "sum"},
        window=WINDOW, overlap=OVERLAP, unknown_id=IDS["O"],
    )  # fmt: skip
    ids = {c: i for c, i in IDS.items() if c and c not in "O5"} | {c: IDS[to] for c, to in SAME.items()}
    ids |= {c: IDS["5"] for c in "0123456789"}
    w.characters(ids, {*range(0x300, 0x370), 0x200C, 0x200D, 0x200E, 0x200F, 0xFEFF})
    w.heads([("marks", labels, VOWELS + VOWELS.upper())])
    write_tensors(w, model, ("marks",))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments(p)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--round", type=float, default=4.0, help="million letters in an epoch")
    p.add_argument("--dropout", type=float, default=0.1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    source = a.panels / "greek-text.txt"
    train = Corpus(source)
    dev = Dev(a.panels / "greek-dev.txt", train, 30000)
    print(len(train.ids), "letters", [" ".join(f"{ord(c):x}" for c in x) for x in train.labels], flush=True)
    model = Tagger(len(ALPHABET), a.width, [len(train.labels)], a.dropout)
    each = int(a.round * 1e6) // a.letters
    average, best, log = fit(
        model, a, each, lambda: train.batches(rng, a.letters, each), lambda m: (dev.right(m), {}), rng,
        {"labels": train.labels, "width": a.width}, lambda m, out, kind: write(m, train.labels, out, kind, source),
    )  # fmt: skip
    finish(average, a, best, log, [source], lambda m, labels, out, kind: write(m, labels, out, kind, source))


if __name__ == "__main__":
    main()
