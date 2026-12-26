#!/usr/bin/env python3
"""Train vowel points for older Hebrew, and write a GGUF.

  python tools/diacritics/panels.py PANELS --only hebrew
  python tools/diacritics/train/hebrew.py PANELS OUT.gguf [--texts bible,mishnah] [--start OLD.gguf.pt] [--epochs 30] [--width 384] [--minutes 60]

Reads hebrew-bible-train.txt and, to choose the epoch, hebrew-bible-dev.txt, or
those of the other texts. It never opens a test panel. After every epoch the state is stored beside OUT;
the same command goes on from there. The network is the one of Nakdimon 2: two
bidirectional LSTM layers, the directions added up, a dense layer and three
heads. The labels are the sets of marks that occur in the training text.
"""

import argparse
import random
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from common import OVERLAP, WINDOW, Tagger, arguments, convert, finish, fit, write_tensors

LETTERS = [chr(c) for c in range(0x5D0, 0x5EB)]
PUNCTUATION = [" ", "-", ",", ".", ":", ";", "?", "!", '"', "'", "(", ")"]
ALPHABET = ["", "O", "5", *PUNCTUATION, *LETTERS]  # nothing, unknown, digit
IDS = {c: i for i, c in enumerate(ALPHABET)}
DAGESH, SIN = {"\u05bc"}, {"\u05c1", "\u05c2"}


def split(text: str):
    """Letters, and for each the marks for the three heads."""
    out = []
    for c in unicodedata.normalize("NFD", text):
        if unicodedata.combining(c):
            out[-1][1 + (0 if c not in DAGESH | SIN else 1 if c in DAGESH else 2)] += c
        else:
            out.append([c, "", "", ""])
    return out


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
    write_tensors(w, model, ("niqqud", "dagesh", "sin"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments(p)
    p.add_argument("--texts", default="bible", help="of bible, mishnah, rashi and yerushalmi, with commas")
    p.add_argument("--start", type=Path, help="a .gguf.pt of this program to go on from, with its labels and width")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--dropout", type=float, default=0.3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    texts = a.texts.split(",")
    sources = [a.panels / f"hebrew-{t}-train.txt" for t in texts]
    start = torch.load(a.start, weights_only=False) if a.start else None
    train = Corpus(sources, start and start["labels"])
    dev = [Corpus([a.panels / f"hebrew-{t}-dev.txt"], train.labels) for t in texts]
    model = Tagger(len(ALPHABET), a.width, [len(x) for x in train.labels], a.dropout)
    if start:
        model.load_state_dict(start["model"])
    name = "Biblical Hebrew points" if texts == ["bible"] else "Older Hebrew points"
    each = sum(len(v[0]) for v in train.verses) // a.letters

    def score(m):
        each_right = [words_right(m, d) for d in dev]
        return sum(each_right) / len(each_right), {t: round(x, 2) for t, x in zip(texts, each_right)} if len(dev) > 1 else {}

    average, best, log = fit(
        model, a, each, lambda: train.batches(rng, a.letters), score, rng, {"labels": train.labels, "width": a.width},
        lambda m, out, kind: write(m, train.labels, out, kind, sources[0], name),
    )  # fmt: skip
    finish(average, a, best, log, sources, lambda m, labels, out, kind: write(m, labels, out, kind, sources[0], name))


if __name__ == "__main__":
    main()
