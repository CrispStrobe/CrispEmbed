"""Fit an experimental surface-token model. No corpus downloads."""

import argparse
from functools import lru_cache
from pathlib import Path
import unicodedata as ud
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from gguf import GGUFWriter

POS = (
    "NOUN VERB ADJ ADP PROPN PRON DET CCONJ ADV NUM PUNCT PART AUX SCONJ X SYM".split()
)
REL = "root nsubj obj case obl amod nmod punct advmod cc conj other".split()
NER = "O PER LOC ORG".split()


@lru_cache(maxsize=131072)
def norm(w):
    w = ud.normalize("NFC", w).translate(
        str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "ااااي01234567890123456789", "ـ")
    )
    return "".join(
        "لا" if 0xFEF5 <= ord(c) <= 0xFEFC else c
        for c in w
        if not (ud.category(c).startswith("M") and "ARABIC" in ud.name(c, ""))
    )


def features(words):
    words = list(map(norm, words))
    x = torch.zeros(len(words), 1024)
    x[:, 0] = 1
    for i, w in enumerate(words):
        keys = [
            "w" + w,
            "p" + (words[i - 1] if i else "^"),
            "n" + (words[i + 1] if i + 1 < len(words) else "$"),
        ]
        for k in (1, 2):
            if k <= len(w):
                keys.extend(["a" + w[:k], "z" + w[-k:]])
        for key in keys:
            h = 2166136261
            for b in key.encode():
                h = ((h ^ b) * 16777619) & 0xFFFFFFFF
            x[i, 1 + h % 1023] = 1
    return x


def examples(path):
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows = [r.split("/") for r in line.split()]
        words = [r[0] for r in rows]
        labels = [
            [POS.index(r[1]), REL.index(r[3]), NER.index(r[4] if len(r) > 4 else "O")]
            for r in rows
        ]
        heads = [int(r[2]) - 1 for r in rows]
        if heads.count(-1) != 1 or len(rows) > 512:
            raise ValueError(line)
        for i, h in enumerate(heads):
            if (h == -1) != (rows[i][3] == "root"):
                raise ValueError(line)
            seen = {i}
            while h != -1:
                if h in seen or not 0 <= h < len(rows):
                    raise ValueError(line)
                seen.add(h)
                h = heads[h]
        yield words, features(words), torch.tensor(labels), torch.tensor(heads)


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Linear(1024, width, bias=False)
        self.labels = nn.Linear(width, 32, bias=False)
        self.arc = nn.Linear(width, width)

    def forward(self, x):
        h = self.encoder(x).tanh()
        return h, self.labels(h), self.arc(h) @ h.T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).with_name("seed.txt")
    )
    parser.add_argument("--size", choices=["sm", "md", "lg"], default="sm")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(261226)
    net = Model({"sm": 32, "md": 96, "lg": 192}[args.size])
    data = list(examples(args.data))
    if not data or args.epochs < 1:
        raise ValueError("need data and positive epochs")
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for epoch in range(args.epochs):
        for start in range(0, len(data), 16):
            losses = []
            for _, x, y, heads in data[start : start + 16]:
                _, labels, arcs = net(x)
                loss = sum(
                    cross_entropy(scores, y[:, i])
                    for i, scores in enumerate(labels.split([16, 12, 4], dim=1))
                )
                if len(heads) > 1:
                    loss = loss + cross_entropy(arcs, heads, ignore_index=-1)
                losses.append(loss)
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            opt.step()
    writer = GGUFWriter(str(args.output), "crisp_ar_v1")
    writer.add_name("CrispArabic " + args.size)
    for name, p in net.state_dict().items():
        writer.add_tensor(name, p.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if args.reference:
        import numpy as np

        with torch.no_grad():
            h, y, a = net(data[0][1])
            np.savez(args.reference, hidden=h.numpy(), labels=y.numpy(), arcs=a.numpy())


if __name__ == "__main__":
    main()
