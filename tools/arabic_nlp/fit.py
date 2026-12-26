"""Fit crisp_ar_v2 from [split, domain, words, [[pos, rel, ner, head], ...]] JSONL.

Indices are zero based. Use -100 for missing labels and the root's head.
Test rows never enter optimization or model selection.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import unicodedata

from gguf import GGUFWriter
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from train import NER, POS, REL, norm

WIDTHS = {"sm": 32, "md": 96, "lg": 192}
TASKS = (len(POS), len(REL), len(NER))
IGNORE = -100


@lru_cache(maxsize=262144)
def bucket(key):
    h = 2166136261
    for byte in key.encode("utf-8"):
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return 1 + h % 32767


def normalized(word, language):
    if language == "ar":
        return norm(word)
    if language == "la":
        nfd = unicodedata.normalize("NFD", word)
        return "".join(
            c for c in nfd if not unicodedata.category(c).startswith("M")
        ).translate(
            str.maketrans(
                {
                    "æ": "ae",
                    "Æ": "Ae",
                    "œ": "oe",
                    "Œ": "Oe",
                    "V": "U",
                    "v": "u",
                    "J": "I",
                    "j": "i",
                }
            )
        )
    word = unicodedata.normalize("NFC", word)
    return word.translate(str.maketrans("يك", "یک")) if language == "fa" else word


def features(words, language="ar"):
    """Match src/nlp/context.cpp, including repetitions of the learned zero row."""
    tokens = ["^", *(normalized(w, language) for w in words), "$"]
    rows = []
    for i, w in enumerate(tokens[1:-1], 1):
        ids = [
            0,
            bucket("w" + w),
            bucket("p" + tokens[i - 1]),
            bucket("n" + tokens[i + 1]),
        ]
        for k in (1, 2, 3):
            ids.extend(
                (bucket("a" + w[:k]), bucket("z" + w[-k:])) if k <= len(w) else (0, 0)
            )
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Embedding(32768, width)
        nn.init.normal_(self.encoder.weight, std=0.075)
        self.dropout = nn.Dropout(0.18)
        self.mixer = nn.Linear(width * 3, width, bias=False)
        self.labels = nn.Linear(width, sum(TASKS), bias=False)
        self.arc = nn.Linear(width, width)
        self.distance = nn.Module()
        # Nearby heads are a useful prior even before learning left/right asymmetry.
        self.distance.bias = nn.Parameter(
            -torch.arange(-32, 33).abs().float().log1p() * 1.5
        )

    def forward(self, x, lengths):
        h = self.dropout(self.encoder(x).sum(2).tanh())
        pos = torch.arange(x.size(1), device=x.device)
        prev = h.index_select(1, (pos - 1).clamp_min(0))
        right = torch.minimum(pos + 1, lengths[:, None] - 1)
        nxt = h.gather(1, right[..., None].expand_as(h))
        hidden = self.mixer(torch.cat((prev, h, nxt), dim=-1)).tanh()
        delta = (pos[None, :] - pos[:, None]).clamp(-32, 32) + 32
        arcs = self.arc(hidden) @ hidden.transpose(1, 2) + self.distance.bias[delta]
        return hidden, self.labels(hidden), arcs


def read_data(path, device, language):
    # Store whole length buckets on the training device. Shuffle rows within
    # buckets each epoch, and mix batches across buckets to avoid length bias.
    groups = defaultdict(list)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            split, domain, words, labels = json.loads(line)
            if split == "test":
                continue
            n = len(words)
            if split not in ("train", "dev") or not 1 <= n <= 512 or len(labels) != n:
                raise ValueError(f"{path}:{i}: invalid split or sentence size")
            for j, row in enumerate(labels):
                if (
                    len(row) != 4
                    or row[3] == j
                    or any(
                        not isinstance(t, int) or (t != IGNORE and not 0 <= t < bound)
                        for t, bound in zip(row, (*TASKS, n))
                    )
                ):
                    raise ValueError(f"{path}:{i}: invalid label at {domain} token {j}")
            digest.update(line)
            groups[split, (n + 7) // 8].append(
                (features(words, language), torch.tensor(labels))
            )
    data = {"train": [], "dev": []}
    for (split, _), rows in sorted(groups.items()):
        lengths = torch.tensor([len(x) for x, _ in rows])
        n = int(lengths.max())
        x = torch.zeros(len(rows), n, 10, dtype=torch.long)
        y = torch.full((len(rows), n, 4), IGNORE, dtype=torch.long)
        for j, (ids, labels) in enumerate(rows):
            x[j, : len(ids)] = ids
            y[j, : len(ids)] = labels
        data[split].append((x.to(device), lengths.to(device), y.to(device)))
    if not all(data.values()):
        raise ValueError("Both train and dev sentences are required")
    return data, digest.hexdigest()


def batches(groups, rng=None):
    order = []
    for x, lengths, y in groups:
        size = max(1, 2048 // x.size(1))
        if rng is None:
            order.extend(zip(x.split(size), lengths.split(size), y.split(size)))
        else:
            ids = torch.randperm(len(x), device=x.device)
            order.extend((x, lengths, y, ix) for ix in ids.split(size))
    if rng is not None:
        rng.shuffle(order)
        for x, lengths, y, ix in order:
            yield (
                x.index_select(0, ix),
                lengths.index_select(0, ix),
                y.index_select(0, ix),
            )
    else:
        yield from order


def losses(net, x, lengths, y):
    _, labels, arcs = net(x, lengths)
    pos = torch.arange(x.size(1), device=x.device)
    invalid = (pos[None, None, :] >= lengths[:, None, None]) | (
        pos[:, None] == pos[None, :]
    )
    # Finite mask also handles one-token sentences without a valid arc.
    heads = arcs.masked_fill(invalid, -1e9)
    scores = (*labels.split(TASKS, dim=-1), heads)
    totals = torch.stack(
        [
            cross_entropy(
                s.flatten(0, 1),
                y[:, :, i].reshape(-1),
                ignore_index=IGNORE,
                reduction="sum",
            )
            for i, s in enumerate(scores)
        ]
    )
    counts = (y != IGNORE).sum((0, 1))
    return totals, counts


def export(path, state, size, checksum, language="ar", ner=True):
    arch = "crisp_ar_v2" if language == "ar" and ner else "crisp_nlp_v2"
    writer = GGUFWriter(str(path), arch)
    if arch == "crisp_nlp_v2":
        writer.add_string(arch + ".language", language)
        writer.add_bool(arch + ".ner", ner)
    writer.add_name(
        (
            "CrispArabic v2 "
            if arch == "crisp_ar_v2"
            else "CrispNLP " + language + " v2 "
        )
        + size
    )
    writer.add_string(arch + ".train_dev_sha256", checksum)
    for name, p in state.items():
        writer.add_tensor(name, p.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def fit(args, data, checksum, size):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    net = Model(WIDTHS[size]).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=args.device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.0005
    )
    ner = any((y[:, :, 2] > 0).any().item() for _, _, y in data["train"])
    log = dict(
        language=args.language,
        lr=args.lr,
        ner=ner,
        size=size,
        seed=args.seed,
        train_dev_sha256=checksum,
        epochs=[],
    )
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        net.train()
        train = torch.zeros((), device=args.device)
        steps = 0
        for batch in batches(data["train"], rng):
            opt.zero_grad(set_to_none=True)
            totals, counts = losses(net, *batch)
            loss = (totals / counts.clamp_min(1)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            train += loss.detach()
            steps += 1
        schedule.step()
        net.eval()
        with torch.no_grad():
            sums = torch.zeros(4, device=args.device)
            counts = torch.zeros_like(sums)
            for batch in batches(data["dev"]):
                t, c = losses(net, *batch)
                sums += t
                counts += c
            dev = (sums / counts.clamp_min(1)).tolist()
        score = sum(dev)
        if not math.isfinite(score) or not counts.sum().item():
            raise ValueError("Missing or non-finite validation loss")
        log["epochs"].append(dict(train=float(train) / steps, dev_ce=dev))
        if score < best:
            best = score
            log["best_epoch"] = epoch
            export(
                args.output / (size + ".gguf"),
                {k: v.cpu() for k, v in net.state_dict().items()},
                size,
                checksum,
                args.language,
                ner,
            )
        (args.output / (size + ".json")).write_text(json.dumps(log, indent=2) + "\n")
        print(size, epoch, log["epochs"][-1], "best", log["best_epoch"], flush=True)
        if epoch - log["best_epoch"] >= 2:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", nargs="+", choices=WIDTHS, default=list(WIDTHS))
    parser.add_argument(
        "--language", choices=["ar", "he", "fa", "grc", "la"], default="ar"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lr", type=float, default=0.004)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=261226)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    data, checksum = read_data(args.data, args.device, args.language)
    print("train+dev", checksum, flush=True)
    for size in args.sizes:
        fit(args, data, checksum, size)


if __name__ == "__main__":
    main()
