"""Fit joint surface edits and representative choices from expand_train.py rows.

Only training forms define the class inventory. A class copies one contiguous
stem of variable length, replacing the surrounding affixes with strings that
may contain word boundaries. Class zero always leaves the surface untouched.
The inference contract is shared with src/nlp/split.h.
"""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


BUCKETS, WIDTH, LIMIT = 32768, 32, 512
IDENTITY = ("", "", "", "", 0)


@lru_cache(maxsize=131072)
def edit(word, parts, index):
    if parts == (word,):
        return IDENTITY
    if len(parts) > 8 or len(word) > 64:
        return None
    joined = " ".join(parts)
    a, b, size = SequenceMatcher(
        None, word, joined, autojunk=False
    ).find_longest_match()
    if not size or len(joined) > 128:
        return None
    return word[:a], word[a + size :], joined[:b], joined[b + size :], index


def apply(word, rule):
    left, right, before, after, index = rule
    end = len(word) - len(right)
    if len(left) >= end or not word.startswith(left) or not word.endswith(right):
        return [word], 0
    return (before + word[len(left) : end] + after).split(" "), index


@lru_cache(maxsize=262144)
def bucket(text):
    h = 2166136261
    for byte in text.encode():
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return 1 + h % (BUCKETS - 1)


def features(words, i):
    w = words[i]
    p = words[i - 1] if i else "^"
    n = words[i + 1] if i + 1 < len(words) else "$"
    ids = [
        bucket("w" + w),
        bucket("l" + str(min(10, len(w)))),
        bucket("p" + p),
        bucket("n" + n),
        bucket("P" + p[-2:]),
        bucket("N" + n[:2]),
        bucket("x" + w[:1] + w[-1:]),
        bucket("y" + w[:2] + w[-2:]),
    ]
    for k in range(1, 5):
        ids.extend(
            (bucket("a" + w[:k]), bucket("z" + w[-k:])) if k <= len(w) else (0, 0)
        )
    return ids


class Classifier(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.lookup = nn.Embedding(BUCKETS, WIDTH, padding_idx=0)
        nn.init.normal_(self.lookup.weight, std=0.075)
        with torch.no_grad():
            self.lookup.weight[0].zero_()
        self.output = nn.Linear(WIDTH, count)
        self.register_buffer("dropout", torch.full((16,), 0.1), persistent=False)

    def forward(self, ids):
        if self.training:
            # Drop lexical and context cues often enough to learn productive affixes.
            ids = ids.masked_fill(
                torch.rand(ids.shape, device=ids.device) < self.dropout, 0
            )
        return self.output(self.lookup(ids).sum(1).tanh())


@torch.no_grad()
def decisions(model, x):
    if model.output.out_features == 1:
        return [(0, 0.0)] * len(x)
    batches = []
    for batch in x.split(4096):
        scores = model(batch)
        values, ids = scores.topk(2, dim=1)
        batches.append(torch.stack((ids[:, 0], values[:, 0] - values[:, 1]), dim=1))
    return [(int(i), d) for i, d in torch.cat(batches).cpu().tolist()]


def decode(words, guesses, rules, margin):
    used = len(words)
    for word, (label, gap) in zip(words, guesses, strict=True):
        if label and gap >= margin and len(word) <= 64:
            parts, index = apply(word, rules[label])
            if used + len(parts) - 1 <= LIMIT:
                used += len(parts) - 1
                yield parts, index
                continue
        yield [word], 0


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    rules = state["rules"]
    model = Classifier(len(rules))
    model.load_state_dict(state["model"])
    model.eval()

    def predict(words):
        if len(words) > LIMIT:
            raise ValueError("too many surface tokens")
        if not words:
            return [], []
        x = torch.tensor([features(words, i) for i in range(len(words))])
        expanded, indices = [], []
        for parts, index in decode(words, decisions(model, x), rules, state["margin"]):
            indices.append(len(expanded) + index)
            expanded.extend(parts)
        return expanded, indices

    return predict


def add_to_gguf(writer, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if len(state["rules"]) == 1:
        return
    writer.add_array(
        "split.rules", ["\t".join(map(str, r)) for r in state["rules"][1:]]
    )
    writer.add_float32("split.margin", state["margin"])
    # These buffers are read directly on CPU. Keep them one-dimensional so
    # the generic GGUF matrix quantizer preserves their F32 representation.
    for name, key in (
        ("table", "lookup.weight"),
        ("head", "output.weight"),
        ("bias", "output.bias"),
    ):
        writer.add_tensor(
            "split." + name, state["model"][key].flatten().contiguous().numpy()
        )


def read(path, split):
    with path.open(encoding="utf-8") as f:
        for line in f:
            part, _, words, groups, indices, tags = json.loads(line)
            if part != split:
                continue
            if not (
                1 <= len(words) <= LIMIT
                and len(words) == len(groups) == len(indices) == len(tags)
            ):
                raise ValueError("invalid expansion dimensions")
            for w, g, i in zip(words, groups, indices):
                if w.split() != [w] or "\0" in w:
                    raise ValueError("invalid surface token")
                if g is None and i is None:
                    # Preserve the surrounding word features without a split target.
                    continue
                if (
                    not isinstance(g, list)
                    or not isinstance(i, int)
                    or not 0 <= i < len(g)
                    or any(t.split() != [t] or "\0" in t for t in g)
                ):
                    raise ValueError("invalid surface expansion")
            yield words, groups, indices


def inputs(rows, device):
    return torch.tensor(
        [features(ws, i) for ws, _, _ in rows for i in range(len(ws))],
        dtype=torch.long,
        device=device,
    )


def metrics(rows, guesses, rules, margin, known):
    c = Counter()
    start = 0
    for words, groups, indices in rows:
        stop = start + len(words)
        predicted = decode(words, guesses[start:stop], rules, margin)
        for word, gold, index, (parts, rep) in zip(
            words, groups, indices, predicted, strict=True
        ):
            if gold is None:
                continue
            exact = parts == gold and index == rep
            c["tokens"] += 1
            c["correct"] += exact
            c["expanded"] += len(gold) > 1
            c["predicted"] += len(parts) > 1
            c["matched"] += exact and len(parts) > 1
            c["same_parts"] += parts == gold
            if word not in known:
                c["unseen_expanded"] += len(gold) > 1
                c["unseen_predicted"] += len(parts) > 1
                c["unseen_matched"] += exact and len(parts) > 1
        start = stop
    if not c["tokens"]:
        raise ValueError("no aligned splitter evaluation targets")
    result = dict(c, accuracy=c["correct"] / c["tokens"])
    for p in ("", "unseen_"):
        result[p + "precision"] = c[p + "matched"] / max(1, c[p + "predicted"])
        result[p + "recall"] = c[p + "matched"] / max(1, c[p + "expanded"])
    return result


def train(args):
    torch.manual_seed(args.seed)
    device = args.device
    rows = list(read(args.data, "train"))
    known = {w for ws, gs, _ in rows for w, g in zip(ws, gs) if g is not None}
    targets = [
        edit(w, tuple(g), i) if g is not None else None
        for ws, gs, ids in rows
        for w, g, i in zip(ws, gs, ids)
    ]
    counts = Counter(targets)
    counts.pop(IDENTITY, None)
    counts.pop(None, None)
    rules = [IDENTITY] + [rule for rule, n in counts.most_common(255) if n >= 2]
    labels = {r: i for i, r in enumerate(rules)}
    x = inputs(rows, device)
    y = torch.tensor([labels.get(r, -1) for r in targets], device=device)
    valid = (y >= 0).nonzero().flatten()
    if not len(valid):
        raise ValueError("no learnable training examples")
    print(
        "training tokens",
        len(y),
        "covered",
        len(valid),
        "classes",
        len(rules),
        flush=True,
    )
    del rows, targets
    dev = list(read(args.data, "dev"))
    if not dev:
        raise ValueError("development split required")
    dx = inputs(dev, device)
    model = Classifier(len(rules)).to(device)
    if args.affix:
        # Keep productive word boundaries when the lexical/context cues disappear.
        model.dropout.copy_(
            torch.tensor(
                [0.25, 0.04, 0.48, 0.48, 0.38, 0.38, 0.12, 0.12] + [0.04] * 8,
                device=device,
            )
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    best = None
    for epoch in range(args.epochs if len(rules) > 1 else 1):
        model.train()
        order = valid[torch.randperm(len(valid), device=device)]
        for batch in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        guesses = decisions(model, dx)
        for margin in (0.0, 0.5, 1.0, 1.5, 2.0):
            report = metrics(dev, guesses, rules, margin, known)
            score = (report["correct"], report["precision"], margin)
            if best is None or score > best:
                best = score
                state = dict(
                    model={
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                    rules=rules,
                    margin=margin,
                    epoch=epoch + 1,
                    dev=report,
                )
        print("epoch", epoch + 1, "best dev", best, flush=True)
    torch.save(state, args.output)
    result = {k: state[k] for k in ("epoch", "margin", "dev")}
    result["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    result["classes"] = len(rules)
    test = list(read(args.data, "test"))
    if test:
        model.load_state_dict(state["model"])
        result["test"] = metrics(
            test, decisions(model, inputs(test, device)), rules, state["margin"], known
        )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--affix",
        action="store_true",
        help="Drop lexical/context cues more often than affix cues",
    )
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=261226)
    train(parser.parse_args())
