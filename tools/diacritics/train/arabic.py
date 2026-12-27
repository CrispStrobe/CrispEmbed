"""Experimental classical Arabic vowel restoration. Frozen, hash-checked Arabic text only."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import requests
import torch
from torch.nn import functional as F

from common import Tagger, convert, write_tensors

SOURCES = Path(__file__).with_name("arabic_sources.json")
LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة"
IDS = {c: i + 1 for i, c in enumerate(" " + LETTERS)}
VOWELS = ["", "َ", "ُ", "ِ", "ْ", "ً", "ٌ", "ٍ"]
LABELS = VOWELS + ["ّ" + d for d in VOWELS if d != "ْ"]
WORD = re.compile("[" + LETTERS + "ً-ْٰ]+")
LETTER = re.compile("([" + LETTERS + "])([ً-ْٰ]*)")
BASE = "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/"
WINDOW = 128


def words(text):
    for w in WORD.findall(text.replace("ٱ", "ا")):
        chars = LETTER.findall(w)
        if not chars:
            continue
        def mark(d):
            v = d.replace("ّ", "").replace("ٰ", "")
            d = ("ّ" if "ّ" in d else "") + v
            return LABELS.index(d) if d in LABELS else -100
        yield "".join(c for c, _ in chars), [mark(d) for _, d in chars]


def keys(row):
    plain = " ".join(w for w, _ in row).translate(str.maketrans("أآإى", "اااي"))
    seq = plain.split()
    return {plain} | {" ".join(seq[i:i+8]) for i in range(len(seq)-7)}


EXTENSION = SOURCES.with_name("arabic_extension.json")


def prepare(folder, expanded=False):
    folder.mkdir(exist_ok=True, parents=True)
    records = json.loads(SOURCES.read_text())
    if expanded:
        extra = json.loads(EXTENSION.read_text())
        if records.keys() & extra.keys() or any(v["role"] not in ("train", "control") for v in extra.values()):
            raise ValueError("unexpected extension sources")
        records.update(extra)
    splits, excluded, counts = {}, set(), {}
    for role in ("test", "control", "dev", "train"):
        taken = set()
        for name, info in records.items():
            if info["role"] != role:
                continue
            if info["licence"] != "CC-BY-4.0":
                raise ValueError("unapproved source")
            path = folder / name
            if not path.exists():
                r = requests.get(BASE + info["pin"] + "/" + info["file"], timeout=90)
                r.raise_for_status()
                if hashlib.sha256(r.content).hexdigest() != info["hash"]:
                    raise ValueError(name)
                path.write_bytes(r.content)
            if hashlib.sha256(path.read_bytes()).hexdigest() != info["hash"]:
                raise ValueError(name)
            rows, seen = [], set()
            stats = Counter()
            for ref, text in csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"))):
                row = list(words(text))
                if not row:
                    continue
                grams = keys(row)
                key = " ".join(w for w, _ in row)
                if key in seen or key in taken or (role in ("train", "dev") and grams & excluded):
                    stats["excluded"] += 1
                    continue
                if role == "train" and sum(any(x > 0 for x in d) for w, d in row) < 0.85 * len(row):
                    stats["sparse"] += 1
                    continue
                seen.add(key)
                rows.append(row)
                stats["words"] += len(row)
                stats["rows"] += 1
            if not rows:
                raise ValueError("empty source " + name)
            taken.update(seen)
            counts[name] = dict(stats, role=role)
            splits[name] = (role, rows)
            print(name, counts[name], flush=True)
        for group, rows in splits.values():
            if group == role:
                for row in rows:
                    excluded.update(keys(row))
    return splits, counts


def windows(groups):
    """Split at word boundaries. Unmarked words supply context only."""
    for row in groups:
        x, y, final = [], [], []
        for word, labels in row:
            if len(word) > WINDOW:
                raise ValueError("word exceeds window")
            if x and len(x)+1+len(word) > WINDOW:
                yield x, y, final
                x, y, final = [], [], []
            if x:
                x.append(IDS[" "])
                y.append(-100)
                final.append(False)
            x.extend(IDS[c] for c in word)
            y.extend(labels if any(d > 0 for d in labels) else [-100]*len(word))
            final.extend([False]*(len(word)-1) + [True])
        if x:
            yield x, y, final


def tensors(rows, device):
    data = [v for v in windows(rows) if max(v[1]) > 0]
    return [torch.tensor([a + [pad]*(WINDOW-len(a)) for a in values], device=device)
            for values, pad in zip(zip(*data), [0, -100, False], strict=True)]


def write(model, target, weights, dtype):
    w = convert.Writer(str(target), dtype)
    w.header(name="Crisp Arabic prose pilot", author="CrispStrobe", licence="CC-BY-4.0",
             url="https://github.com/CrispStrobe/CrispEmbed", language="ar", source=weights,
             **{"rnn.kind": "lstm", "rnn.layers": 2, "rnn.merge": "sum"},
             window=WINDOW, overlap=64, unknown_id=0)
    w.characters(IDS | {"ٱ": IDS["ا"]}, set(range(0x64b, 0x653)) | {0x670, 0x640})
    w.heads([("marks", LABELS, LETTERS + "ٱ")])
    write_tensors(w, model, ["marks"])


def train(splits, out, epochs, width):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(291226)
    torch.set_num_threads(2)
    train_x, train_y, train_end = tensors([row for role, rows in splits.values()
                                          if role == "train" for row in rows], device)
    dx, dy, end = tensors([row for role, rows in splits.values()
                           if role == "dev" for row in rows], device)
    model = Tagger(len(IDS)+1, width, [len(LABELS)], 0.18).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    best, history = -1, []
    weights = out / "arabic.pt"
    for epoch in range(epochs):
        model.train()
        for i in torch.randperm(len(train_x), device=device).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[i])[0]
            y = train_y[i]
            raw = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            # Account separately for the less frequent word-final decisions.
            loss = (raw * (1 + 0.5 * train_end[i])).sum() / (y >= 0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x)[0].argmax(-1) for x in dx.split(128)])
            hits = int((pred == dy).sum())
            history.append(dict(epoch=epoch+1, hits=hits, total=int((dy >= 0).sum()),
                                final_hits=int(((pred == dy) & end).sum()),
                                final_total=int(((dy >= 0) & end).sum())))
            print(history[-1], flush=True)
            if hits > best:
                best = hits
                torch.save(model.state_dict(), weights)
    model.cpu().load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for kind in ("f32", "f16", "q8_0"):
        write(model, out / f"arabic-{kind}.gguf", weights, kind)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    groups, counts = prepare(args.folder, args.expanded)
    result = dict(counts=counts, source_manifest=hashlib.sha256(SOURCES.read_bytes()).hexdigest(),
                  width=args.width, history=train(groups, args.out, args.epochs, args.width))
    if args.expanded:
        result["extension"] = hashlib.sha256(EXTENSION.read_bytes()).hexdigest()
    (args.out/"train.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
