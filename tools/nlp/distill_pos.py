"""Fit compact sentence taggers from training-only teacher distributions."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_packed_sequence, PackedSequence

from export_v3 import PACKS
from refine_pos import component_row, digest, projected
from train_pos import SPECIAL, Model, batches, lower
from train_split import load


def read_rows(path, expand):
    train, dev = [], []
    for line in path.read_text().splitlines():
        split, _, forms, groups, indices, tags, *extra = json.loads(line)
        if split == "test":
            continue
        if split == "dev":
            dev.append(projected(forms, tags, expand))
            continue
        if split != "train":
            raise ValueError("unexpected partition")
        if expand:
            (labels,) = extra
            row = component_row(groups, indices, tags, labels)
        else:
            if extra or groups != [[x] for x in forms] or any(indices):
                raise ValueError("expected identity expansion")
            row = (forms, tags)
        if not len(row[0]) == len(row[1]) or not row[0]:
            raise ValueError("empty or unaligned training row")
        if len(row[0]) <= 512 and max(map(len, row[0])) <= 512:
            train.append(row)
    for rows in train, dev:
        if not rows:
            raise ValueError("empty partition")
        rows.sort(key=lambda r: -len(r[0]))
    return train, dev


def unpack(tensor, lengths, order):
    """Undo packed time-major layout, then undo the loader's tie ordering."""
    lengths = torch.as_tensor(lengths, device="cpu")
    sizes = (lengths[:, None] > torch.arange(lengths.max())).sum(0)
    if sizes.sum() != len(tensor) or sorted(order) != list(range(len(lengths))):
        raise ValueError("teacher batch misaligned")
    padded, _ = pad_packed_sequence(PackedSequence(tensor, sizes), batch_first=True)
    return padded[torch.argsort(torch.tensor(order))]


@torch.no_grad()
def targets(lang, rows, tags, batch_size, report):
    import stanza
    from stanza.models.pos.data import Dataset
    from stanza.models.common.doc import Document

    if not stanza.__version__.startswith("1.11."):
        raise ValueError("use Stanza 1.11")
    package = PACKS[lang]
    processors = dict(
        tokenize="combined_nocharlm" if lang == "he" else package,
        pos=package + "_nocharlm",
    )
    pipe = stanza.Pipeline(
        lang,
        package=None,
        processors=processors,
        tokenize_pretokenized=True,
        download_method=None,
        verbose=False,
    )
    pos = pipe.processors["pos"]
    vocab = pos.vocab["upos"]
    columns = [vocab.id2unit(i) for i in range(len(vocab))]
    report["teacher"] = dict(
        version=stanza.__version__,
        processors=processors,
        model=digest(Path(pos.config["model_path"])),
        vectors=digest(Path(pos.config["pretrain_path"])),
    )
    stored = []

    def capture(_, inputs, logits):
        stored.append((inputs[0].detach(), logits.detach()))

    result = []
    with pos.trainer.model.upos_clf.register_forward_hook(capture):
        for offset in range(0, len(rows), batch_size * 16):
            chunk = rows[offset : offset + batch_size * 16]
            doc = Document([[{"text": w} for w in words] for words, _ in chunk])
            ds = Dataset(
                doc, pos.config, pos.pretrain, vocab=pos.vocab, evaluation=True
            )
            for batch in ds.to_loader(batch_size=batch_size, shuffle=False):
                stored.clear()
                predictions = pos.trainer.predict(batch)
                ((features, logits),) = stored
                features = unpack(features, batch.lens, batch.orig_idx)
                logits = unpack(logits, batch.lens, batch.orig_idx)
                for i, pred in enumerate(predictions):
                    source = chunk[batch.idx[i]][0]
                    if list(batch.text[batch.orig_idx.index(i)]) != source:
                        raise ValueError("teacher words reordered")
                    got = logits[i, : len(source)].argmax(-1).tolist()
                    if [columns[j] for j in got] != [p[0] for p in pred]:
                        raise ValueError("teacher classes misaligned")
                aligned = logits.new_full((*logits.shape[:2], len(tags)), -10000)
                for i, tag in enumerate(tags):
                    if tag in columns and tag not in SPECIAL:
                        aligned[:, :, i] = logits[:, :, columns.index(tag)]
                result.append((aligned, F.normalize(features, dim=-1).half()))
    return result


@torch.no_grad()
def score(model, dev):
    model.eval()
    hits = total = 0
    for inputs, y in dev:
        hits += int((model(*inputs).argmax(-1) == y).sum())
        total += int((y != -100).sum())
    return hits, total


def train(args):
    lang = args.language
    torch.set_num_threads(1)
    path = Path(f"{lang}.soft.jsonl")
    receipt = json.loads(Path(str(path) + ".receipt.json").read_text())
    if receipt["language"] != lang or digest(path) != receipt["output_sha256"]:
        raise ValueError("invalid input receipt")
    split = Path(f"{lang}.split.pt") if lang in ("ar", "he", "fa") else None
    train, dev = read_rows(path, load(split) if split else None)
    baseline = Path(f"{lang}.best.pt" if lang in ("grc", "he") else f"{lang}.pos.pt")
    state = torch.load(baseline, map_location="cpu", weights_only=True)
    if state["lang"] != lang:
        raise ValueError("wrong baseline language")
    ref = Model(state["vocab"]).cuda()
    ref.load_state_dict(state["model"])
    old, total = score(ref, batches(dev, state["vocab"], "cuda"))
    if total != sum(t is not None for _, labels in dev for t in labels):
        raise ValueError("unknown development label")
    report = dict(
        language=lang,
        input=digest(path),
        parent=digest(baseline),
        splitter=digest(split) if split else None,
        seed=args.seed,
        baseline=old,
        total=total,
        train_tokens=sum(len(x) for x, _ in train),
        temperature=3,
        dev=[],
    )
    print("baseline", old, total, flush=True)
    words = Counter(lower(w) for x, _ in train for w in x)
    vocab = {
        "word": SPECIAL
        + [w for w, n in words.most_common() if n >= 2 and w not in SPECIAL],
        "char": SPECIAL + sorted({c for x, _ in train for w in x for c in w}),
        "upos": SPECIAL + sorted({t for _, y in train for t in y if t}),
    }
    # Keep the student inventory stable even for labels absent in this sample.
    vocab["upos"] = SPECIAL + sorted(
        set(vocab["upos"][4:] + state["vocab"]["upos"][4:])
    )
    samples = list(batches(train, vocab, "cuda"))
    if args.hard_only:
        report["temperature"] = None
        data = [(batch, None) for batch in samples]
    else:
        teacher = targets(lang, train, vocab["upos"], 48, report)
        data = list(zip(samples, teacher, strict=True))
    dev = list(batches(dev, vocab, "cuda"))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = Model(vocab).cuda()
    params = list(model.parameters())
    if not args.hard_only:
        bridge = nn.Linear(256, teacher[0][1].shape[-1]).cuda()
        params.extend(bridge.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.0002
    )
    activations = []

    def capture(_, inputs):
        activations.append(inputs[0])

    prefix = f"{lang}.hard" if args.hard_only else f"{lang}.soft"
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(data)
        with (
            nullcontext()
            if args.hard_only
            else model.upos_clf.register_forward_pre_hook(capture)
        ):
            for (inputs, y), supervision in data:
                optimizer.zero_grad(set_to_none=True)
                pred = model(*inputs)
                loss = F.cross_entropy(pred.transpose(1, 2), y)
                if supervision is not None:
                    logits, features = supervision
                    hidden = activations.pop()
                    mask = y != -100
                    # Preserve supplied targets on every teacher disagreement.
                    agree = mask & (logits.argmax(-1) == y)
                    temp = report["temperature"]
                    soft = -(
                        F.softmax(logits / temp, -1) * F.log_softmax(pred / temp, -1)
                    ).sum(-1)
                    distance = 1 - F.cosine_similarity(
                        bridge(hidden), features.float(), dim=-1
                    )
                    loss = (
                        loss
                        + ((soft * temp**2 + 2 * distance) * agree).sum() / mask.sum()
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
                optimizer.step()
        sched.step()
        correct, n = score(model, dev)
        if n != total:
            raise ValueError("development denominator changed")
        print(lang, epoch, correct, total, flush=True)
        report["dev"].append(correct)
        if correct > best:
            best = correct
            report["selected"] = epoch
            torch.save(
                dict(
                    lang=lang,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    vocab=vocab,
                    source=report["input"],
                    epoch=epoch,
                ),
                f"{prefix}.pt",
            )
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=PACKS)
    parser.add_argument("--seed", type=int, default=261226)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument(
        "--hard-only", action="store_true", help="omit both teacher objectives"
    )
    train(parser.parse_args())
