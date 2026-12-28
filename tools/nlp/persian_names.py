"""Fit one POS classifier row with screened Persian named-entity annotations."""

from collections import Counter
import json
from pathlib import Path
import shutil

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from distill_pos import read_rows
from eval_spans import dataset
from persian_source import arabic
from prepare_ud import MANIFEST, read_pinned
from report_refinement import V3, check, digest, read
from train_pos import Model, SPECIAL, batches
from train_split import load
from transfer_pos import SOURCES, inputs, keys

PINS = {
    "train": "9a5f7cf628791375fce6934af48d71704cf3391e31e247760ec9b2657a7d4261",
    "dev": "506f319c606b463b557673f9afa98851489c00027ffc5fd1c12bf2d065d0d29e",
}
CLASSES = {"Artist", "Athlete", "Cleric", "Politician", "Scientist", "SportsManager",
           "OtherPER", "HumanSettlement"}
ARMS = {"control": 0.0, "names": 0.025}


def model_from_gguf(reader):
    vocab = {key: reader.get_field("pos." + key).contents() for key in ("word", "char", "upos")}
    model = Model(vocab)
    state = model.state_dict()
    raw = {t.name.removeprefix("pos."): torch.from_numpy(
        gguf.quants.dequantize(t.data, t.tensor_type).copy())
        for t in reader.tensors if t.name.startswith("pos.")}
    for name in ("word", "char", "trans"):
        state[name + ".weight"] = raw[name + ".weight"]
    state["attn.weight"] = raw["attn"].unsqueeze(0)
    for name in ("upos_hid", "upos_clf"):
        for suffix in ("weight", "bias"):
            state[name + "." + suffix] = raw[name + "." + suffix]
    for layer in range(2):
        for name in ("gate", "highway"):
            for suffix in ("weight", "bias"):
                state[f"{name}.{layer}.{suffix}"] = raw[f"{name}{layer}.{suffix}"]

    def cell(source, dest, reverse=""):
        ih, hh = (dest + f"weight_{side}_l0" + reverse for side in ("ih", "hh"))
        ni, nh = state[ih].size(1), state[hh].size(1)
        w = raw[source + ".weight"]
        state[ih], state[hh] = w[:, :ni], w[:, ni:ni + nh]
        state[dest + "bias_ih_l0" + reverse] = raw[source + ".bias"]
        state[dest + "bias_hh_l0" + reverse].zero_()
        check(not raw[source + ".h"].any() and not raw[source + ".c"].any(), "nonzero initial state")

    cell("chars", "chars.")
    for layer in range(2):
        cell(f"l{layer}_0", f"layers.{layer}.")
        cell(f"l{layer}_1", f"layers.{layer}.", "_reverse")
    model.load_state_dict(state)
    return vocab, model


def conll(path):
    words, tags = [], []
    with path.open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line.startswith("#"):
                continue
            if line:
                word, *_, tag = line.split()
                check(tag == "O" or tag.startswith(("B-", "I-")), "invalid entity tag")
                if tag.startswith("I-"):
                    check(tags and tags[-1][2:] == tag[2:] and tags[-1] != "O", "invalid BIO sequence")
                words.append(word)
                tags.append(tag)
            elif words:
                yield words, tags
                words, tags = [], []
    if words:
        yield words, tags


def positive_tags(words, tags):
    return [
        "PROPN" if tag.startswith("B-") and tag[2:] in CLASSES
        and (i+1 == len(tags) or not tags[i+1].startswith("I-"))
        and any(ch.isalpha() for ch in word)
        and all((ch.isalpha() and arabic(ch)) or ch in "\u200c\u200d" for ch in word)
        else None
        for i, (word, tag) in enumerate(zip(words, tags, strict=True))
    ]


def named_rows(expand, source):
    datasets = {}
    for part, digest_expected in PINS.items():
        path = Path(f"fa_{part}.conll")
        check(digest(path) == digest_expected, "unexpected MultiCoNER version")
        datasets[part] = list(conll(path))
    wanted = {k for group in datasets.values() for words, _ in group for k in keys(words)}
    blocked = set()

    def screen(words):
        blocked.update(k for k in keys(words) if k in wanted)

    for words, _ in datasets["dev"]:
        screen(words)
    with source.open(encoding="utf-8") as lines:
        for line in lines:
            screen(json.loads(line)[2])
    main = read_pinned(Path("data"), read(MANIFEST)["perdt"]["splits"]["test"])[".conllu"]
    panels = (dataset(main)[0], inputs(read(SOURCES)["fa_seraji"], Path("data"))[0])
    for panel in panels:
        for row in panel:
            screen(row.forms)

    output, counts = [], Counter()
    for words, tags in datasets["train"]:
        counts["train_rows"] += 1
        positives = positive_tags(words, tags)
        if not any(positives) or not 1 <= len(words) <= 128:
            continue
        fingerprint = set(keys(words))
        if not fingerprint.isdisjoint(blocked):
            counts["overlap_removed"] += 1
            continue
        parts, reps = expand(words)
        if len(parts) > 512 or max(map(len, parts)) > 64:
            counts["too_long"] += 1
            continue
        mapped = [None] * len(parts)
        for rep, tag in zip(reps, positives, strict=True):
            mapped[rep] = tag
        output.append((parts, mapped))
        counts["used_rows"] += 1
        counts["positive_labels"] += sum(tag is not None for tag in mapped)
        blocked.update(fingerprint)
    return output, counts


@torch.no_grad()
def cache(model, rows, vocab, noun):
    hidden = []
    features, logits, targets = [], [], []
    rows.sort(key=lambda row: -len(row[0]))
    with model.upos_clf.register_forward_pre_hook(lambda module, x: hidden.append(x[0])):
        for x, y in batches(rows, vocab, "cuda"):
            observed = y >= len(SPECIAL)
            values = model(*x)[observed][:, len(SPECIAL):]
            features.append(hidden.pop()[observed])
            logits.append(values)
            targets.append(y[observed] == noun)
    return tuple(map(torch.cat, (features, logits, targets)))


def fit(train, names, column, strength):
    def margins(data):
        x, logits, targets = data
        others = torch.cat((logits[:, :column], logits[:, column+1:]), dim=1)
        return x, logits[:, column]-others.logsumexp(1), targets.float()

    x, previous, targets = margins(train)
    nx, named_previous, named_targets = margins(names)
    layer = torch.nn.Linear(x.size(1), 1, device=x.device)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.005)
    for _ in range(140):
        opt.zero_grad(set_to_none=True)
        delta = layer(x).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(previous + delta, targets)
        loss += 0.05 * delta.square().mean() + 0.01 * layer.weight.square().sum()
        if strength:
            loss += strength * F.binary_cross_entropy_with_logits(
                named_previous + layer(nx).squeeze(1), named_targets)
        loss.backward()
        opt.step()
    return layer.cpu().state_dict()


def patch(released, model, noun, delta, name):
    folder = Path(name)
    folder.mkdir()
    with torch.no_grad():
        layer = model.upos_clf
        original = layer.state_dict()
        new_weight = original["weight"][noun].cpu() + delta["weight"][0]
        new_bias = original["bias"][noun].cpu() + delta["bias"][0]
    checkpoint = folder / "row.pt"
    torch.save(dict(parent=digest(released), row=noun, weight=new_weight, bias=new_bias), checkpoint)
    path = folder / "fa-q8.gguf"
    shutil.copyfile(released, path)
    reader = gguf.GGUFReader(path, "r+")
    tensors = {t.name: t for t in reader.tensors}
    weight, bias = tensors["pos.upos_clf.weight"], tensors["pos.upos_clf.bias"]
    check(weight.tensor_type == gguf.GGMLQuantizationType.Q8_0 and
          bias.tensor_type == gguf.GGMLQuantizationType.F32, "unexpected Persian classifier precision")
    weight.data[noun] = gguf.quants.quantize(new_weight.numpy()[None, :], weight.tensor_type)[0]
    bias.data[noun] = new_bias.item()
    field = reader.get_field("pos.sha256")
    field.parts[field.data[0]][:] = np.frombuffer(digest(checkpoint).encode("ascii"), dtype=np.uint8)
    reader.data.flush()
    return path


def main():
    torch.set_num_threads(1)
    released, source, split = Path("baseline/fa.gguf"), Path("fa.soft.jsonl"), Path("fa.split.pt")
    manifest = read(V3.parents[3] / "examples/wasm-nlp/models.json")["fa"]
    pins = read(V3.parent / "distilled/distillation.json")["fa"]
    check(digest(released) == manifest["sha256"] and digest(source) == pins["input"]
          and digest(split) == pins["splitter"], "unexpected Persian release or training input")
    vocab, model = model_from_gguf(gguf.GGUFReader(released))
    model.cuda().eval()
    noun = vocab["upos"].index("PROPN")
    expand = load(split)
    rows, dev = read_rows(source, expand)
    extra, counts = named_rows(expand, source)
    print(dict(counts), flush=True)
    train, names, val = [cache(model, group, vocab, noun) for group in (rows, extra, dev)]
    column = noun - len(SPECIAL)
    report = dict(released=digest(released), source=digest(source), splitter=digest(split),
                  pins=PINS, counts=counts, labels=sorted(CLASSES), candidates={})
    for name, strength in ARMS.items():
        delta = fit(train, names, column, strength)
        path = patch(released, model, noun, delta, name)
        x, logits, _ = val
        with torch.no_grad():
            new = logits.clone()
            new[:, column] += F.linear(x, delta["weight"].cuda(), delta["bias"].cuda())[:, 0]
            changed = int((new.argmax(1) != logits.argmax(1)).sum())
        report["candidates"][name] = dict(weight=strength, model=digest(path),
                                          dev_changed=changed, dev_tokens=len(new))
        print(name, changed, len(new), flush=True)
    Path("names-training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
