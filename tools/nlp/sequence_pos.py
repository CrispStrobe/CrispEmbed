"""Fit compact POS biases and adjacent-tag scores over frozen Q8 emissions."""

import argparse
import json
from pathlib import Path
import subprocess

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from eval_v3 import predict, score
from paired_pos import compare
from prepare_ud import MANIFEST, POS
from report_refinement import V3, check, digest, read
from train_pos import SPECIAL, batches
from train_split import load
from transfer_pos import SOURCES, inputs, overlaps

ROOT = V3.parents[3]
PANELS = {"ar": ("padt", "ar_pud"), "grc": ("perseus", "grc_proiel")}
BASE_SCORES = {"padt": (22310, 23537), "perseus": (18309, 20924)}
STRENGTHS = (0.0, 0.25, 0.5, 1.0, 2.0)
STEPS = 256
BATCH = 4096
SEED = 281226


def source_rows(path, expand, tags):
    data = {"train": [], "dev": []}
    index = {name: i for i, name in enumerate(tags)}
    with path.open(encoding="utf-8") as source:
        for line in source:
            split, _, words, _, _, labels, *_ = json.loads(line)
            if split == "test":
                continue
            check(split in data and len(words) == len(labels) and words, "invalid source row")
            parts, reps = expand(words) if expand else (words, list(range(len(words))))
            check(len(reps) == len(words), "surface projection is misaligned")
            if len(parts) <= 512 and max(map(len, parts)) <= 512:
                data[split].append((parts, reps, np.array([index.get(t, -1) for t in labels])))
    for rows in data.values():
        check(bool(rows), "empty fit or development split")
        rows.sort(key=lambda row: -len(row[0]))
    return data


@torch.inference_mode()
def emit(model, vocab, rows, device):
    output = []
    features = [(parts, [None] * len(parts)) for parts, _, _ in rows]
    size = 48
    for start, (x, _) in enumerate(batches(features, vocab, device, size)):
        scores = model(*x).cpu().numpy()
        chunk = rows[start * size : (start + 1) * size]
        for logits, (_, reps, labels) in zip(scores, chunk, strict=True):
            output.append((logits[reps, len(SPECIAL):], labels))
    check(len(output) == len(rows), "incomplete emission cache")
    return output


def observations(train):
    scores, labels = map(np.concatenate, zip(*train, strict=True))
    observed = labels >= 0
    links = []
    position = 0
    for _, row in train:
        valid = np.flatnonzero((row[:-1] >= 0) & (row[1:] >= 0))
        links.append(position + valid)
        position += len(row)
    link = np.concatenate(links)
    check(link.size > 0 and bool(observed.any()), "missing supervised decisions")
    return scores, labels, np.flatnonzero(observed), link


def fitted(train, device):
    scores, labels, tokens, links = observations(train)
    logits = torch.tensor(scores, device=device)
    target = torch.tensor(labels, device=device)
    width = scores.shape[1]

    def optimize(active, shape, objective, seed):
        idx = torch.tensor(active, device=device)
        rng = torch.Generator(device=device).manual_seed(seed)
        delta = torch.zeros(shape, device=device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.025)
        for _ in range(STEPS):
            sample = idx[torch.randint(len(idx), (BATCH,), device=device, generator=rng)]
            opt.zero_grad()
            loss = objective(delta, sample) + 0.02 * delta.square().mean()
            loss.backward()
            opt.step()
        return delta.detach()

    bias = optimize(tokens, (width,), lambda d, i: F.cross_entropy(logits[i] + d, target[i]), SEED)
    bias -= bias.mean()

    def centered(delta):
        return delta - delta.mean(0) - delta.mean(1, keepdim=True) + delta.mean()

    def pair_loss(delta, i):
        left = logits[i] + bias
        right = logits[i + 1] + bias
        joint = left.unsqueeze(2) + right.unsqueeze(1) + centered(delta)
        return F.cross_entropy(joint.flatten(1), width * target[i] + target[i + 1])

    transition = centered(optimize(links, (width, width), pair_loss, SEED + 1))
    return bias.cpu().numpy(), transition.cpu().numpy(), {"tokens": len(tokens), "pairs": len(links)}


def decode(scores, bias, transition, bias_scale, transition_scale):
    scores = scores + bias_scale * bias
    if not transition_scale:
        return scores.argmax(axis=1)
    edges = transition_scale * transition
    value = scores[0]
    parents = []
    ids = np.arange(len(value))
    for logits in scores[1:]:
        options = value[:, None] + edges
        previous = options.argmax(axis=0)
        parents.append(previous)
        value = logits + options[previous, ids]
    path = [int(value.argmax())]
    for previous in reversed(parents):
        path.append(int(previous[path[-1]]))
    return np.array(path[::-1])


def choose(dev, bias, transition):
    def measure(b, t):
        correct = sum(np.count_nonzero(decode(s, bias, transition, b, t) == y) for s, y in dev)
        return {"bias": b, "transition": t, "correct": int(correct)}

    controls = [measure(b, 0.0) for b in STRENGTHS]
    chosen = max(controls, key=lambda x: x["correct"])
    sequences = [measure(chosen["bias"], t) for t in STRENGTHS]
    return controls, sequences, chosen, max(sequences, key=lambda x: x["correct"])


def native_logits(binary, model, lang, payload, expected, width):
    result = subprocess.run(
        [binary, model, lang, "--logits"], input=payload, stdout=subprocess.PIPE, check=True
    )
    output = []
    for line, count in zip(result.stdout.splitlines(), expected, strict=True):
        values = np.fromstring(line, sep=" ", dtype=np.float64)
        check(values.size == count * width and np.isfinite(values).all(), "invalid native emissions")
        output.append(values.reshape(count, width)[:, len(SPECIAL):])
    return output


def benchmarks(lang, binary, model, source, tags, bias, transition, control, sequence, folder):
    report = {}
    manifest = {**read(MANIFEST), **read(SOURCES)}
    for name in PANELS[lang]:
        spec = manifest[name]
        sentences, _ = inputs({"splits": {"test": spec["splits"]["test"]}}, folder)
        gold = [[tag if tag in POS else None for tag in row.tags] for row in sentences]
        payload = "".join(" ".join(row.forms) + "\n" for row in sentences).encode()
        before, _ = predict(binary, model, lang, payload, gold)
        raw = native_logits(binary, model, lang, payload, list(map(len, gold)), len(tags) + len(SPECIAL))
        check([[tags[i] for i in row.argmax(axis=1)] for row in raw] == before, "native label order mismatch")
        if name in BASE_SCORES:
            baseline = score(gold, before)
            check(
                (baseline["pos_correct"], baseline["pos_tokens"]) == BASE_SCORES[name],
                f"{name}: published control did not reproduce",
            )
        with source.open(encoding="utf-8") as lines:
            matches = overlaps((row.forms for row in sentences), lines)
        clean = sorted(set(range(len(gold))) - (matches["sentence"] | matches["phrase"]))
        variants = {}
        for arm, choice in (("bias", control), ("sequence", sequence)):
            after = [
                [tags[i] for i in decode(row, bias, transition, choice["bias"], choice["transition"])]
                for row in raw
            ]
            variants[arm] = {
                "all": compare(gold, before, after),
                "screened": compare(*[[row[i] for i in clean] for row in (gold, before, after)]),
                "per_tag": score(gold, after)["per_tag"],
            }
            print(lang, name, arm, variants[arm]["all"]["delta_points"], flush=True)
        report[name] = {
            "test": spec["splits"]["test"],
            "overlap": {kind: len(rows) for kind, rows in matches.items()},
            "variants": variants,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=PANELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    lang = args.language
    model_path = Path(f"baseline/{lang}.gguf")
    source = Path(f"{lang}.soft.jsonl")
    artifact = read(ROOT / "examples/wasm-nlp/models.json")[lang]
    receipt = read(V3.parent / "distilled/distillation.json")[lang]
    check(digest(model_path) == artifact["sha256"], "unexpected baseline model")
    check(digest(source) == receipt["input"], "unexpected permitted labels")
    splitter = None
    if lang == "ar":
        splitter = Path("ar.split.pt")
        check(digest(splitter) == receipt["splitter"], "unexpected splitter")
    reader = gguf.GGUFReader(model_path)
    vocab, model = model_from_gguf(reader)
    check(vocab["upos"][:len(SPECIAL)] == SPECIAL, "unexpected classifier vocabulary")
    tags = vocab["upos"][len(SPECIAL):]
    parts = source_rows(source, load(splitter) if splitter else None, tags)
    model = model.to(args.device).eval()
    train = emit(model, vocab, parts["train"], args.device)
    dev = emit(model, vocab, parts["dev"], args.device)
    print(f"{lang} cached {len(train)} training and {len(dev)} development sentences", flush=True)
    bias, transition, counts = fitted(train, args.device)
    controls, sequences, control, sequence = choose(dev, bias, transition)
    result = {
        "language": lang,
        "baseline_sha256": artifact["sha256"],
        "train_sha256": receipt["input"],
        "splitter_sha256": receipt["splitter"] if splitter else None,
        "steps": STEPS,
        "seed": SEED,
        "train_sentences": len(train),
        "train_observations": counts,
        "dev_sentences": len(dev),
        "dev_tokens": int(sum(np.count_nonzero(y >= 0) for _, y in dev)),
        "control_grid": controls,
        "sequence_grid": sequences,
        "selected_control": control,
        "selected_sequence": sequence,
        "tags": tags,
        "bias": bias.tolist(),
        "transition": transition.tolist(),
    }
    # The settings and parameters are written before reading any external labels.
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    result["benchmarks"] = benchmarks(
        lang, Path("build/eval-crisp-ar"), model_path, source, tags, bias, transition,
        control, sequence, Path("data"),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
