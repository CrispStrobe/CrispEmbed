"""Offline cross-lemma Georges experiment. Never serves OCR text."""

import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
from georges import clean, compatible_ids, inventory, load
from georges_dependencies import annotated, held_out
from latin_wsd import encode, normalize

E5 = {
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
}


def multilingual(root, contexts):
    import torch
    from transformers import BertConfig, BertModel
    from tokenizers import Tokenizer
    from safetensors.torch import load_file

    for name, digest in E5.items():
        with (root / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected E5 file {name}")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=128)
    model = BertModel(BertConfig.from_json_file(str(root / "config.json")))
    model.load_state_dict(
        {
            k: v
            for k, v in load_file(str(root / "model.safetensors")).items()
            if not k.endswith("position_ids")
        }
    )
    model.eval()
    items = sorted(
        (
            (i, tokenizer.encode("query: " + " ".join(clean(ctx))).ids)
            for i, ctx in enumerate(contexts)
        ),
        key=lambda t: len(t[1]),
    )
    vectors = np.empty((len(items), 384), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            width = len(batch[-1][1])
            tokens = torch.tensor([ids + [1] * (width - len(ids)) for _, ids in batch])
            mask = tokens.ne(1)
            raw = model(tokens, attention_mask=mask).last_hidden_state
            pooled = (raw * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors[[i for i, _ in batch]] = torch.nn.functional.normalize(
                pooled
            ).numpy()
    return vectors


def passages(directory, rows):
    def lines(name):
        return Path(__file__).with_name(f"georges_{name}.tsv").read_text().splitlines()

    data = list(annotated(directory, rows, lines("dependencies")))
    return held_out(data, lines("proiel"))


def inputs(root, directory, extended):
    rows, latin = load(extended)
    reviewed, reference = load(root / "georges.npz")
    cases = passages(directory, reviewed)
    contexts = [r["ctx"] for r in rows + reviewed] + [c[2][0] for c in cases]
    return rows, latin, reviewed, reference, cases, contexts


def features(rows, ids, ctx, expected, latin, e5, query, multilingual_query):
    # Same compatible inventory for every ranker, including both baselines.
    word = normalize(ctx[1])
    groups = defaultdict(list)
    for i in compatible_ids(rows, ids, ctx[1]):
        groups[rows[i]["id"]].append(i)
    if len(groups) < 2 or expected not in groups:
        return None
    matrix = []
    for indices in groups.values():
        a = latin[indices] @ query
        b = e5[indices] @ multilingual_query
        forms = [normalize(rows[i]["ctx"][1]) for i in indices]
        matrix.append(
            [
                np.log(len(indices)),
                a.mean(),
                a.max(),
                b.mean(),
                b.max(),
                np.mean([w == word for w in forms]),
                np.mean([w[-2:] == word[-2:] for w in forms]),
            ]
        )
    return np.array(matrix), list(groups).index(expected)


def partition(lemma):
    return int(hashlib.sha256(normalize(lemma).encode()).hexdigest(), 16) % 5


def episodes(rows, latin, e5, blocked, excluded):
    owners = defaultdict(set)
    for r in rows:
        owners[r["group"]].add(partition(r["lemma"]))
    for (lemma, _), ids in inventory(rows).items():
        if normalize(lemma) in blocked:
            continue
        ids = [
            i
            for i in ids
            if not rows[i]["reviewed"]
            and rows[i]["group"] not in excluded
            and len(owners[rows[i]["group"]]) == 1
        ]
        for i in ids:
            row = rows[i]
            pool = [j for j in ids if rows[j]["group"] != row["group"]]
            case = features(
                rows, pool, row["ctx"], row["id"], latin, e5, latin[i], e5[i]
            )
            if case is not None:
                yield lemma, case


def fit(cases):
    # Regularized pairwise logistic regression. Each query has equal weight.
    pairs = []
    weights = []
    for x, y in cases:
        pairs.extend(x[y] - np.delete(x, y, axis=0))
        weights.extend([1 / (len(x) - 1)] * (len(x) - 1))
    w = np.array(weights) / len(cases)
    delta = np.array(pairs)
    scale = np.sqrt(w @ (delta**2)).clip(min=1e-6)
    delta /= scale
    beta = np.zeros(delta.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(np.clip(delta @ beta, -50, 50)))
        gradient = 0.01 * beta - delta.T @ (p * w)
        curvature = (delta.T * (w * p * (1 - p))) @ delta + 0.01 * np.eye(len(beta))
        step = np.linalg.solve(curvature, gradient)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return beta / scale


def probabilities(x, coeff):
    score = x @ coeff
    exp = np.exp(score - score.max())
    return exp / exp.sum()


def calibrate(cases, coeff):
    # Single scalar fit on separate lemmas by multiclass log loss.
    def loss(t):
        return sum(
            -np.log(max(probabilities(x, coeff / t)[y], 1e-15)) for x, y in cases
        )

    return float(min(np.geomspace(0.125, 8, 61), key=loss))


def metrics(cases, coeff):
    correct = accepted = wrong = 0
    brier = 0.0
    for x, y in cases:
        p = probabilities(x, coeff)
        best = int(p.argmax())
        correct += int(best == y)
        if p[best] >= 0.8:
            accepted += 1
            wrong += int(best != y)
        brier += float(p @ p - 2 * p[y] + 1)
    return dict(
        total=len(cases),
        first=correct,
        accepted=accepted,
        errors=wrong,
        brier=round(brier / len(cases), 4),
    )


def report(cases, coeff, temp):
    return dict(
        frequency=sum(int(x[:, 0].argmax() == y) for x, y in cases),
        latin_mean=sum(int(x[:, 1].argmax() == y) for x, y in cases),
        e5_mean=sum(int(x[:, 3].argmax() == y) for x, y in cases),
        raw=metrics(cases, coeff),
        calibrated=metrics(cases, coeff / temp),
    )


def run(root, directory, extended, model, cache=None):
    rows, latin, reviewed, reference, cases, contexts = inputs(
        root, directory, extended
    )
    signature = hashlib.sha256(json.dumps(contexts).encode()).hexdigest()
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"]) != signature:
                raise ValueError("Cache does not match contexts")
            vectors = data["vectors"]
    else:
        vectors = multilingual(model, contexts)
        if cache:
            np.savez(cache, vectors=vectors, signature=signature)
    if vectors.shape != (len(contexts), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid E5 vectors")
    blocked = {normalize(r["lemma"]) for r in rows + reviewed if r["reviewed"]}
    excluded = {r["group"] for r in reviewed}
    excluded.update(normalize(" ".join(clean(c[2][0]))) for c in cases)
    events = list(episodes(rows, latin, vectors, blocked, excluded))
    splits = [
        [case for key, case in events if partition(key) in folds]
        for folds in ((0, 1, 2), (3,), (4,))
    ]
    train, calibration, test = splits
    coeff = fit(train)
    temp = calibrate(calibration, coeff)
    examples = []
    for (_, _, views, label, ids), query, eq in zip(
        cases,
        encode(root, [clean(c[2][0]) for c in cases]),
        vectors[len(rows) + len(reviewed) :],
        strict=True,
    ):
        case = features(
            reviewed, ids, views[0], label, reference, vectors[len(rows) :], query, eq
        )
        if case is None:
            raise ValueError("Passage lost a target or competitor")
        examples.append(case)

    def without_e5(cases):
        return [(x[:, [0, 1, 2, 5, 6]], y) for x, y in cases]

    smaller = fit(without_e5(train))
    reduced_temp = calibrate(without_e5(calibration), smaller)
    return dict(
        no_e5=dict(
            ocr=metrics(without_e5(test), smaller / reduced_temp),
            passages=metrics(without_e5(examples), smaller / reduced_temp),
        ),
        ocr_lemmas=len({key for key, _ in events}),
        fit=len(train),
        calibration=len(calibration),
        temperature=round(temp, 5),
        coefficients=coeff.round(5).tolist(),
        ocr=report(test, coeff, temp),
        passages=report(examples, coeff, temp),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "directory", "extended", "model", "--cache"):
        parser.add_argument(name, type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
