"""Measure contextual Hebrew POS adaptation with matched permissive replay."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import gguf
import numpy as np
import torch

from eval_v3 import compare as changes
from eval_v3 import predict, score
from hebrew_clitic_fit import examples, expansion, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_government_fit import government_partitions, knesset_dev
from hebrew_government_rerank import (
    AUDIT as RERANK_AUDIT,
    DOCS,
    GOVERNMENT,
    PROJECTION,
    RESERVATION,
    SEAL as RERANK_SEAL,
    save,
    seal_projection,
)
from hebrew_split_ceiling import BINARY, oracle_panels, payload
from paired_pos import compare
from report_refinement import V3, check, digest, read
from train_pos import Model, batch_stream

ARMS = ("head", "context")
SEED = 291229
EPOCHS, STEPS, BATCH = 6, 60, 16
HEAD_LR, CONTEXT_LR = 0.0007, 0.00012
SOURCES = {"modern": 0.50, "government": 0.32, "historical": 0.18}
PARENT = Path("he.soft.pt")
SPLITTER = Path("he.split.pt")
SYNTAX = Path("he_v2_md-f32.gguf")
SYNTAX_SHA = "843fd2b5c6abb8a03382ffb1591cb678826d2fc12fef52d983cc9f51e183368a"
AUDIT = Path("he.government-context-test.jsonl")
SEAL = Path("he.government-context-seal.json")


def seal():
    receipt = seal_projection(
        (GOVERNMENT, RESERVATION, PROJECTION, Path("he.government-context.jsonl")),
        ("reservation_sources", "reranker_audit_sources", "context_audit_sources"),
        AUDIT,
        40,
    )
    save(SEAL, receipt)
    print("sealed context audit", receipt, flush=True)


def training_loss(model, batch):
    features, word, parts = batch
    logits = model(*features)[:, :, 4:]
    labels = torch.where(word >= 4, word, parts)
    targets = torch.where(labels >= 4, labels - 4, -100)
    weights = torch.where(word >= 4, 1.0, 0.35) * (labels >= 4)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), reduction="none"
    )
    return (loss.reshape(labels.shape) * weights).sum() / weights.sum().clamp_min(1)


def fit(arm, initial, vocab, training, dev, provenance, device):
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = deepcopy(initial).requires_grad_(False)
    model.upos_clf.requires_grad_(True)
    groups = [dict(params=list(model.upos_clf.parameters()), lr=HEAD_LR)]
    context = []
    if arm == "context":
        for block in (
            model.layers[-1],
            model.gate[-1],
            model.highway[-1],
            model.upos_hid,
        ):
            context.extend(block.requires_grad_(True).parameters())
        groups.append(dict(params=context, lr=CONTEXT_LR))
    optimizer = torch.optim.AdamW(groups)
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.drop.p = 0.10
    streams = {name: batch_stream(list(batches)) for name, batches in training.items()}

    folder = Path(f"government-context-{arm}")
    folder.mkdir()
    report = dict(
        arm=arm,
        input=provenance,
        seed=SEED,
        epochs=EPOCHS,
        steps_per_epoch=STEPS,
        batch_size=BATCH,
        source_weights=SOURCES,
        component_weight=0.35,
        classifier_lr=HEAD_LR,
        context_lr=CONTEXT_LR if context else None,
        dropout=model.drop.p,
        trainable=[
            name for name, param in model.named_parameters() if param.requires_grad
        ],
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
        history=[],
    )
    source_sha = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    best = -1
    for epoch in range(EPOCHS + 1):
        model.train()
        for _ in range(STEPS if epoch else 0):
            optimizer.zero_grad(set_to_none=True)
            objective = sum(
                SOURCES[name] * training_loss(model, next(stream))
                for name, stream in streams.items()
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 3.0, error_if_nonfinite=True)
            optimizer.step()

        scores = measure(model, dev)
        if epoch == 0:
            floor = {
                name: scores[name]["word_correct"] - scores[name]["word_total"] // 100
                for name in ("modern", "historical")
            }
            report["minimum_dev_correct"] = floor
        eligible = all(scores[name]["word_correct"] >= n for name, n in floor.items())
        report["history"].append(dict(scores=scores, eligible=eligible))
        print(arm, epoch, eligible, scores, flush=True)
        correct = scores["government"]["word_correct"]
        if eligible and correct > best:
            best = correct
            report["selected_epoch"] = epoch
            torch.save(
                dict(
                    lang="he",
                    vocab=vocab,
                    model={k: t.detach().cpu() for k, t in model.state_dict().items()},
                    parent=provenance["parent"],
                    source=source_sha,
                    epoch=epoch,
                ),
                folder / "final.pt",
            )
            report["weights"] = digest(folder / "final.pt")
        save(folder / "training.json", report)


def train(device):
    pins = read(V3.parent / "distilled/distillation.json")["he"]
    check(digest(PARENT) == pins["weights"], "wrong published training checkpoint")
    check(digest(SPLITTER) == pins["splitter"], "wrong published splitter")
    _, receipt = government_partitions(GOVERNMENT)
    partitions = receipt["partitions"]
    check(
        partitions == read(DOCS / "validation.json")["partitions"]["partitions"],
        "wrong original government partition",
    )
    specialist = read(Path("he.specialist-source.json"))
    check(
        specialist
        == read(V3.parent / "hebrew-clitics/historical-specialist.json")["source"],
        "wrong modern or historical replay",
    )
    government = {
        part: prepare(Path(f"he.government-{part}.jsonl"), partitions[part])
        for part in ("train", "dev")
    }
    source = {
        part: prepare(
            Path(f"he.specialist-{part}.jsonl"), specialist["partitions"][part]
        )
        for part in ("modern", "train", "dev")
    }
    checkpoint = torch.load(PARENT, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    model = Model(vocab).to(device)
    model.load_state_dict(checkpoint["model"])
    split = expansion(SPLITTER)

    def batches(rows):
        return list(pack(examples(rows, split, (0,)), vocab, device, BATCH))

    training = {
        "modern": batches(source["modern"]),
        "government": batches(government["train"]),
        "historical": batches(source["train"]),
    }
    dev = {
        "modern": batches(knesset_dev()),
        "government": batches(government["dev"]),
        "historical": batches(source["dev"]),
    }
    provenance = dict(
        parent=pins["weights"],
        splitter=pins["splitter"],
        government=partitions,
        specialist=specialist["partitions"],
        prepared_training_tags={
            name: dict(
                surface=sum(int((word >= 4).sum()) for _, word, _ in data),
                component=sum(
                    int(((word < 4) & (parts >= 4)).sum()) for _, word, parts in data
                ),
            )
            for name, data in training.items()
        },
    )
    for arm in ARMS:
        fit(arm, model, vocab, training, dev, provenance, device)


def tensor_comparison(reference, candidate):
    old = gguf.GGUFReader(reference)
    new = gguf.GGUFReader(candidate)
    changed = []
    for before, after in zip(old.tensors, new.tensors, strict=True):
        check(
            before.name == after.name
            and before.tensor_type == after.tensor_type
            and tuple(before.shape) == tuple(after.shape),
            "candidate changed GGUF tensor layout",
        )
        if not np.array_equal(before.data.view(np.uint8), after.data.view(np.uint8)):
            check(before.name.startswith("pos."), "candidate changed a non-POS tensor")
            changed.append(before.name)
    return dict(changed=changed, preserved=len(old.tensors) - len(changed))


def evaluate():
    receipt = read(SEAL)
    check(
        receipt == read(DOCS / "context-seal.json"), "new audit differs from the seal"
    )
    previous = read(RERANK_SEAL)
    check(
        previous == read(DOCS / "reranker-seal.json"),
        "previous audit differs from the seal",
    )
    checkpoints = {
        "published": Path("modern.gguf"),
        "government": Path("government-head-government/he-q8.gguf"),
        **{arm: Path(f"government-context-{arm}/he-q8.gguf") for arm in ARMS},
    }
    models = {k: digest(v) for k, v in checkpoints.items()}
    old = read(DOCS / "reranker-validation.json")
    check(
        all(models[k] == old["models"][k] for k in ("government", "published")),
        "wrong reference models",
    )
    government = read(Path("he.government-partitions.json"))["partitions"]
    history = oracle_panels()
    panels = {
        "context-audit": prepare(AUDIT, receipt),
        "reranker-audit": prepare(RERANK_AUDIT, previous),
        "original-government-test": prepare(
            Path("he.government-test.jsonl"), government["test"]
        ),
        **{
            name: history[name]
            for name in ("modern-knesset", "rashi-maharil", "postrab-misc")
        },
    }
    report = dict(
        audit=receipt,
        previous_audit=previous["sha256"],
        models=models,
        syntax=SYNTAX_SHA,
        tensors={
            arm: tensor_comparison(checkpoints["government"], checkpoints[arm])
            for arm in ARMS
        },
        panels={},
    )
    for name, rows in panels.items():
        labels = [r[4] for r in rows]
        text = payload([r[1] for r in rows])
        guesses = {
            label: predict(BINARY, path, "he", text, labels)[0]
            for label, path in checkpoints.items()
        }
        scores = {label: score(labels, choices) for label, choices in guesses.items()}
        precision = {}
        for arm in ARMS:
            full = checkpoints[arm].with_name("he-f32.gguf")
            reference = predict(BINARY, full, "he", text, labels)[0]
            precision[arm] = dict(
                f32_sha256=digest(full),
                scores=changes(labels, reference, guesses[arm]),
                paired=compare(labels, reference, guesses[arm]),
            )
        report["panels"][name] = dict(
            models=scores,
            versus_government={
                arm: compare(labels, guesses["government"], guesses[arm])
                for arm in ARMS
            },
            context_vs_head=compare(labels, guesses["head"], guesses["context"]),
            precision=precision,
        )
        print(name, {k: s["pos_correct"] for k, s in scores.items()}, flush=True)
    save(Path("he.government-context-validation.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("seal", "train", "evaluate"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.step == "seal":
        seal()
    elif args.step == "train":
        train(torch.device(args.device))
    else:
        check(digest(SYNTAX) == SYNTAX_SHA, "wrong F32 syntax checkpoint")
        evaluate()


if __name__ == "__main__":
    main()
