"""Fit matched historical Hebrew POS specialists from the published modern parent."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch

from hebrew_clitic_fit import examples, expansion, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_historical_fit import supervised_loss
from report_refinement import V3, check, digest, read
from train_pos import Model, lower

SEED, EPOCHS, STEPS = 291240, 10, 20
DEVICE = "cuda"


def lexical_parent(vocabulary, state, rows):
    known = set(vocabulary["word"])
    counts = Counter(lower(w) for forms, _, _ in rows for w in forms)
    additions = sorted(
        w for w, count in counts.items() if count >= 2 and w not in known
    )
    extended = {**vocabulary, "word": vocabulary["word"] + additions}
    embedding = state["word.weight"]
    previous = {
        **state,
        "word.weight": torch.cat(
            (embedding, embedding[1:2].expand(len(additions), -1)), dim=0
        ),
    }
    return extended, previous, additions


def training_size(rows):
    return sum(len(x[0][2]) for x in rows)


def fit(arm, vocabulary, initial, target, replay, dev, source, extra=None):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Model(vocabulary).to(DEVICE)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    opt = torch.optim.AdamW(model.parameters(), lr=0.00032)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00005)
    classes = torch.ones(len(vocabulary["upos"]) - 4, device=DEVICE)
    output = Path(arm)
    output.mkdir()
    report = dict(
        arm=arm,
        epochs=EPOCHS,
        steps=STEPS,
        seed=SEED,
        source=source,
        target_rows=training_size(target),
        replay_rows=training_size(replay),
        silver_rows=training_size(extra or []),
        history=[],
    )
    training_sha = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode()
    ).hexdigest()
    best = (-1, -1)

    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            order = list(range(len(target)))
            rng.shuffle(order)
            for i in range(STEPS):
                opt.zero_grad(set_to_none=True)
                objective = 0.60 * supervised_loss(
                    model, target[order[i % len(order)]], classes
                )
                objective += 0.40 * supervised_loss(
                    model, replay[rng.randrange(len(replay))], classes
                )
                if extra and i % 2 == 0:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        silver = supervised_loss(
                            model, extra[(epoch * STEPS + i) % len(extra)], classes
                        )
                    objective += 0.20 * silver
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, error_if_nonfinite=True
                )
                opt.step()
            schedule.step()
        scores = measure(model, dev)["historical"]
        report["history"].append(scores)
        print(arm, epoch, scores, flush=True)
        criterion = scores["word_correct"], scores["clitic_correct"]
        if criterion > best:
            best = criterion
            report["selected_epoch"] = epoch
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    source=training_sha,
                    parent=source["parent"],
                    epoch=epoch,
                ),
                output / "final.pt",
            )
            report["weights"] = digest(output / "final.pt")
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    manifest = read(Path("he.specialist-source.json"))
    rows = {
        key: prepare(Path(f"he.specialist-{key}.jsonl"), manifest["partitions"][key])
        for key in ("train", "dev", "modern")
    }
    split_report = read(Path("he.specialist-split.json"))
    split_path = Path("he.specialist-split.pt")
    check(digest(split_path) == split_report["sha256"], "wrong specialist splitter")
    expand = expansion(split_path)
    parent = Path("he.soft.pt")
    ref = read(V3.parent / "distilled/distillation.json")["he"]
    check(digest(parent) == ref["weights"], "wrong modern F32 POS parent")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    vocab, base = saved["vocab"], saved["model"]
    converted = {k: examples(v, expand, (0,)) for k, v in rows.items()}
    modern = random.Random(SEED).sample(converted["modern"], 960)
    modern.sort(key=lambda row: -len(row[0]))
    gold = converted["train"]
    control = random.Random(SEED + 1).sample(converted["modern"], len(gold))
    control.sort(key=lambda row: -len(row[0]))
    provenance = {
        "parent": ref["weights"],
        "splitter": split_report["sha256"],
        "train": manifest["partitions"]["train"]["sha256"],
        "dev": manifest["partitions"]["dev"]["sha256"],
        "modern": manifest["partitions"]["modern"]["sha256"],
    }
    arms = (
        ("specialist-control", control),
        ("specialist-gold", gold),
        ("specialist-lexical", gold),
    )
    if args.silver_only:
        silver = read(Path("he.specialist-silver.json"))
        if silver["selected_margin"] is None:
            print("No silver fit qualified on historical development.", flush=True)
            return
        text = Path("he.specialist-silver.jsonl")
        extra = prepare(text, {"sha256": silver["output_sha256"]})
        converted_silver = examples(extra, expand, (0,))
        dev = {"historical": list(pack(converted["dev"], vocab, DEVICE, 24))}
        fit(
            "specialist-silver",
            vocab,
            base,
            list(pack(gold, vocab, DEVICE, 12)),
            list(pack(modern, vocab, DEVICE, 32)),
            dev,
            {**provenance, "silver": silver["output_sha256"]},
            list(pack(converted_silver, vocab, DEVICE, 24)),
        )
        return

    for arm, targets in arms:
        vv, state, added = (
            lexical_parent(vocab, base, gold)
            if arm == "specialist-lexical"
            else (vocab, base, [])
        )
        dev = {"historical": list(pack(converted["dev"], vv, DEVICE, 24))}
        fit(
            arm,
            vv,
            state,
            list(pack(targets, vv, DEVICE, 12)),
            list(pack(modern, vv, DEVICE, 32)),
            dev,
            {**provenance, "added_word_rows": added},
        )


if __name__ == "__main__":
    main()
