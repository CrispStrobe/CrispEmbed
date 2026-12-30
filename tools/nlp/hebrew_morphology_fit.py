"""Train matched Hebrew POS continuations with optional component morphology."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from hebrew_clitic_fit import examples, expansion, loss, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_paired_spelling_fit import modern_rows
from report_refinement import V3, check, digest, read
from train_pos import Model, lower

SEED, EPOCHS, SIZE = 291237, 3, 64
DEVICE = "cuda"


def morphology_label(code):
    if code.startswith("V") and len(code) >= 3:
        return code[:3]
    if code.startswith(("N", "A")) and len(code) >= 2:
        return code[:2] + (
            ":" + code[-1] if len(code) > 3 and code[-1] in "acd" else ""
        )
    if code and code[0] in "CDPRST":
        return code[:2]
    return None


def annotated_views(rows, morph, expand):
    result = []
    for row in rows:
        codes = morph[row[0]]
        check(len(codes) == len(row[1]), "wrong word count in morphology sidecar")
        for col in (0, 1):
            words = row[1 + col]
            predicted = expand(words)
            for forms, word, components in examples([row], lambda _: predicted, (col,)):
                tags = []
                for (pieces, _), known, full in zip(
                    predicted, row[5], codes, strict=True
                ):
                    if known is not None and pieces == known[col]:
                        check(
                            full is not None and len(full) == len(pieces),
                            "unaligned component labels",
                        )
                        tags.extend(morphology_label(s) for s in full)
                    else:
                        tags.extend([None] * len(pieces))
                check(len(tags) == len(forms), "unaligned expanded labels")
                result.append((forms, word, components, tags))
    return sorted(result, key=lambda row: -len(row[0]))


def train_batches(rows, vocabulary, morph_index):
    primary = [r[:3] for r in rows]
    for i, (inputs, word, parts) in enumerate(pack(primary, vocabulary, DEVICE, SIZE)):
        n = word.shape[1]
        tokens = [
            [morph_index.get(tag, -100) for tag in r[3]] + [-100] * (n - len(r[3]))
            for r in rows[i * SIZE : (i + 1) * SIZE]
        ]
        yield inputs, word, parts, torch.tensor(tokens, device=DEVICE)


def fit(arm, vocabulary, initial, library, replay, dev, morph_index, rare, provenance):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Model(vocabulary).to(DEVICE)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    morphology_head = torch.nn.Linear(256, len(morph_index)).to(DEVICE)
    capture = []
    hook = model.upos_hid.register_forward_pre_hook(
        lambda module, args: capture.append(args[0])
    )
    params = [*model.parameters(), *morphology_head.parameters()]
    opt = torch.optim.AdamW(params, lr=0.00024)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00006)
    class_weights = torch.ones(len(vocabulary["upos"]) - 4, device=DEVICE)
    class_weights[vocabulary["upos"].index("PROPN") - 4] = 1.4
    output = Path(arm)
    output.mkdir()
    report = dict(
        arm=arm,
        epochs=EPOCHS,
        seed=SEED,
        source=provenance,
        steps=len(library),
        history=[],
    )
    best = (-1, -1)

    for epoch in range(EPOCHS + 1):
        if epoch:
            model.train()
            order = list(range(len(library)))
            rng.shuffle(order)
            for i in order:
                (words, chars, lengths), primary, components, grammar = library[i]
                words = words.masked_fill(
                    rare[words] & (torch.rand_like(words, dtype=torch.float) < 0.30), 1
                )
                opt.zero_grad(set_to_none=True)
                scores = model(words, chars, lengths)[:, :, 4:]
                hidden = capture.pop()
                objective = loss(scores, primary, class_weights)
                if (components >= 4).any():
                    objective = objective + 0.35 * loss(scores, components)
                if arm == "morph-aux" and (grammar >= 0).any():
                    aux = morphology_head(hidden)
                    objective = objective + 0.30 * F.cross_entropy(
                        aux.flatten(0, 1), grammar.flatten()
                    )
                modern, labels, _ = replay[rng.randrange(len(replay))]
                objective = objective + 0.35 * loss(model(*modern)[:, :, 4:], labels)
                capture.clear()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
        # Disable the capture during development inference.
        hook.remove()
        stats = measure(model, dev)
        hook = model.upos_hid.register_forward_pre_hook(
            lambda module, args: capture.append(args[0])
        )
        report["history"].append(stats)
        print(arm, epoch, stats, flush=True)
        criterion = (
            sum(x["word_correct"] for x in stats.values()),
            sum(x["clitic_correct"] for x in stats.values()),
        )
        if criterion > best:
            best = criterion
            report["selected_epoch"] = epoch
            pin = hashlib.sha256(
                (json.dumps(provenance, sort_keys=True) + arm).encode()
            ).hexdigest()
            torch.save(
                dict(
                    lang="he",
                    vocab=vocabulary,
                    model={k: v.cpu() for k, v in model.state_dict().items()},
                    source=pin,
                    parent=provenance["parent"],
                    epoch=epoch,
                ),
                output / "final.pt",
            )
        report["weights"] = digest(output / "final.pt")
        (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    hook.remove()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    receipt = read(V3.parent / "hebrew-clitics/training.json")
    partial = read(V3.parent / "hebrew-clitics/partial-validation.json")["export"]
    for path, sha in (
        ("released.gguf", partial["base"]),
        ("final.pt", receipt["weights"]),
        ("he.partial.pt", partial["splitter"]),
    ):
        check(digest(Path(path)) == sha, f"wrong input: {path}")
    source = read(Path("he.clitics-source.json"))["partitions"]
    panels = {k: prepare(Path(f"he.clitics-{k}.jsonl"), p) for k, p in source.items()}
    manifest = read(Path("he.clitics-morph-source.json"))
    morph_file = Path("he.clitics-morph-train.jsonl")
    check(
        digest(morph_file) == manifest["partitions"]["train"],
        "morphology sidecar hash changed",
    )
    morph = dict(json.loads(line) for line in morph_file.read_text().splitlines())
    check(
        set(morph) == {row[0] for row in panels["train"]},
        "morphology verse keys changed",
    )
    bare_freq = Counter(word for row in panels["train"] for word in row[1])
    target = {"NOUN", "PROPN", "VERB"}
    rare_verses, standard = [], []
    for row in panels["train"]:
        has_rare = any(
            bare_freq[w] <= 3 and tag in target
            for w, tag in zip(row[1], row[4], strict=True)
        )
        (rare_verses if has_rare else standard).append(row)
    rng = random.Random(SEED)
    primary = rng.sample(rare_verses, min(8500, len(rare_verses)))
    held = {r[0] for r in primary}
    rest = standard + [r for r in rare_verses if r[0] not in held]
    selected = primary + rng.sample(rest, 12000 - len(primary))
    print(
        "Selected verses", len(selected), "rare-target strata", len(primary), flush=True
    )
    split = expansion(Path("he.partial.pt"))
    training = annotated_views(selected, morph, split)
    snapshot = torch.load("final.pt", map_location="cpu", weights_only=True)
    vocabulary, initial = snapshot["vocab"], snapshot["model"]
    freqs = Counter(lower(w) for r in training for w in r[0])
    rare = torch.tensor(
        [i >= 4 and freqs[w] < 4 for i, w in enumerate(vocabulary["word"])],
        device=DEVICE,
    )
    counts = Counter(t for r in training for t in r[3] if t)
    morph_index = {
        t: i for i, t in enumerate(sorted(t for t, n in counts.items() if n >= 8))
    }
    check(len(morph_index) > 20, "too little morphology supervision")
    library = list(train_batches(training, vocabulary, morph_index))
    replay = list(
        pack(examples(modern_rows(panels), split, (0,)), vocabulary, DEVICE, 48)
    )
    dev = {
        style: list(pack(examples(panels["dev"], split, (i,)), vocabulary, DEVICE, 48))
        for i, style in enumerate(("bare", "pointed"))
    }
    provenance = dict(
        parent=partial["base"],
        splitter=partial["splitter"],
        clitic_train=source["train"]["sha256"],
        morphology_train=manifest["partitions"]["train"],
        rare_target_verses=len(primary),
        verses=len(selected),
        morphology_classes=len(morph_index),
        morphology_targets=sum(counts[t] for t in morph_index),
    )
    print(provenance, flush=True)
    for arm in ("morph-control", "morph-aux"):
        fit(
            arm,
            vocabulary,
            initial,
            library,
            replay,
            dev,
            morph_index,
            rare,
            provenance,
        )


if __name__ == "__main__":
    main()
