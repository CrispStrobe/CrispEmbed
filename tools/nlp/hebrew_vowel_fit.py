"""Measure whether predicting vowel marks improves bare Biblical Hebrew POS."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from unicodedata import normalize

import torch
from torch.nn import functional as F

from hebrew_clitic_fit import examples, expansion, loss, measure, pack
from hebrew_clitic_prior import prepare
from hebrew_paired_spelling_fit import modern_rows
from hebrew_vowel_source import LETTER, MARK
from report_refinement import V3, check, digest, read
from train_pos import Model

SEED = 291238
MARKS = [1 << i for i in range(17)]
BITS = {
    c: bit
    for bit, c in zip(
        MARKS,
        (chr(i) for i in range(0x05B0, 0x05C8) if MARK.fullmatch(chr(i))),
        strict=True,
    )
}
ARMS = {
    "vowels-control": (0.0, 0.0),
    "vowels-macula": (0.16, 0.0),
    "vowels-mishnah": (0.16, 0.08),
}


def consonants(word):
    return "".join(LETTER.findall(normalize("NFD", word)))


def letter_masks(pointed):
    labels = []
    for letter in normalize("NFD", pointed):
        if LETTER.fullmatch(letter):
            labels.append(0)
        elif letter in BITS and labels:
            labels[-1] |= BITS[letter]
    return labels


def component_masks(bare, pointed, pieces):
    # All labels are aligned against the written form, including literal split points.
    labels = letter_masks(pointed)
    if not any(labels) or "".join(pieces) != bare or consonants(pointed) != bare:
        return [[-1] * len(piece) for piece in pieces]
    output, start = [], 0
    for piece in pieces:
        end = start + len(piece)
        output.append(labels[start:end])
        start = end
    return output


def rows_for_bible(rows, split):
    dataset = []
    for row in rows:
        for i in (0, 1):
            words = row[1 + i]
            expanded = split(words)
            for forms, word, parts in examples([row], lambda _: expanded, (i,)):
                if i == 0:
                    labels = [
                        label
                        for b, p, (pieces, _) in zip(
                            row[1], row[2], expanded, strict=True
                        )
                        for label in component_masks(b, p, pieces)
                    ]
                else:
                    # Only bare views contribute to the auxiliary objective.
                    labels = [[-1] * len(form) for form in forms]
                dataset.append((forms, word, parts, labels))
    return sorted(dataset, key=lambda row: -len(row[0]))


def rows_for_mishnah(path, split):
    result = []
    for line in path.read_text().splitlines():
        _, pointed = json.loads(line)
        bare = [consonants(word) for word in pointed]
        forms, labels = [], []
        for b, p, (pieces, _) in zip(bare, pointed, split(bare), strict=True):
            forms.extend(pieces)
            labels.extend(component_masks(b, p, pieces))
        empty = [None] * len(forms)
        result.append((forms, empty, empty, labels))
    return sorted(result, key=lambda row: -len(row[0]))


def pack_vowels(rows, vocab, device, size):
    primary = [r[:3] for r in rows]
    for i, (inputs, word, parts) in enumerate(pack(primary, vocab, device, size)):
        widths = inputs[1].shape[1]
        tokens = word.shape[1]
        labels = []
        for forms, _, _, row in rows[i * size : (i + 1) * size]:
            check(
                all(len(s) == len(t) for s, t in zip(forms, row, strict=True)),
                "vowels do not align with components",
            )
            labels.extend(s + [-1] * (widths - len(s)) for s in row)
            labels.extend([[-1] * widths] * (tokens - len(row)))
        yield inputs, word, parts, torch.tensor(labels, device=device)


class Vowels(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.context = torch.nn.Linear(256, 64)
        self.character = torch.nn.Linear(96, 64)
        self.output = torch.nn.Linear(64, len(BITS))
        self.register_buffer("bits", torch.tensor(list(BITS.values())))

    def evaluate(self, model, inputs, labels):
        captured = []
        char_hook = model.chars.register_forward_hook(
            lambda module, args, output: captured.append(output[0])
        )
        context_hook = model.upos_hid.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        try:
            scores = model(*inputs)[:, :, 4:]
        finally:
            char_hook.remove()
            context_hook.remove()
        characters, context = captured
        word, char = torch.nonzero(labels >= 0, as_tuple=True)
        if not word.numel():
            return scores, scores.new_zeros(())
        ctx = self.context(context.flatten(0, 1)[word])
        value = self.output(torch.tanh(ctx + self.character(characters[word, char])))
        target = ((labels[word, char, None] & self.bits) != 0).float()
        return scores, F.binary_cross_entropy_with_logits(
            value, target, pos_weight=value.new_full((len(BITS),), 3.0)
        )


def fit(
    arm, vocabulary, initial, library, replay, mishnah, dev, source, epochs, device
):
    book_weight, mishnah_weight = ARMS[arm]
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = Model(vocabulary).to(device)
    model.load_state_dict(initial)
    model.drop.p = 0.15
    vowel_head = Vowels().to(device)
    params = [*model.parameters(), *vowel_head.parameters()]
    opt = torch.optim.AdamW(params, lr=0.00022)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00004)
    classes = torch.ones(len(vocabulary["upos"]) - 4, device=device)
    classes[vocabulary["upos"].index("PROPN") - 4] = 1.4
    path = Path(arm)
    path.mkdir()
    report = dict(
        arm=arm,
        epochs=epochs,
        seed=SEED,
        source=source,
        history=[],
        weights=None,
        book_weight=book_weight,
        mishnah_weight=mishnah_weight,
    )
    best = (-1, -1)
    training_sha = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode()
    ).hexdigest()

    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            order = list(range(len(library)))
            rng.shuffle(order)
            for step, i in enumerate(order):
                inputs, word, parts, marks = library[i]
                opt.zero_grad(set_to_none=True)
                if book_weight:
                    scores, pointing = vowel_head.evaluate(model, inputs, marks)
                else:
                    scores = model(*inputs)[:, :, 4:]
                    pointing = scores.new_zeros(())
                objective = loss(scores, word, classes) + book_weight * pointing
                if (parts >= 4).any():
                    objective = objective + 0.35 * loss(scores, parts)
                features, pos, _ = replay[rng.randrange(len(replay))]
                objective = objective + 0.35 * loss(model(*features)[:, :, 4:], pos)
                if mishnah_weight and step % 2 == 0:
                    features, _, _, labels = mishnah[
                        (epoch * len(order) + step // 2) % len(mishnah)
                    ]
                    # The extra corpus has its own dropout draws. The POS stream stays matched.
                    with torch.random.fork_rng(
                        devices=(
                            [torch.cuda.current_device()] if device == "cuda" else []
                        )
                    ):
                        _, pointing = vowel_head.evaluate(model, features, labels)
                    objective = objective + mishnah_weight * pointing
                objective.backward()
                torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
        scores = measure(model, dev)
        report["history"].append(scores)
        print(arm, epoch, scores, flush=True)
        bare, pointed = (scores[style]["word_correct"] for style in ("bare", "pointed"))
        criterion = (2 * bare + pointed, bare)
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
                path / "final.pt",
            )
            report["weights"] = digest(path / "final.pt")
        (path / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model_docs = V3.parent / "hebrew-clitics"
    partial = read(model_docs / "partial-validation.json")["export"]
    check(
        digest(Path("final.pt")) == read(model_docs / "training.json")["weights"],
        "wrong POS checkpoint",
    )
    check(digest(Path("he.partial.pt")) == partial["splitter"], "wrong splitter")
    manifest = read(model_docs / "source.json")["partitions"]
    panels = {k: prepare(Path(f"he.clitics-{k}.jsonl"), p) for k, p in manifest.items()}
    snapshot = torch.load("final.pt", map_location="cpu", weights_only=True)
    vocab, initial = snapshot["vocab"], snapshot["model"]
    split = expansion(Path("he.partial.pt"))
    chosen = random.Random(SEED).sample(panels["train"], 12000)
    library = list(pack_vowels(rows_for_bible(chosen, split), vocab, args.device, 64))
    replay = list(
        pack(examples(modern_rows(panels), split, (0,)), vocab, args.device, 48)
    )
    dev = {
        style: list(pack(examples(panels["dev"], split, (i,)), vocab, args.device, 48))
        for i, style in enumerate(("bare", "pointed"))
    }
    source_path = Path("he.mishnah-vowels.jsonl")
    source = read(source_path.with_suffix(".receipt.json"))
    check(digest(source_path) == source["output_sha256"], "wrong Mishnah projection")
    mishnah = list(
        pack_vowels(rows_for_mishnah(source_path, split), vocab, args.device, 48)
    )
    provenance = {
        "parent": partial["base"],
        "splitter": partial["splitter"],
        "clitic_train": manifest["train"]["sha256"],
        "verses": len(chosen),
        "mishnah": source["output_sha256"],
        "mishnah_rows": source["counts"]["retained_rows"],
        "bible_letter_targets": sum(int((x[3] >= 0).sum()) for x in library),
        "mishnah_letter_targets": sum(int((x[3] >= 0).sum()) for x in mishnah),
        "steps": len(library),
        "modern_batches": len(replay),
        "device": args.device,
    }
    print(provenance, flush=True)
    for arm in ARMS:
        fit(
            arm,
            vocab,
            initial,
            library,
            replay,
            mishnah,
            dev,
            provenance,
            args.epochs,
            args.device,
        )


if __name__ == "__main__":
    main()
