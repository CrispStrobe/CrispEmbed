"""Continue the 31-book tagger with frequency-dependent word dropout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import gguf
import torch
from torch.nn import functional as F

from compact_gguf import model_from_gguf
from hebrew_biblical_pos import score
from hebrew_library_fit import prepare
from report_refinement import check, digest, read
from tafsir_encoder_fit import observed
from train_pos import batches, lower
from transfer_pos import ROOT

EPOCHS = 5
SEED = 291231


def train(device, arm, base_vocab, teacher, train_rows, panels, modern, inputs):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    parent = Path("baseline/library.gguf")
    pin = read(ROOT / "examples/wasm-nlp/variants.json")["he-biblical-library"]
    check(digest(parent) == pin["sha256"], "unexpected library release")
    vocab, model = model_from_gguf(gguf.GGUFReader(parent))
    model.to(device)
    model.drop.p = 0.15
    training = list(batches(train_rows, vocab, device, 64))
    development = {name: list(batches(rows, vocab, device, 64)) for name, rows in panels.items()}
    replay = list(batches(modern, vocab, device, 16))
    teacher.to(device)
    with torch.no_grad():
        targets = [F.softmax(observed(teacher, x, y)[0] / 2, dim=-1)
                   for x, y in batches(modern, base_vocab, device, 16)]

    counts = Counter(lower(word) for words, _ in train_rows for word in words)
    # Model.forward masks 20% of word IDs. This adds a second mask for
    # low-frequency words and leaves the character encodings available.
    dropout = torch.tensor([0.45 * (3 / max(counts[w], 3)) ** 0.5 for w in vocab["word"]],
                           device=device)
    dropout[:4] = 0
    weights = torch.ones(len(vocab["upos"]) - 4, device=device)
    weights[vocab["upos"].index("PROPN") - 4] = 1.6
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.0001)
    out = Path(arm)
    out.mkdir(exist_ok=True)
    metadata = dict(inputs, arm=arm, seed=SEED, epochs=EPOCHS, checkpoint=pin["sha256"],
                    torch=str(torch.__version__), history=[], batches=len(training))
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(training)))
        rng.shuffle(order)
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            features, labels = training[i]
            if arm == "rare":
                words, chars, lengths = features
                mask = torch.rand(words.shape, device=device) < dropout[words]
                features = (words.masked_fill(mask, 1), chars, lengths)
            logits, y = observed(model, features, labels)
            loss = F.cross_entropy(logits, y, weight=weights if arm == "rare" else None)
            index = rng.randrange(len(replay))
            logits, y = observed(model, *replay[index])
            anchor = F.kl_div(F.log_softmax(logits / 2, -1), targets[index],
                              reduction="batchmean") * 4
            loss = loss + 0.25 * (F.cross_entropy(logits, y) + 0.5 * anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        results = score(model, development)
        metadata["history"].append(results)
        print(arm, epoch, results, flush=True)
        rank = results["bare"]["correct"] + results["pointed"]["correct"]
        if rank > best:
            best = rank
            metadata["selected_epoch"] = epoch
            source = hashlib.sha256((pin["sha256"] + inputs["sources"]["train"] +
                                     inputs["replay"] + arm).encode("ascii")).hexdigest()
            torch.save(dict(lang="he", vocab=vocab, model=model.state_dict(), source=source,
                            parent=pin["sha256"], epoch=epoch), out / "final.pt")
        metadata["weights"] = digest(out / "final.pt")
        (out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("arms", nargs="*", choices=("control", "rare"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = prepare()
    for arm in args.arms or ("control", "rare"):
        train(args.device, arm, *data)


if __name__ == "__main__":
    main()
