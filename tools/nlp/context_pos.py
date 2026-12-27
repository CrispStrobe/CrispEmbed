"""Train POS with auxiliary adjacent-label objectives on the pinned permitted splits."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from distill_pos import read_rows
from refine_pos import digest
from train_pos import Model, batches
from train_split import load


def adjacent_loss(hidden, labels, heads):
    """Both labels must be observed. Never pair across masks or sentence ends."""
    valid = (labels[:, :-1] >= 0) & (labels[:, 1:] >= 0)
    if not valid.any():
        return hidden.new_zeros(())
    return (
        F.cross_entropy(heads[0](hidden[:, :-1][valid]), labels[:, 1:][valid])
        + F.cross_entropy(heads[1](hidden[:, 1:][valid]), labels[:, :-1][valid])
    ) / 2


def load_parent(lang):
    """Verify every input digest before training on the permitted splits."""
    reports = Path(__file__).resolve().parents[2] / "docs/validation/nlp"
    record = json.loads((reports / "distilled/distillation.json").read_text())[lang]
    rows = Path(f"{lang}.soft.jsonl")
    split = Path(f"{lang}.split.pt") if lang in ("ar", "fa", "he") else None
    if digest(rows) != record["input"] or (digest(split) if split else None) != record["splitter"]:
        raise ValueError("unexpected data or splitter")
    base = Path({"ar": "ar.refined.pt", "grc": "grc.expanded.pt",
                 "la": "replay/la.refined.pt"}.get(lang, f"{lang}.soft.pt"))
    if lang == "ar":
        record = json.loads((reports / "followup/followup.json").read_text())["ar_refined"]
    if lang == "la":
        record = record["continuation"]
    if lang == "grc":
        record = json.loads((reports / "refinement/grc.pos.json").read_text())
    parent = {
        "la": "328ff004dde7fccfb6f7efc0810478c19cfe5b1a14d781c82379199d4138e219",
        "grc": "a661993f28b982769eeff76963c352a9f6072f79b8c18a549d7440e9487892d7",
    }.get(lang, record.get("weights"))
    if digest(base) != parent:
        raise ValueError("unexpected parent weights")
    state = torch.load(base, map_location="cpu", weights_only=True)
    if state["lang"] != lang:
        raise ValueError("wrong language")
    vocab = state["vocab"]
    model = Model(vocab).cuda()
    model.load_state_dict(state["model"])
    return rows, split, base, state, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=["ar", "fa", "he", "grc", "la"])
    parser.add_argument("--seed", type=int, default=291226)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--aux", type=float, default=0.25)
    args = parser.parse_args()
    lang = args.lang
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    rows, split, base, state, model = load_parent(lang)
    vocab = state["vocab"]
    model.drop.p = 0.18
    heads = nn.ModuleList(nn.Linear(model.upos_clf.in_features, len(vocab["upos"]))
                          for _ in range(2)).cuda()
    hidden = []
    train, dev = [list(batches(group, vocab, "cuda"))
                  for group in read_rows(rows, load(split) if split else None)]
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": 0.00045},
                             {"params": heads.parameters(), "lr": 0.003}])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00005)
    out = Path("context") / lang
    out.mkdir(parents=True)
    report = dict(language=lang, seed=args.seed, auxiliary=args.aux, input=digest(rows),
                  parent=digest(base), splitter=digest(split) if split else None,
                  selected=0, dev=[])
    best = -1
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            random.shuffle(train)
            with model.upos_clf.register_forward_pre_hook(lambda _, x: hidden.append(x[0])):
                for x, y in train:
                    opt.zero_grad(set_to_none=True)
                    scores = model(*x)
                    rep = hidden.pop()
                    loss = F.cross_entropy(scores.flatten(0, 1), y.flatten(), label_smoothing=0.015)
                    if args.aux:
                        loss = loss + args.aux * adjacent_loss(rep, y, heads)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
                    opt.step()
            decay.step()
        model.eval()
        hits = total = 0
        with torch.no_grad():
            for x, y in dev:
                hits += int((model(*x).argmax(-1) == y).sum())
                total += int((y >= 0).sum())
        print(lang, epoch, hits, total, flush=True)
        if hits > best:
            best = hits
            report["selected"] = epoch
            if epoch:
                torch.save(dict(state, model=model.state_dict(), epoch=epoch, parent=digest(base)),
                           out / "best.pt")
                report["weights"] = digest(out / "best.pt")
        report["dev"].append(hits)
        report["total"] = total
        (out / "dev.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
