"""Refit one contrasting POS pair on permitted train rows, keeping the encoder frozen."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from context_pos import load_parent
from distill_pos import read_rows
from refine_pos import digest
from train_pos import batches
from train_split import load

PAIRS = {"ar": ("X", "NOUN"), "grc": ("ADV", "CCONJ"),
         "fa": ("PROPN", "NOUN"), "he": ("PROPN", "NOUN")}


@torch.no_grad()
def extract(model, inputs, pair=None):
    """Retain the complete development denominator and exclude masked components."""
    rows = []
    features = []
    with model.upos_clf.register_forward_pre_hook(lambda _, x: features.append(x[0])):
        for x, y in inputs:
            logits = model(*x)
            keep = y >= 0 if pair is None else ((y == pair[0]) | (y == pair[1]))
            rows.append((features.pop()[keep], logits[keep], y[keep]))
    return tuple(torch.cat(tensors) for tensors in zip(*rows, strict=True))


def adjust(logits, hidden, pair, delta, scale):
    result = logits.clone()
    correction = (hidden @ delta[:-1] + delta[-1]) * (scale / 2)
    result[:, pair[0]] += correction
    result[:, pair[1]] -= correction
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=PAIRS)
    args = parser.parse_args()
    lang = args.language
    torch.manual_seed(291226)
    torch.set_num_threads(1)
    rows, split, base, state, model = load_parent(lang)
    model.eval()
    vocab = state["vocab"]
    names = PAIRS[lang]
    i, j = pair = tuple(vocab["upos"].index(name) for name in names)
    train, dev = read_rows(rows, load(split) if split else None)
    a, b, y = extract(model, batches(train, vocab, "cuda"), pair)
    x, logits, gold = extract(model, batches(dev, vocab, "cuda"))
    counts = [int((y == k).sum()) for k in pair]
    if min(counts) == 0:
        raise ValueError("unobserved contrast")
    # Fit an L2-regularized residual on the log odds, keeping their midpoint.
    delta = a.new_zeros(a.size(1)+1, requires_grad=True)
    opt = torch.optim.LBFGS([delta], max_iter=40, line_search_fn="strong_wolfe")
    anchor = b[:, i] - b[:, j]
    target = (y == i).float()

    def closure():
        opt.zero_grad()
        score = anchor + a @ delta[:-1] + delta[-1]
        loss = F.binary_cross_entropy_with_logits(score, target) + 0.002 * delta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite correction")
    scales = [0, 0.25, 0.5, 0.75, 1]
    with torch.no_grad():
        scores = [adjust(logits, x, pair, delta, scale) for scale in scales]
        hits = [int((pred.argmax(1) == gold).sum()) for pred in scores]
        selected = hits.index(max(hits))
        out = Path("context") / lang
        out.mkdir(parents=True)
        record = dict(language=lang, input=digest(rows), parent=digest(base),
                      splitter=digest(split) if split else None, pair=names, counts=counts,
                      scales=scales, selected=selected, total=len(gold), dev=hits)
        if selected:
            clf = model.upos_clf
            for k, sign in ((i, 1), (j, -1)):
                change = sign * scales[selected] / 2 * delta
                clf.weight[k] += change[:-1]
                clf.bias[k] += change[-1]
            torch.testing.assert_close(clf(x), scores[selected], atol=2e-5, rtol=2e-5)
            torch.save(dict(state, model=model.state_dict(), parent=digest(base)), out/"best.pt")
            record["weights"] = digest(out/"best.pt")
        (out/"dev.json").write_text(json.dumps(record, indent=2) + "\n")
        print(lang, names, counts, hits, len(gold), flush=True)


if __name__ == "__main__":
    main()
