"""The network, the training loop and the GGUF writer that hebrew.py and greek.py share."""

import copy
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("convert", ROOT / "models/convert-diacritizer-to-gguf.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

WINDOW, OVERLAP = 128, 64


class Tagger(nn.Module):
    """The network of Nakdimon 2: bidirectional LSTM layers, the directions
    added up, a dense layer and the heads."""

    def __init__(self, characters: int, width: int, labels: list[int], dropout: float) -> None:
        super().__init__()
        self.embed = nn.Embedding(characters, width)
        self.rnn = nn.ModuleList(nn.LSTM(width, width, batch_first=True, bidirectional=True) for _ in range(2))
        self.dense = nn.Linear(width, width)
        self.heads = nn.ModuleList(nn.Linear(width, n) for n in labels)
        self.drop = nn.Dropout(dropout)

    def forward(self, ids):
        x = self.drop(self.embed(ids))
        for layer in self.rnn:
            y = layer(x)[0]
            x = self.drop(y[..., : y.shape[-1] // 2] + y[..., y.shape[-1] // 2 :])
        x = self.drop(self.dense(x))
        return [h(x) for h in self.heads]


def write_tensors(w, model: Tagger, heads) -> None:
    """The tensors of a model whose metadata is written, and the end of the file."""
    array = lambda t: t.detach().numpy()  # noqa: E731
    w.tensor("embed.weight", array(model.embed.weight))
    for i, layer in enumerate(model.rnn):
        for name, suffix in (("fwd", ""), ("bwd", "_reverse")):
            x, h, bx, bh = (array(getattr(layer, f"{p}_l0{suffix}")) for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
            w.tensor(f"rnn.{i}.{name}.wx", x, matrix=True)
            w.tensor(f"rnn.{i}.{name}.wh", h.T)
            w.tensor(f"rnn.{i}.{name}.bx", bx + bh)
    w.tensor("dense.weight", array(model.dense.weight), matrix=True)
    w.tensor("dense.bias", array(model.dense.bias))
    for name, head in zip(heads, model.heads):
        w.tensor(f"head.{name}.weight", array(head.weight))
        w.tensor(f"head.{name}.bias", array(head.bias))
    w.close()


def arguments(p) -> None:
    p.add_argument("panels", type=Path)
    p.add_argument("out")
    p.add_argument("--minutes", type=float, default=1e9, help="stop after this time and keep the best epoch")
    p.add_argument("--width", type=int, default=384, help="a multiple of 32 can be stored as q8_0")
    p.add_argument("--smaller", default="", help="also write these types: f16, q8_0, with commas. Works after the training too")
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--letters", type=int, default=8192, help="in a batch")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--seed", type=int, default=1)


def fit(model: Tagger, a, each: int, batches, score, rng, kept: dict, write):
    """Train for a.epochs of `each` steps. `score` gives the share of words right
    and more for the record. The best average of the weights is written to a.out
    and stored beside it. Returns the average, the best score and the record."""
    average = copy.deepcopy(model)
    steps = each * a.epochs
    optimizer = torch.optim.AdamW(model.parameters(), a.rate, weight_decay=0.01)
    curve = lambda s: min((s + 1) / (0.05 * steps), 0.5 + 0.5 * math.cos(math.pi * s / steps)) + 0.01  # noqa: E731
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, curve)
    print("labels", [h.out_features for h in model.heads], "weights", sum(p.numel() for p in model.parameters()), "steps", steps, flush=True)
    start, best, log = time.time(), -1.0, []
    stored = Path(a.out + ".state")
    if stored.exists():
        state = torch.load(stored, weights_only=False)
        assert state["steps"] == steps, f"{stored} is from a run with other settings"
        for part, value in zip((model, average, optimizer, schedule), state["parts"]):
            part.load_state_dict(value)
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch"])
        best, log = state["best"], state["log"]
        print("continues after epoch", len(log), flush=True)
    for epoch in range(len(log), a.epochs):
        total = n = 0
        for x, y in batches():
            loss = sum(nn.functional.cross_entropy(h.flatten(0, 1), y[..., i].flatten(), ignore_index=-1) for i, h in enumerate(model(x)))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                keep = min(0.995, n / (n + 10) if not epoch else 1)
                for e, m in zip(average.parameters(), model.parameters()):
                    e.lerp_(m, 1 - keep)
            total, n = total + loss.item(), n + 1
        right, more = score(average)
        log.append({"epoch": epoch + 1, "loss": round(total / n, 4), "dev_words_right": round(right, 2)} | more)
        print(json.dumps(log[-1]), f"{time.time() - start:.0f} s", flush=True)
        if right > best:
            best = right
            write(average, a.out, "f32")
            torch.save({"model": average.state_dict()} | kept, a.out + ".pt")
        state = {"steps": steps, "parts": [x.state_dict() for x in (model, average, optimizer, schedule)],
                 "rng": rng.getstate(), "torch": torch.get_rng_state(), "best": best, "log": log}  # fmt: skip
        torch.save(state, str(stored) + ".new")
        Path(str(stored) + ".new").replace(stored)
        if time.time() - start > a.minutes * 60:
            break
    return average, best, log


def finish(model: Tagger, a, best: float, log: list, sources: list[Path], write) -> None:
    """The smaller files, from the best weights, and the record of the training."""
    kept = torch.load(a.out + ".pt", weights_only=False)
    model.load_state_dict(kept["model"])
    for kind in filter(None, a.smaller.split(",")):
        write(model, kept["labels"], f"{a.out.removesuffix('.gguf')}-{kind}.gguf", kind)
    card = {k: v.name if isinstance(v, Path) else v for k, v in vars(a).items() if k not in ("panels", "out", "threads", "smaller")}
    card |= {"train_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}, "gguf_sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}
    Path(a.out + ".json").write_text(json.dumps(card | {"best_dev_words_right": round(best, 2), "epochs_run": log}, indent=2) + "\n")
