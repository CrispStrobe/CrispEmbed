#!/usr/bin/env python3
"""Write tests/diacritizer_fixture.h: two tiny random models and what PyTorch and
a plain Python version of the text rules make of them.

  python tools/diacritics/make_fixture.py

Needs torch, numpy, gguf and onnx (the converter imports it). The weights are
random, so the marks mean nothing.
"""

import importlib.util
import math
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("convert", ROOT / "models/convert-diacritizer-to-gguf.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

ACUTE, DIAERESIS, DOT, CEDILLA = "\u0301", "\u0308", "\u0323", "\u0327"
MARKS = ACUTE + DIAERESIS + DOT + CEDILLA
SKIP = {*map(ord, MARKS), 0x200D}


class Tagger(nn.Module):
    """attention: number of heads, or 0. Nine hidden units: a block of eight and one more."""

    def __init__(self, kind, vocabulary, width, hidden, attention, experts, dense, heads):
        super().__init__()
        self.kind, self.attention, self.experts = kind, attention, experts
        self.embed = nn.Embedding(vocabulary, width)
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        out = hidden if kind == "lstm" else 2 * hidden
        self.rnn = nn.ModuleList(rnn(width if i == 0 else out, hidden, batch_first=True, bidirectional=True) for i in range(2))
        self.norm = nn.LayerNorm(out)
        self.norm1, self.norm2 = nn.LayerNorm(out), nn.LayerNorm(out)
        self.attn = nn.MultiheadAttention(out, attention, batch_first=True) if attention else None
        self.up, self.down = nn.Linear(out, 6), nn.Linear(6, out)
        self.scale1, self.scale2 = nn.Parameter(torch.rand(out)), nn.Parameter(torch.rand(out))
        self.dense = nn.Linear(out, dense) if dense else None
        end = dense or out
        self.gates = nn.ParameterList(nn.Parameter(torch.rand(1) + 0.5) for _ in range(experts))
        self.eup = nn.ModuleList(nn.Linear(end, 7) for _ in range(experts))
        self.edown = nn.ModuleList(nn.Linear(7, end) for _ in range(experts))
        self.last = nn.LayerNorm(end)
        self.heads = nn.ModuleList(nn.Linear(end, n) for n in heads)
        with torch.no_grad():  # So that the labels depend on the characters around.
            for name, value in self.named_parameters():
                if "weight_" in name or name == "scale1":
                    value.mul_(4)
                if name.startswith("heads") and name.endswith("bias"):
                    value.zero_()

    def forward(self, ids):
        x = first = self.embed(ids)
        for layer in self.rnn:
            x = layer(x)[0]
            if self.kind == "lstm":
                x = x[..., : x.shape[-1] // 2] + x[..., x.shape[-1] // 2 :]
        if self.kind == "gru":
            x = self.norm(x + first)
        if self.attention:
            y = self.norm1(x)
            x = x + self.scale1 * self.attn(y, y, y, need_weights=False)[0]
            x = x + self.scale2 * self.down(nn.functional.gelu(self.up(self.norm2(x))))
        if self.dense:
            x = self.dense(x)
        if self.experts:
            x = sum(d(nn.functional.gelu(u(x * g))) for g, u, d in zip(self.gates, self.eup, self.edown)) / self.experts
            x = self.last(x)
        return torch.cat([h(x) for h in self.heads], -1)

    def write(self, w):
        def pair(name, module, matrix=False):
            w.tensor(f"{name}.weight", module.weight.detach().numpy(), matrix=matrix)
            w.tensor(f"{name}.bias", module.bias.detach().numpy())

        w.tensor("embed.weight", self.embed.weight.detach().numpy())
        for i, layer in enumerate(self.rnn):
            for name, suffix in (("fwd", ""), ("bwd", "_reverse")):
                x, h, bx, bh = (getattr(layer, f"{p}_l0{suffix}").detach().numpy() for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
                w.tensor(f"rnn.{i}.{name}.wx", x)
                w.tensor(f"rnn.{i}.{name}.wh", h.T)
                w.tensor(f"rnn.{i}.{name}.bx", bx + bh if self.kind == "lstm" else bx)
                if self.kind == "gru":
                    w.tensor(f"rnn.{i}.{name}.bh", bh)
        if self.kind == "gru":
            pair("norm", self.norm)
        if self.attention:
            pair("attn.0.norm1", self.norm1)
            pair("attn.0.norm2", self.norm2)
            w.tensor("attn.0.qkv.weight", self.attn.in_proj_weight.detach().numpy())
            w.tensor("attn.0.qkv.bias", self.attn.in_proj_bias.detach().numpy())
            pair("attn.0.out", self.attn.out_proj)
            pair("attn.0.up", self.up)
            pair("attn.0.down", self.down)
            w.tensor("attn.0.scale1", self.scale1.detach().numpy())
            w.tensor("attn.0.scale2", self.scale2.detach().numpy())
        if self.dense:
            pair("dense", self.dense)
        if self.experts:
            convert.feed_forward(w, [
                (g.detach().numpy(), *(t.detach().numpy() for m in (u, d) for t in (m.weight, m.bias)))
                for g, u, d in zip(self.gates, self.eup, self.edown)
            ])
            pair("head_norm", self.last)


def windows(n, window, overlap, ends, spaces):
    """(start, end, first character that is taken, one past the last)"""
    if n <= window:
        return [(0, n, 0, n)]
    if overlap:
        starts = list(range(0, n - window, window - overlap)) + [n - window]
        cuts = [0] + [(b + a + window) // 2 for a, b in zip(starts, starts[1:])] + [n]
        return [(s, s + window, a, b) for s, a, b in zip(starts, cuts, cuts[1:])]
    out, begin = [], 0
    while begin < n:
        end = min(n, begin + window)
        if end < n:
            end = max([i + 1 for i in range(begin, end) if ends[i]] or [i + 1 for i in range(begin, end) if spaces[i]] or [end])
        out.append((begin, end, begin, end))
        begin = end
    return out


def restore(model, text, ids, unknown, spaces, heads, window, overlap):
    """Only for text without marks."""
    seen = [i for i, c in enumerate(text) if ord(c) not in SKIP]
    if spaces:
        seen = [i for k, i in enumerate(seen) if text[i] not in spaces or (k and text[seen[k - 1]] not in spaces)]
        while seen and text[seen[-1]] in spaces:
            seen.pop()
    row = [ids.get(text[i], unknown) for i in seen]
    scores = np.zeros((len(row), sum(len(h[1]) for h in heads)))
    for a, b, first, last in windows(len(row), window, overlap, [text[i] in ".!?\n" for i in seen], [text[i] in spaces for i in seen]):
        scores[first:last] = model(torch.tensor([row[a:b]]))[0].detach().numpy()[first - a : last - a]
    out, at = list(text), 0
    for _, labels, letters in heads:
        for k, i in enumerate(seen):
            if text[i] in letters:
                out[i] += labels[int(scores[k, at : at + len(labels)].argmax())]
        at += len(labels)
    return "".join(c[0] + "".join(sorted(c[1:], key=unicodedata.combining)) for c in out)


def literal(text):
    return '"' + "".join(c if " " <= c <= "~" and c not in '"\\' else "".join(f"\\{b:03o}" for b in c.encode()) for c in text) + '"'


def emit(out, name, model, header, spaces, heads, window, overlap, unknown, ids, text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.gguf"
        source = Path(folder) / "source"
        source.write_bytes(b"")
        w = convert.Writer(str(path), convert.F32)
        w.header(name="fixture", author="CrispEmbed", licence="MIT", url="", language="xx", source=source,
                 window=window, overlap=overlap, unknown_id=unknown, **header)
        w.characters(ids, SKIP, set(map(ord, spaces)))
        w.heads(heads)
        model.write(w)
        for (head, _, _), module in zip(heads, model.heads):
            w.tensor(f"head.{head}.weight", module.weight.detach().numpy())
            w.tensor(f"head.{head}.bias", module.bias.detach().numpy())
        w.close()
        data = path.read_bytes()
    out.append(f"static const unsigned char {name}_model[] = {{")
    out += ["    " + " ".join(f"{b}," for b in data[i : i + 24]) for i in range(0, len(data), 24)]
    out.append("};")
    row = [1, 2, 3, 0, 1, 1, 2]
    scores = model(torch.tensor([row]))[0].detach().numpy().ravel()
    assert all(math.isfinite(s) for s in scores)
    out.append(f"static const int32_t {name}_ids[] = {{ " + ", ".join(map(str, row)) + " };")
    out.append(f"static const float {name}_scores[] = {{")
    out += ["    " + " ".join(f"{s:.8g}f," if "." in f"{s:.8g}" else f"{s:.8g}.0f," for s in scores[i : i + 8]) for i in range(0, len(scores), 8)]
    out.append("};")
    marked = restore(model, text, ids, unknown, spaces, heads, window, overlap)
    assert "".join(c for c in marked if c not in MARKS) == text
    whole = restore(model, text, ids, unknown, spaces, heads, 10**6, 0)
    assert marked != whole, "the windows make no difference"
    print(name, len(data), "bytes;", marked)
    out.append(f"static const char {name}_text[] = {literal(text)};")
    out.append(f"static const char {name}_marked[] = {literal(marked)};")
    out.append("")


def main():
    torch.manual_seed(7)
    ids = {"a": 1, "b": 2, "c": 3, " ": 4, ".": 5}
    out = [
        "// Written by tools/diacritics/make_fixture.py. Do not edit.",
        "// Two tiny random models, and what PyTorch and Python make of them.",
        "#pragma once", "", "#include <cstdint>", "", "// clang-format off",
    ]
    text = "ab ca. bcab x aab c\u200dba, cab  abc bba. accb a cab bca abca bb"
    heads = [("above", ["", ACUTE, DIAERESIS], "abc"), ("below", ["", DOT], "bc")]
    model = Tagger("lstm", 6, 4, 9, 0, 0, 6, [3, 2])
    header = {"rnn.kind": "lstm", "rnn.layers": 2, "rnn.merge": "sum"}
    emit(out, "lstm", model, header, "", heads, 12, 6, 0, ids, text)
    heads = [("marks", ["", ACUTE, DIAERESIS, DOT, DOT + ACUTE, CEDILLA + DIAERESIS], "abc")]
    model = Tagger("gru", 6, 8, 4, 2, 2, 0, [6])
    header = {"rnn.kind": "gru", "rnn.layers": 2, "rnn.merge": "concat", "residual": True,
              "attention_layers": 1, "attention_heads": 2}
    emit(out, "gru", model, header, " \n", heads, 16, 0, 0, ids, "  " + text + "\n\nabc ")
    out[-1] = "// clang-format on"
    (ROOT / "tests/diacritizer_fixture.h").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
