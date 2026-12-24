#!/usr/bin/env python3
"""Convert published character diacritizers to the CrispEmbed diacritizer GGUF.

    python models/convert-diacritizer-to-gguf.py nakdimon Nakdimon.onnx hebrew.json out.gguf
    python models/convert-diacritizer-to-gguf.py ichkil model.onnx config.json out.gguf

nakdimon: elazarg/nakdimon 2.0.0 (MIT). hebrew.json is spec/hebrew.json there;
          the model card Nakdimon.onnx.json must lie beside the model.
ichkil:   ichkil/ichkil v0.3.0 on Hugging Face (MIT).

Needs numpy, onnx and gguf. The format is described in docs/diacritizer-format.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import gguf
import numpy as np
import onnx
from onnx import numpy_helper

ARCH = "diacritizer"
F32, F16, Q8 = "f32", "f16", "q8_0"


class Writer:
    def __init__(self, path: str, kind: str) -> None:
        self.gguf = gguf.GGUFWriter(path, ARCH)
        self.kind = kind
        self.smaller = 0

    def tensor(self, name: str, value: np.ndarray, matrix: bool = False) -> None:
        """Only the factors of plain matrix products are stored smaller."""
        value = np.ascontiguousarray(value, dtype=np.float32)
        if matrix and self.kind == F16:
            self.gguf.add_tensor(name, value.astype(np.float16))
            self.smaller += 1
        elif matrix and self.kind == Q8 and value.shape[-1] % 32 == 0:
            q8 = gguf.GGMLQuantizationType.Q8_0
            self.gguf.add_tensor(name, gguf.quants.quantize(value, q8), raw_dtype=q8)
            self.smaller += 1
        else:
            self.gguf.add_tensor(name, value)

    def header(self, *, name, author, licence, url, language, source, **values) -> None:
        g = self.gguf
        g.add_name(name)
        g.add_author(author)
        g.add_license(licence)
        g.add_url(url)
        g.add_string(f"{ARCH}.source_sha256", hashlib.sha256(Path(source).read_bytes()).hexdigest())
        g.add_uint32(f"{ARCH}.version", 1)
        g.add_string(f"{ARCH}.language", language)
        g.add_file_type({F32: 0, F16: 1, Q8: 7}[self.kind])
        for key, value in values.items():
            if isinstance(value, bool):
                g.add_bool(f"{ARCH}.{key}", value)
            elif isinstance(value, int):
                g.add_uint32(f"{ARCH}.{key}", value)
            else:
                g.add_string(f"{ARCH}.{key}", value)

    def characters(self, ids: dict[str, int], skip: set[int], spaces: set[int] = frozenset()) -> None:
        """ids: what the model sees for a character. skip: characters it never sees."""
        pairs = sorted((ord(c), i) for c, i in ids.items() if ord(c) not in skip)
        self.gguf.add_array(f"{ARCH}.char.codepoints", [c for c, _ in pairs])
        self.gguf.add_array(f"{ARCH}.char.ids", [i for _, i in pairs])
        self.gguf.add_array(f"{ARCH}.char.skip", sorted(skip))
        if spaces:
            self.gguf.add_array(f"{ARCH}.char.spaces", sorted(spaces))

    def heads(self, heads: list[tuple[str, list[str], str]]) -> None:
        """Name, marks of each label, and the letters that the head is asked for."""
        self.gguf.add_array(f"{ARCH}.heads", [h[0] for h in heads])
        for name, labels, letters in heads:
            self.gguf.add_array(f"{ARCH}.head.{name}.labels", labels)
            self.gguf.add_array(f"{ARCH}.head.{name}.letters", sorted(map(ord, letters)))

    def close(self) -> None:
        if self.kind != F32 and not self.smaller:
            sys.exit(f"no matrix of this model can be stored as {self.kind}")
        self.gguf.write_header_to_file()
        self.gguf.write_kv_data_to_file()
        self.gguf.write_tensors_to_file()
        self.gguf.close()


def load(path: str):
    model = onnx.load(path)
    weights = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    return model.graph, weights


def recurrent(w: Writer, layer: int, kind: str, node, weights) -> None:
    """ONNX has the gates as i o f c (LSTM) and z r h (GRU). Here: i f c o and r z h.

    wx multiplies the input. wh is stored with one row for each hidden unit, so
    that the runtime adds up rows, and in full precision.
    """
    x, h, b = (weights[node.input[i]] for i in (1, 2, 3))
    order = {"lstm": [0, 2, 3, 1], "gru": [1, 0, 2]}[kind]
    size = h.shape[2]
    gates = len(order)
    if kind == "gru":
        flags = {a.name: a.i for a in node.attribute}
        assert flags.get("linear_before_reset") == 1, "only the GRU of PyTorch is supported"
    for d, direction in enumerate(("fwd", "bwd")):
        pick = lambda m: np.concatenate([m[g * size : (g + 1) * size] for g in order])  # noqa: E731
        name = f"rnn.{layer}.{direction}"
        w.tensor(f"{name}.wx", pick(x[d]), matrix=True)
        w.tensor(f"{name}.wh", pick(h[d]).T)
        bx, bh = b[d][: gates * size], b[d][gates * size :]
        if kind == "lstm":
            w.tensor(f"{name}.bx", pick(bx) + pick(bh))
        else:
            w.tensor(f"{name}.bx", pick(bx))
            w.tensor(f"{name}.bh", pick(bh))


def matrix_of(graph, weights, bias: str) -> np.ndarray:
    """The factor of the product to which [bias] is added, transposed to (out, in)."""
    add = next(n for n in graph.node if n.op_type == "Add" and bias in n.input)
    product = next(i for i in add.input if i != bias)
    node = next(n for n in graph.node if product in n.output)
    assert node.op_type == "MatMul", node.op_type
    return weights[node.input[1]].T


def linear(w: Writer, graph, weights, name: str, bias: str, matrix: bool = True) -> None:
    w.tensor(f"{name}.weight", matrix_of(graph, weights, bias), matrix=matrix)
    w.tensor(f"{name}.bias", weights[bias])


def feed_forward(w: Writer, experts) -> None:
    """Experts are down(gelu(up(gate * x))), and their mean is taken. That is one wide layer."""
    gates, ups, up_biases, downs, down_biases = zip(*experts)
    w.tensor("ff.up.weight", np.concatenate([g * u for g, u in zip(gates, ups)]), matrix=True)
    w.tensor("ff.up.bias", np.concatenate(up_biases))
    w.tensor("ff.down.weight", np.concatenate(downs, axis=1) / len(experts), matrix=True)
    w.tensor("ff.down.bias", sum(down_biases) / len(experts))


def nakdimon(a) -> None:
    graph, weights = load(a.model)
    spec = json.loads(Path(a.config).read_text(encoding="utf-8"))
    card = json.loads(Path(a.model + ".json").read_text(encoding="utf-8"))
    assert card["config"]["architecture"] == "bilstm" and not card["pad_to_window"]
    assert card["sha256"] == hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
    inventory = spec["inventories"][card["inventory"]]

    w = Writer(a.out, a.type)
    w.header(
        name="Nakdimon 2.0.0", author="Elazar Gershuni, Yuval Pinter", licence="MIT",
        url="https://github.com/elazarg/nakdimon", language="he", source=a.model,
        **{"rnn.kind": "lstm", "rnn.layers": card["config"]["n_layers"], "rnn.merge": "sum"},
        window=card["window"], overlap=card["overlap"], unknown_id=inventory["letters"].index("O"),
    )
    encode = {c: i for i, c in enumerate(inventory["letters"])}
    normal = spec["normalization"]
    ids = {c: encode[c] for c in normal["pass_through"]}
    ids |= {c: encode[to] for c, to in normal["map"].items()}
    ids |= {c: encode["5"] for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c) == "Nd"}
    # The original reads accents as foreign letters. Here they are kept from the model.
    marks = {c for c in range(0x591, 0x5C8) if unicodedata.combining(chr(c))}
    w.characters(ids, marks | set(map(ord, spec["text_cleanup"]["strip"])))
    rafe = spec["decomposition"]["rafe"]
    w.heads([
        (head, [m.replace(rafe, "") for m in inventory[head]["decode"]], spec["decomposition"][f"can_{head}"])
        for head in ("niqqud", "dagesh", "sin")
    ])

    w.tensor("embed.weight", weights["embed.weight"])
    for i, node in enumerate(n for n in graph.node if n.op_type == "LSTM"):
        recurrent(w, i, "lstm", node, weights)
    linear(w, graph, weights, "dense", "dense.bias")
    for head, short in (("niqqud", "n"), ("dagesh", "d"), ("sin", "s")):
        linear(w, graph, weights, f"head.{head}", f"head_{short}.bias", matrix=False)
    w.close()


def attention_heads(graph) -> int:
    """The configuration does not name them, but the graph divides the width by them."""
    width = next(n for n in graph.node if n.op_type == "Div")
    assert "attn_blocks.0" in width.input[0], width.input
    node = next(n for n in graph.node if width.input[1] in n.output)
    return int(numpy_helper.to_array(node.attribute[0].t))


def ichkil(a) -> None:
    graph, weights = load(a.model)
    config = json.loads(Path(a.config).read_text(encoding="utf-8"))
    assert config["version"].startswith("0.3.") and config["num_tags"] == 16
    assert config["sha256"] == hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
    count = lambda prefix: len({n.split(".")[2] for n in weights if n.startswith(f"model.{prefix}.")})  # noqa: E731
    rnn = [n for n in graph.node if n.op_type == "GRU"]

    w = Writer(a.out, a.type)
    w.header(
        name="Ichkil 0.3.0", author="Maaouia BenHamed", licence="MIT",
        url="https://huggingface.co/ichkil/ichkil", language="ar", source=a.model,
        **{"rnn.kind": "gru", "rnn.layers": len(rnn), "rnn.merge": "concat"},
        residual=True, window=config["max_seq_len"], overlap=0, unknown_id=config["sym2id"]["<unk>"],
        attention_layers=count("attn_blocks"), attention_heads=attention_heads(graph),
    )
    letters = "".join(map(chr, [*range(0x621, 0x63B), *range(0x641, 0x64B)]))
    ids = {c: i for c, i in config["sym2id"].items() if len(c) == 1}
    variants = {"\u0671": "\u0627", "\u06cc": "\u064a", "\u06a9": "\u0643", "\u06c1": "\u0647"}
    ids |= {c: ids[to] for c, to in variants.items()}
    spaces = {c for c in range(sys.maxunicode + 1) if chr(c).isspace()}
    ids |= {chr(c): ids[" "] for c in spaces}
    skip = {*range(0x610, 0x61B), *range(0x64B, 0x660), 0x670, *range(0x6D6, 0x6EE)}
    skip |= {0x640, *range(0x200B, 0x2010), 0xFEFF}
    w.characters(ids, skip, spaces)
    a_, u, i_, o, s, an, un, in_ = "\u064e\u064f\u0650\u0652\u0651\u064b\u064c\u064d"
    labels = ["", "", a_, u, i_, o, s, s + a_, s + u, s + i_, an, un, in_, s + an, s + un, s + in_]
    w.heads([("marks", labels, letters + "".join(variants))])

    w.tensor("embed.weight", weights["model.embedding.weight"])
    for i, node in enumerate(rnn):
        recurrent(w, i, "gru", node, weights)

    def norm(name: str, source: str) -> None:
        w.tensor(f"{name}.weight", weights[f"model.{source}.weight"])
        w.tensor(f"{name}.bias", weights[f"model.{source}.bias"])

    norm("norm", "context_norm")
    for i in range(count("attn_blocks")):
        to, of = f"attn.{i}", f"attn_blocks.{i}"
        norm(f"{to}.norm1", f"{of}.norm1")
        norm(f"{to}.norm2", f"{of}.norm2")
        linear(w, graph, weights, f"{to}.qkv", f"model.{of}.attn.in_proj_bias")
        linear(w, graph, weights, f"{to}.out", f"model.{of}.attn.out_proj.bias")
        linear(w, graph, weights, f"{to}.up", f"model.{of}.ff.0.bias")
        linear(w, graph, weights, f"{to}.down", f"model.{of}.ff.3.bias")
        w.tensor(f"{to}.scale1", weights[f"model.{of}.scale1"])
        w.tensor(f"{to}.scale2", weights[f"model.{of}.scale2"])
    feed_forward(w, [
        (weights[f"{e}.gate"], *(x for fc in ("fc1", "fc2") for x in (matrix_of(graph, weights, f"{e}.{fc}.bias"), weights[f"{e}.{fc}.bias"])))
        for e in (f"model.experts.{i}" for i in range(count("experts")))
    ])
    norm("head_norm", "feature_norm")
    linear(w, graph, weights, "head.marks", "model.classifier.bias", matrix=False)
    w.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", choices=("nakdimon", "ichkil"))
    p.add_argument("model")
    p.add_argument("config")
    p.add_argument("out")
    p.add_argument("--type", choices=(F32, F16, Q8), default=F32)
    a = p.parse_args()
    {"nakdimon": nakdimon, "ichkil": ichkil}[a.source](a)
    print(f"{a.out}: {Path(a.out).stat().st_size} bytes, sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
