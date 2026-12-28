#!/usr/bin/env python3
"""Convert an Eynollah segmentation or line OCR model to CrispEmbed GGUF.

Eynollah (https://github.com/qurator-spk/eynollah) publishes its v0.9.1 models at
https://zenodo.org/records/21381102 under CC BY 4.0. Two kinds are supported:

  * segmentation, ResNet50 + transformer + U-Net, as published in ONNX
      modelens_textline_0_1__2_4_16092024.onnx     text lines
      modelens_e_l_all_sp_0_1_2_3_4_171024.onnx    main regions
  * CNN-RNN line OCR, as published in a TensorFlow SavedModel folder
      model_eynollah_ocr_cnnrnn_20250930/          (needs tensorflow)

Usage:
  python models/convert-eynollah-to-gguf.py --input MODEL --output OUT.gguf [--outtype f16|f32]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np

SEG_ROLES = {
    "modelens_textline_0_1__2_4_16092024": ("textline", ["background", "textline", "boundary"]),
    "modelens_e_l_all_sp_0_1_2_3_4_171024": (
        "regions", ["background", "text", "image", "separator", "boundary"]),
}
LICENSE = "CC-BY-4.0"
ATTRIBUTION = "Eynollah, Qurator / Staatsbibliothek zu Berlin, https://zenodo.org/records/21381102"


class Writer:
    def __init__(self, path: Path, arch: str, name: str, outtype: str):
        self.w = gguf.GGUFWriter(str(path), arch)
        self.w.add_name(name)
        self.w.add_license(LICENSE)
        self.w.add_string("general.attribution", ATTRIBUTION)
        self.f16 = outtype == "f16"
        self.w.add_file_type(1 if self.f16 else 0)
        self.count = 0

    def add(self, name: str, value: np.ndarray) -> None:
        value = np.ascontiguousarray(value, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"{name}: non-finite weight")
        # Matrices and kernels may be halves. Biases, norms and positions stay F32.
        if self.f16 and value.ndim >= 2 and name.endswith(".weight"):
            half = value.astype(np.float16)
            if not np.isfinite(half).all():
                raise ValueError(f"{name}: does not fit F16")
            value = half
        self.w.add_tensor(name, value)
        self.count += 1

    def close(self) -> None:
        self.w.write_header_to_file()
        self.w.write_kv_data_to_file()
        self.w.write_tensors_to_file()
        self.w.close()


def fold_bn(gamma, beta, mean, var, eps):
    scale = gamma / np.sqrt(var + eps)
    return scale, beta - mean * scale


# ---------------------------------------------------------------- segmentation

def convert_segmentation(source: Path, out: Path, outtype: str) -> int:
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(source)).graph
    init = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def owner(node) -> str:
        """Name of the first original attention layer that uses this fused node's result."""
        queue, seen = [node], set()
        while queue:
            cur = queue.pop(0)
            match = re.search(r"multi_head_attention(?:_(\d+))?/(query|key|value|attention_output)/", cur.name)
            if match:
                return f"vit.{int(match[1] or 0)}.{match[2]}"
            for o in cur.output:
                for nxt in consumers.get(o, []):
                    if id(nxt) not in seen:
                        seen.add(id(nxt))
                        queue.append(nxt)
        raise ValueError(f"no attention layer uses {node.name}")

    def find(pattern: str) -> np.ndarray:
        hits = [k for k in init if re.search(pattern, k)]
        if len(hits) != 1:
            raise ValueError(f"{pattern}: expected one tensor, found {hits}")
        return init[hits[0]]

    producers = {o: n for n in graph.node for o in n.output}

    def constant(name: str) -> np.ndarray | None:
        """The initializer behind an input, through a reshape of a folded constant."""
        while name not in init and name in producers and producers[name].op_type == "Reshape":
            name = producers[name].input[0]
        return init.get(name)

    tensors: dict[str, np.ndarray] = {}
    decoder = 0
    in_decoder = False
    for node in graph.node:
        if node.op_type == "Conv":
            weight = init[node.input[1]]
            bias = init[node.input[2]]
            match = re.search(r"res(\d)([a-f])_branch(1|2[abc])/", node.name)
            if match:
                name = f"enc.{match[1]}{match[2]}.{match[3]}"
            elif weight.shape[1:] == (3, 7, 7):
                name = "enc.conv1"
            else:
                name, in_decoder = f"dec.{decoder}", True
                decoder += 1
            tensors[name + ".weight"], tensors[name + ".bias"] = weight, bias
        elif node.op_type == "BatchNormalization":
            eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
            scale, offset = fold_bn(*(init[n] for n in node.input[1:5]), eps)
            tensors["enc.bn1.scale"], tensors["enc.bn1.offset"] = scale, offset
        elif node.op_type == "Gemm":
            attrs = {a.name: a for a in node.attribute}
            weight = constant(node.input[1])
            if weight is not None and "transB" in attrs and attrs["transB"].i == 1:
                # query, key, value: [heads * head_dim, dim]
                # attention_output:  [1, 1, 1, dim, heads, head_dim]
                if weight.ndim == 6:
                    weight = weight.reshape(weight.shape[3], -1)
                tensors[owner(node) + ".weight"] = weight
    if decoder != 7 or not in_decoder:
        raise ValueError(f"expected 7 decoder convolutions, found {decoder}")

    tensors["vit.patch.weight"] = find(r"encode_patches/dense/Tensordot/ReadVariableOp").T
    tensors["vit.patch.bias"] = find(r"encode_patches/dense/BiasAdd/ReadVariableOp")
    positions = [v for k, v in init.items() if "encode_patches" in k and v.ndim in (2, 3)
                 and v.shape[-1] == 64 and v.shape[-2] != 2048]
    if len(positions) != 1:
        raise ValueError(f"expected one position table, found {[p.shape for p in positions]}")
    tensors["vit.pos"] = positions[0].reshape(-1, 64)

    layers = sum(1 for k in tensors if re.fullmatch(r"vit\.\d+\.query\.weight", k))
    for i in range(layers):
        mha = "multi_head_attention" + (f"_{i}" if i else "")
        for part in ("query", "key", "value"):
            tensors[f"vit.{i}.{part}.bias"] = find(rf"/{mha}/{part}/add/ReadVariableOp").reshape(-1)
        tensors[f"vit.{i}.attention_output.bias"] = find(
            rf"/{mha}/attention_output/add/ReadVariableOp").reshape(-1)
        for j in (0, 1):
            k = 2 * i + j
            norm = "layer_normalization" + (f"_{k}" if k else "")
            tensors[f"vit.{i}.norm{j + 1}.scale"] = find(rf"/{norm}/batchnorm/mul/ReadVariableOp").reshape(-1)
            tensors[f"vit.{i}.norm{j + 1}.bias"] = find(rf"/{norm}/batchnorm/ReadVariableOp").reshape(-1)
            tensors[f"vit.{i}.fc{j + 1}.weight"] = find(rf"/dense_{k + 1}/Tensordot/ReadVariableOp").T
            tensors[f"vit.{i}.fc{j + 1}.bias"] = find(rf"/dense_{k + 1}/BiasAdd/ReadVariableOp")

    shape = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    height, width, classes = shape[1], shape[2], tensors["dec.6.weight"].shape[0]
    if tensors["vit.pos"].shape[0] != (height // 32) * (width // 32):
        raise ValueError("position table does not match the input size")
    role, names = SEG_ROLES.get(source.stem, ("custom", [str(i) for i in range(classes)]))
    if len(names) != classes:
        raise ValueError(f"{source.stem}: {classes} classes, expected {names}")

    writer = Writer(out, "eynollah_seg", source.stem, outtype)
    for key, value in (("input_height", height), ("input_width", width), ("n_classes", classes),
                       ("n_layer", layers), ("n_head", 6)):
        writer.w.add_uint32(f"eynollah_seg.{key}", value)
    writer.w.add_string("eynollah_seg.role", role)
    writer.w.add_array("eynollah_seg.classes", names)
    for name, value in tensors.items():
        writer.add(name, value)
    writer.close()
    return writer.count


# ------------------------------------------------------------------- line OCR

def convert_ocr(source: Path, out: Path, outtype: str) -> int:
    import tensorflow as tf

    v = {x.name.split(":")[0]: x.numpy() for x in tf.saved_model.load(str(source)).variables}
    text = (source / "keras_metadata.pb").read_bytes().decode("utf-8", "ignore")
    vocabularies = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r'"vocabulary":\s*(?=\[)', text):
        vocabularies.append(decoder.raw_decode(text, match.end())[0])
    if not vocabularies or any(x != vocabularies[0] for x in vocabularies):
        raise ValueError("the SavedModel must hold one vocabulary")
    vocab = vocabularies[0]
    classes = v["dense2/bias"].shape[0]
    # Training reserves two classes after the vocabulary; the last one is the CTC blank.
    if vocab[0] != "[UNK]" or len(vocab) != classes - 2:
        raise ValueError(f"{len(vocab)} characters for {classes} classes")

    writer = Writer(out, "eynollah_ocr", source.name, outtype)
    for key, value in (("input_height", 32), ("input_width", 512), ("n_classes", classes),
                       ("hidden", v["bidirectional/forward_lstm/lstm_cell/bias"].shape[0] // 4),
                       ("out_steps", v["conv1d/bias"].shape[0])):
        writer.w.add_uint32(f"eynollah_ocr.{key}", value)
    writer.w.add_array("tokenizer.ggml.tokens", vocab)
    for i in range(8):
        src = "conv2d" + (f"_{i}" if i else "")
        scale, offset = fold_bn(*(v[f"bn{i + 1}/{p}"] for p in ("gamma", "beta", "moving_mean", "moving_variance")),
                                1e-3)
        # The norm after each convolution is a per-channel scale and offset.
        kernel = v[src + "/kernel"].transpose(3, 2, 0, 1) * scale[:, None, None, None]
        writer.add(f"conv.{i}.weight", kernel)
        writer.add(f"conv.{i}.bias", v[src + "/bias"] * scale + offset)
    for i in range(4):
        base = "bidirectional" + (f"_{i}" if i else "")
        cell = "lstm" + (f"_{i}" if i else "")
        for direction, short in (("forward", "fwd"), ("backward", "bwd")):
            p = f"{base}/{direction}_{cell}/lstm_cell/"
            writer.add(f"lstm.{i}.{short}.input.weight", v[p + "kernel"].T)
            writer.add(f"lstm.{i}.{short}.hidden.weight", v[p + "recurrent_kernel"].T)
            writer.add(f"lstm.{i}.{short}.bias", v[p + "bias"])
    writer.add("steps.weight", v["conv1d/kernel"][0].T)
    writer.add("steps.bias", v["conv1d/bias"])
    scale, offset = fold_bn(*(v[f"bn9/{p}"] for p in ("gamma", "beta", "moving_mean", "moving_variance")), 1e-3)
    writer.add("norm.scale", scale)
    writer.add("norm.offset", offset)
    writer.add("head.weight", v["dense2/kernel"].T)
    writer.add("head.bias", v["dense2/bias"])
    writer.close()
    return writer.count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outtype", choices=("f16", "f32"), default="f16")
    args = parser.parse_args()
    convert = convert_ocr if args.input.is_dir() else convert_segmentation
    count = convert(args.input, args.output, args.outtype)
    print(f"{args.output}: {count} tensors, {args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
