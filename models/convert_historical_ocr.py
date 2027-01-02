"""Convert pinned historical line recognizers to native CrispEmbed GGUF."""
import argparse

import gguf
import numpy as np
from onnx import numpy_helper

from historical_ocr_reference import CHECKSUMS, finish, labels, load_pinned


def pp_weights(nodes, weights):
    """Fold exported Conv/BN and the two residual depthwise branches."""
    out = {}

    def put(name, weight, bias):
        out["rec." + name + ".weight"] = weight.reshape(weight.shape[0], -1) if weight.ndim == 4 else weight
        out["rec." + name + ".bias"] = bias.reshape(-1)

    def fuse(idx, w, b=0):
        scale, offset, mean, var = [weights[x] for x in nodes[idx].input[1:]]
        mult = scale / np.sqrt(var + 1e-5)
        return w * mult[:, None, None, None], offset + (b - mean) * mult

    def conv(idx):
        return weights[nodes[idx].input[1]]

    for idx, name in zip((0, 3, 6, 16, 19), ("stem1", "stem2a", "stem2b", "stem3", "stem4")):
        put(f"bb.stem.{name}.conv", *fuse(idx + 1, conv(idx)))

    stages = ((22,), (54, 74), (94, 106, 138, 158, 190, 210, 242), (262, 274, 306))
    for stage, starts in enumerate(stages):
        for block, idx in enumerate(starts):
            prefix = f"bb.blk.{stage}.b.{block}."
            w, b = fuse(idx + 1, conv(idx))
            if idx in (94, 262):
                idx += 2
            else:
                w[:, :, 1:2, 1:2] += conv(idx + 2) + 1
                w, b = fuse(idx + 7, w, b)
                idx += 8
            put(prefix + "dw", w, b)
            if nodes[idx].op_type == "ReduceMean":
                for j, k in enumerate((idx + 2, idx + 6), 1):
                    put(prefix + f"se{j}", conv(k), weights[nodes[k + 1].input[1]])
                idx += 12
            put(prefix + "cm1", *fuse(idx + 1, conv(idx)))
            put(prefix + "cm2", *fuse(idx + 9, conv(idx + 8)))

    for i, idx in enumerate((327, 331, 335)):
        put(f"head.encoder.conv_block.{i}.conv", *fuse(idx + 1, conv(idx)))
    for i in range(5):
        name = f"svtr_block.{i // 2}.layer_norm{i % 2 + 1}" if i < 4 else "norm"
        put("head.encoder." + name, weights[f"helper.reshape.{2*i}"], weights[f"helper.reshape.{2*i+1}"])
    names = ("self_attn.qkv", "self_attn.projection", "mlp.fc1", "mlp.fc2")
    for i in range(9):
        name = f"head.encoder.svtr_block.{i // 4}.{names[i % 4]}" if i < 8 else "head.head"
        put(name, weights[f"linear_{i}.w_0"].T, weights[f"linear_{i}.b_0"])
    return out


def pg_weights(nodes, weights):
    out = {}
    for node in nodes:
        if node.op_type == "Cast" and node.input[0] in weights:
            weights[node.output[0]] = weights[node.input[0]]
    def pair(name, idx, linear=False):
        w = weights[nodes[idx].input[1]]
        if linear:
            w = w.T
            b = weights[nodes[idx + 1].input[0]]
        else:
            b = weights[nodes[idx].input[2]]
        out[name + ".weight"] = w
        out[name + ".bias"] = b
    for i in range(4):
        for j, offset in enumerate((68, 77, 86)):
            pair(f"cnn.{i}.{j}", offset + 20 * i)
    pair("collapse", 148)
    pair("pos.dw", 159)
    pair("pos.proj", 168)
    out["pos.proj.weight"] = out["pos.proj.weight"][:, :, 0]
    for i in range(6):
        for name, idx in (("norm1", 177), ("qkv", 178), ("proj", 252),
                          ("norm2", 255), ("fc1", 256), ("fc2", 266),
                          ("norm3", 269), ("gate", 270), ("dw", 289),
                          ("norm4", 291), ("out", 294)):
            pair(f"blk.{i}.{name}", idx + 120*i, nodes[idx].op_type == "MatMul")
    pair("norm", 897)
    pair("head", 898, True)
    return out


def convert(key, fp32):
    model = load_pinned(key)
    weights = {x.name: numpy_helper.to_array(x).astype(np.float32) for x in model.graph.initializer}
    pg = key == "pg"
    tensors = (pg_weights if pg else pp_weights)(model.graph.node, weights)
    tokens = labels(key)
    classes = tensors["head.bias" if pg else "rec.head.head.bias"].size
    if len(tokens) + 1 != classes:
        raise ValueError(f"{key}: {len(tokens)} labels for {classes} classes")
    path = key + ("-f32.gguf" if fp32 else "-f16.gguf")
    arch = "pgocr" if pg else "ppocrv6"
    writer = gguf.GGUFWriter(path, arch=arch)
    writer.add_string("general.name", "historical-ocr-" + key)
    writer.add_string("general.source", "loay/pg-ocr-greek-v1" if pg else "cruziii/ppocr-historical-ocr-onnx")
    writer.add_array("tokenizer.ggml.tokens", tokens)
    writer.add_uint32(arch + ".vocab_size", classes)
    writer.add_uint32(arch + ".input_height", 80 if pg else 48)
    if not pg:
        writer.add_string("ppocrv6.kind", "rec")
        writer.add_string("ppocrv6.variant", "small")
        writer.add_uint32("ppocrv6.fused_batch_norm", 1)
        writer.add_uint32("ppocrv6.input_width", 320)
        writer.add_uint32("ppocrv6.hidden_size", 120)
    for name, val in tensors.items():
        sensitive = name.startswith(("rec.head.", "head.")) or val.ndim == 1
        dtype = np.float32 if sensitive or fp32 else np.float16
        writer.add_tensor(name, np.ascontiguousarray(val, dtype=dtype))
    finish(writer)
    print(path, len(tensors), classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CHECKSUMS)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    for model_key in args.models:
        convert(model_key, args.fp32)
