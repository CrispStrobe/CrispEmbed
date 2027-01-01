#!/usr/bin/env python3
"""Convert the pinned Salamanca CANINE boundary classifier and bake source activations."""

import argparse
import json
from pathlib import Path
import sys
import unicodedata

import gguf
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import salamanca_canine as source


ARCH = "salamanca_canine"
HIDDEN = 768
LAYERS = 12
BLOCKS = [
    ("initial", "initial_char_encoder.layer.0"),
    *((f"molecule.{i}", f"encoder.layer.{i}") for i in range(LAYERS)),
    ("final", "final_char_encoder.layer.0"),
]


def write(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def convert(model, path):
    cfg = model.canine.config
    expected = {
        "hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "num_attention_heads": 12,
        "intermediate_size": 3072, "num_hash_buckets": 16384, "num_hash_functions": 8,
        "downsampling_rate": 4, "upsampling_kernel_size": 4, "layer_norm_eps": 1e-12,
        "local_transformer_stride": source.SEQUENCE, "hidden_act": "gelu",
    }
    if any(getattr(cfg, name) != value for name, value in expected.items()):
        raise ValueError("Unexpected CANINE input profile")
    state = model.state_dict()
    consumed = set()
    writer = gguf.GGUFWriter(path, ARCH)
    writer.add_uint32("general.file_type", 0)
    writer.add_uint32(f"{ARCH}.format_version", 1)
    writer.add_string(f"{ARCH}.checkpoint_revision", source.WEIGHTS_REVISION)
    writer.add_string(f"{ARCH}.checkpoint_sha256", source.WEIGHTS_SHA256)
    writer.add_string(f"{ARCH}.join_threshold", str(source.THRESHOLD))
    writer.add_uint32(f"{ARCH}.sequence", source.SEQUENCE)
    writer.add_string("general.source", f"https://huggingface.co/{source.MODEL}/tree/{source.WEIGHTS_REVISION}")
    writer.add_string("general.license", "cc-by-4.0")

    def tensor(key):
        value = state[key]
        if value.dtype != torch.float32:
            raise ValueError(f"{key} must use source float32")
        consumed.add(key)
        return value

    def put(key, value):
        writer.add_tensor(key, np.ascontiguousarray(value.numpy()))

    def pair(target, origin):
        for field in ("weight", "bias"):
            put(f"{target}.{field}", tensor(f"{origin}.{field}"))

    embedding = "canine.char_embeddings"
    for i in range(8):
        put(f"embedding.hash.{i}", tensor(f"{embedding}.HashBucketCodepointEmbedder_{i}.weight"))
    put("embedding.position", tensor(f"{embedding}.char_position_embeddings.weight")[:source.SEQUENCE])
    put("embedding.type", tensor(f"{embedding}.token_type_embeddings.weight")[0])
    pair("embedding.norm", f"{embedding}.LayerNorm")

    for target, layer in BLOCKS:
        origin = f"canine.{layer}"
        if target == "final":
            # Only CLS is classified. Separate projections let the native graph
            # compute all keys and values with just one query.
            for kind in ("query", "key", "value"):
                pair(f"{target}.{kind}", f"{origin}.attention.self.{kind}")
        else:
            for field in ("weight", "bias"):
                qkv = torch.cat([tensor(f"{origin}.attention.self.{part}.{field}")
                                 for part in ("query", "key", "value")])
                put(f"{target}.qkv.{field}", qkv)
        pair(f"{target}.attn_out", f"{origin}.attention.output.dense")
        pair(f"{target}.attn_norm", f"{origin}.attention.output.LayerNorm")
        pair(f"{target}.ffn_in", f"{origin}.intermediate.dense")
        pair(f"{target}.ffn_out", f"{origin}.output.dense")
        pair(f"{target}.ffn_norm", f"{origin}.output.LayerNorm")

    for target, layer in (("down", "chars_to_molecules"), ("projection", "projection")):
        origin = f"canine.{layer}"
        weight = tensor(f"{origin}.conv.weight")
        packed = weight.permute(0, 2, 1).contiguous().view(HIDDEN, -1)
        put(f"{target}.window.weight", packed)
        put(f"{target}.window.bias", tensor(f"{origin}.conv.bias"))
        pair(f"{target}.norm", f"{origin}.LayerNorm")
    # GGML represents the one-output head as a row. Write that canonical
    # dimension count so quantization can preserve both its shape and payload.
    put("classifier.weight", tensor("classifier.weight").reshape(HIDDEN))
    put("classifier.bias", tensor("classifier.bias"))

    ignored = {"canine.pooler.dense.weight", "canine.pooler.dense.bias"}
    if set(state) - consumed != ignored:
        raise ValueError("CANINE state dictionary does not match the complete converter census")
    write(writer)


def record_reference(model, rows, path):
    from transformers import CanineTokenizer

    texts, inputs = source.batch(rows)
    tokenizer = CanineTokenizer.from_pretrained(
        source.BACKBONE, revision=source.BACKBONE_REVISION, token=False)
    reference = tokenizer(texts, padding="max_length", max_length=source.SEQUENCE,
                          truncation=True, return_tensors="np")
    for name in inputs:
        if not np.array_equal(inputs[name], reference[name]):
            raise ValueError(f"Portable CANINE tokenizer differs from the pinned tokenizer for {name}")

    stages = {}

    def capture(name, module, cls_only=False):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (list, tuple)) else output
            if cls_only:
                tensor = tensor[:, 0]
            stages.setdefault(name, []).append(tensor.detach().contiguous().numpy().copy())
        return module.register_forward_hook(hook)

    backbone = model.canine
    handles = [
        capture("embedding", backbone.char_embeddings),
        capture("down", backbone.chars_to_molecules),
        capture("projection", backbone.projection),
        capture("logits", model.classifier),
    ]
    for target, module_name in BLOCKS:
        handles.append(capture(target, backbone.get_submodule(module_name), cls_only=target == "final"))
    try:
        args = tuple(torch.from_numpy(value) for value in inputs.values())
        logits = source.reference_logits(model, args)
    finally:
        for handle in handles:
            handle.remove()
    writer = gguf.GGUFWriter(path, f"{ARCH}-reference")
    writer.add_string("general.source", source.MODEL)
    writer.add_string(f"{ARCH}.checkpoint_revision", source.WEIGHTS_REVISION)
    writer.add_string(f"{ARCH}.join_threshold", str(source.THRESHOLD))
    writer.add_array(f"{ARCH}.case_ids", [row["id"] for row in rows])
    for name, values in inputs.items():
        writer.add_tensor(name, np.asarray(values, dtype=np.int32))
    joins = np.asarray([source.prediction(logit)["proposed_join"] for logit in logits], dtype=np.int32)
    writer.add_tensor("joins", joins)
    for name, parts in stages.items():
        writer.add_tensor(name, np.concatenate(parts))
    write(writer)
    print(f"Captured {len(stages)} source tensors across {len(rows)} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="F32 GGUF output")
    parser.add_argument("--reference", type=Path, help="Source activation GGUF output")
    parser.add_argument("--pairs", type=Path, help="JSON array with id, left, and right")
    parser.add_argument("--dux-profile", action="store_true", help="Apply the Dux development panel preprocessing")
    args = parser.parse_args()
    if not args.weights and not args.reference:
        parser.error("Provide at least one output path")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = source.load_reference()
    if args.weights:
        convert(model, args.weights)
    if args.reference:
        rows = json.loads(args.pairs.read_text()) if args.pairs else source.PROBES
        if args.dux_profile:
            rows = [{
                "id": row["id"],
                "left": unicodedata.normalize("NFC", row["left"]).removesuffix("¬"),
                "right": unicodedata.normalize("NFC", row["right"]),
            } for row in rows]
        record_reference(model, rows, args.reference)


if __name__ == "__main__":
    main()
