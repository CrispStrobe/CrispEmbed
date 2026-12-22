"""Audit Heron F32 decoder matrices by exact name, layout and value."""
import hashlib
from pathlib import Path
import sys

import gguf
import numpy as np
from safetensors.numpy import load_file


def audit(path, upstream):
    for file, digest in [(path, "b67d21a44de83bf63e98636b6f387b1d691577c33770d54e241d97f592bfd728"),
                         (upstream, "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c")]:
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected weight file")
    tensors = {t.name: t.data for t in gguf.GGUFReader(path).tensors}
    source = load_file(upstream)
    visited = set()

    def exact(name, target):
        if name in visited:
            raise ValueError(name)
        visited.add(name)
        actual = tensors[name]
        if actual.dtype != np.float32 or not np.array_equal(actual, target.T):
            raise ValueError((name, actual.shape, target.shape, np.array_equal(actual, target)))

    for i in range(6):
        src = f"model.decoder.layers.{i}."
        dst = f"model.decoder.decoder.layers.{i}."
        short = f"m.dec.dec.layers.{i}.cross_attn."
        np.testing.assert_array_equal(source[src + "encoder_attn.n_points_scale"], 0.25)
        for part in ("weight", "bias"):
            suffix = "." + part
            exact(dst + "self_attn.in_proj_" + part,
                  np.concatenate([source[src + f"self_attn.{q}_proj" + suffix] for q in "qkv"]))
            for label, key in [
                ("self_attn.out_proj", "self_attn.out_proj"), ("norm1", "self_attn_layer_norm"),
                ("cross_attn.value_proj", "encoder_attn.value_proj"),
                ("cross_attn.output_proj", "encoder_attn.output_proj"),
                ("norm2", "encoder_attn_layer_norm"), ("linear1", "fc1"), ("linear2", "fc2"),
                ("norm3", "final_layer_norm")
            ]:
                exact(dst + label + suffix, source[src + key + suffix])
            exact(short + "attn_wts" + suffix, source[src + "encoder_attn.attention_weights" + suffix])
            offset = short + "samp_offs" if part == "weight" else dst + "cross_attn.sampling_offsets"
            exact(offset + suffix, source[src + "encoder_attn.sampling_offsets" + suffix])
            for j in range(3):
                tail = f"{i}.layers.{j}" + suffix
                exact("model.decoder.dec_bbox_head." + tail, source["model.decoder.bbox_embed." + tail])
    return len(visited)


if __name__ == "__main__":
    print(audit(*sys.argv[1:]), "decoder tensors match")
