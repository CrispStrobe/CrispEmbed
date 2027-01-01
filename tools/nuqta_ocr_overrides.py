#!/usr/bin/env python3
"""Verify a one-group Nuqta precision intervention against the immutable base model."""
import argparse
import json
from pathlib import Path

from nuqta_ocr_dump import digest

# Matrix names after conversion. A and B control the recurrent decay and update.
GROUPS = {
    "ab0": ("F16", ("0.linear_attn.in_proj_a", "0.linear_attn.in_proj_b")),
    "ab1": ("F16", ("1.linear_attn.in_proj_a", "1.linear_attn.in_proj_b")),
    "z": ("Q8_0", ("0.linear_attn.in_proj_z",)),
    "out": ("Q8_0", ("0.linear_attn.out_proj",)),
    "gate": ("Q8_0", ("0.mlp.gate_proj",)),
    "up": ("Q8_0", ("0.mlp.up_proj",)),
    "down": ("Q8_0", ("0.mlp.down_proj",)),
}


def overrides(groups):
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Empty or repeated group")
    return {"l.layers." + field + ".weight": GROUPS[group][0] for group in groups for field in GROUPS[group][1]}


def compare(base, candidate, groups):
    import gguf
    import numpy as np

    def tensors(path):
        reader = gguf.GGUFReader(path)
        mapped = {t.name: t for t in reader.tensors}
        if len(mapped) != 495 or len(reader.tensors) != 495:
            raise ValueError("Wrong Nuqta inventory")
        return mapped

    a, b = tensors(base), tensors(candidate)
    expected = overrides(groups)
    if set(a) != set(b) or not expected.keys() <= a.keys():
        raise ValueError("Incompatible matrix names")
    changed = {}
    for name, src in a.items():
        dest = b[name]
        if not np.array_equal(src.shape, dest.shape):
            raise ValueError(f"Shape changed at {name}")
        if name in expected:
            if src.tensor_type.name != "Q4_K" or dest.tensor_type.name != expected[name]:
                raise ValueError(f"Invalid override at {name}: {src.tensor_type.name} to {dest.tensor_type.name}")
            changed[name] = dict(storage=expected[name], shape=dest.shape.tolist(),
                                 growth=dest.data.nbytes - src.data.nbytes)
        elif (src.tensor_type != dest.tensor_type or
              not np.array_equal(src.data.view(np.uint8), dest.data.view(np.uint8))):
            raise ValueError(f"Unrelated matrix changed at {name}")
    growth = candidate.stat().st_size - base.stat().st_size
    if sum(t["growth"] for t in changed.values()) != growth:
        raise ValueError("Unexpected file growth")
    return dict(base=digest(base), candidate=digest(candidate), size=candidate.stat().st_size,
                growth=growth, changed=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.candidate, args.groups), indent=2))
