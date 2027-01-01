#!/usr/bin/env python3
"""Verify that the ByT5 decoder FFN exception leaves other dense weights unchanged."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np


DECODER_FFN = (
    "dec.0.mlp.dense.wi_0.weight",
    "dec.1.mlp.dense.wi_1.weight",
    "dec.2.mlp.dense.wo.weight",
)
CONTROLS = (
    "dense.0.weight",
    "dec.x.mlp.dense.wi_0.weight",
    "dec.0.mlp.dense.extra.weight",
)
BIASES = ("enc.0.attention.rel_bias.weight", "dec.0.sattn.rel_bias.weight")


def verify(binary, folder, arch, recipe, quantized_type):
    source, target = (folder / f"{arch}-{recipe}-{side}.gguf" for side in ("in", "out"))
    writer = gguf.GGUFWriter(source, arch)
    weights = np.linspace(-1.0, 1.0, 64 * 8, dtype=np.float32).reshape(8, 64)
    for name in DECODER_FFN + CONTROLS + BIASES:
        writer.add_tensor(name, weights)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    run = subprocess.run([binary, source, target, recipe], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(run.stdout + run.stderr)
    tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(target).tensors}
    for name in DECODER_FFN + CONTROLS + BIASES:
        expected = gguf.GGMLQuantizationType.F32
        if arch == "byt5" and name in DECODER_FFN:
            expected = quantized_type
        elif arch != "byt5" and name in BIASES:
            expected = quantized_type
        tensor = tensors[name]
        if tensor.tensor_type != expected:
            raise AssertionError(f"{arch} {recipe} {name}: {tensor.tensor_type.name} != {expected.name}")
        if expected == gguf.GGMLQuantizationType.F32:
            np.testing.assert_array_equal(tensor.data, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        for arch in ("byt5", "pix2struct", "bert"):
            for recipe, quantized_type in (("q8_0", gguf.GGMLQuantizationType.Q8_0), ("f16", gguf.GGMLQuantizationType.F16)):
                verify(args.quantizer.resolve(), Path(work), arch, recipe, quantized_type)
    print("ByT5, Pix2Struct and BERT precision role controls passed")


if __name__ == "__main__":
    main()
