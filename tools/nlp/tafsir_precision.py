"""Write a Tafsir Q8 derivative with a higher precision final POS projection."""

import argparse
from pathlib import Path
import re

import gguf
import numpy as np
import torch

from report_refinement import check, digest, read


RECURRENT = re.compile(r"pos\.(?:chars|l[01]_[01])\.weight$")


def export(source, output, folder, kind, group):
    record = read(folder / "fit.json")
    check(digest(source) == record["model"], "unexpected Tafsir Q8")
    check(digest(folder / "delta.pt") == record["weights"], "unexpected final classifier")
    checkpoint = torch.load(folder / "reference.pt", map_location="cpu", weights_only=True)
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(output, reader.fields["general.architecture"].contents())
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        value = field.contents()
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(name, value, *field.types)
        else:
            writer.add_key_value(name, value, field.types[0])
    for tensor in reader.tensors:
        if tensor.name == "pos.upos_clf.weight":
            weight = checkpoint["model"]["upos_clf.weight"].numpy().astype(kind)
            check(tuple(weight.shape) == tuple(tensor.shape[::-1]), "unexpected final projection layout")
            writer.add_tensor(tensor.name, weight)
        elif tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0 and (
            (group == "recurrent" and RECURRENT.fullmatch(tensor.name))
            or (group == "linear" and tensor.name.startswith("pos.")
                and tensor.name not in {"pos.word.weight", "pos.char.weight"})
        ):
            writer.add_tensor(tensor.name, gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(kind))
        else:
            writer.add_tensor(tensor.name, np.array(tensor.data, copy=True), raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(kind, digest(output), output.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=("float16", "float32"), default="float16")
    parser.add_argument("--group", choices=("classifier", "recurrent", "linear"), default="classifier")
    args = parser.parse_args()
    export(args.folder / "ar-q8.gguf", args.output, args.folder, args.type, args.group)


if __name__ == "__main__":
    main()
