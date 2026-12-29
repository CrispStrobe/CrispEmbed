"""Combine the verified expanded Q8 tensors with the released Hebrew name metadata."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from hebrew_name_lexicon import SOURCE_SHA
from report_refinement import check, digest, read
from transfer_pos import ROOT

NAME_FIELDS = (
    "pos.hebrew_name_forms",
    "pos.hebrew_name_margin",
    "pos.hebrew_name_source",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("names", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    catalog = read(ROOT / "examples/wasm-nlp/variants.json")
    expected = catalog["he-biblical-library-names"]["sha256"]
    check(digest(args.names) == expected, "unexpected names release")
    source = gguf.GGUFReader(args.model)
    names = gguf.GGUFReader(args.names)
    check(
        source.get_field("general.architecture").contents() == "crisp_nlp_v3"
        and names.get_field("pos.hebrew_name_source").contents() == SOURCE_SHA
        and names.get_field("pos.hebrew_name_margin").contents() == 4.0
        and "PART" in source.get_field("pos.upos").contents(),
        "unexpected metadata",
    )
    writer = gguf.GGUFWriter(args.output, "crisp_nlp_v3")
    for key, field in source.fields.items():
        check(key not in NAME_FIELDS, "model already has a name dictionary")
        if not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), *field.types)
    for key in NAME_FIELDS:
        field = names.get_field(key)
        writer.add_key_value(key, field.contents(), *field.types)
    for tensor in source.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    model = gguf.GGUFReader(args.output)
    check(
        all(
            a.name == b.name
            and a.tensor_type == b.tensor_type
            and tuple(a.shape) == tuple(b.shape)
            and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8))
            for a, b in zip(source.tensors, model.tensors, strict=True)
        ),
        "tensor payload changed",
    )
    result = dict(
        sha256=digest(args.output),
        bytes=args.output.stat().st_size,
        weights_sha256=digest(args.model),
        names_sha256=expected,
        pos_sha256=model.get_field("pos.sha256").contents(),
        dictionary_sha256=SOURCE_SHA,
        headwords=len(model.get_field(NAME_FIELDS[0]).contents()),
    )
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
