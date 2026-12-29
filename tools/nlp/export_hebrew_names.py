"""Add the evaluated TBESH headwords to the 31-book Q8 model."""
import argparse
from pathlib import Path
import unicodedata

import gguf
import numpy as np

from hebrew_name_lexicon import SOURCE_SHA
from report_refinement import check, digest, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = read(args.report)
    check(report["released"] == digest(args.baseline) and report["source_sha256"] == SOURCE_SHA,
          "unexpected dictionary evaluation inputs")
    margin = report["grid"][report["selected_index"]]
    check(0 < margin <= 8, "expected a finite positive margin")
    names = set()
    for spelling, expected in zip(("pointed", "bare"), report["headwords"], strict=True):
        forms = Path(f"hebrew-names-{spelling}.txt")
        words = forms.read_text().splitlines()
        check(len(set(words)) == expected and "" not in words
              and digest(forms) == report["lexicon_sha256"][spelling], "unexpected headword list")
        names.update(unicodedata.normalize("NFC", w) for w in words)
    reader = gguf.GGUFReader(args.baseline)
    architecture = reader.fields["general.architecture"].contents()
    check(architecture == "crisp_nlp_v3", "unexpected model architecture")
    writer = gguf.GGUFWriter(args.output, architecture)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        writer.add_key_value(name, field.contents(), *field.types)
    writer.add_array("pos.hebrew_name_forms", sorted(names))
    writer.add_float32("pos.hebrew_name_margin", float(margin))
    writer.add_string("pos.hebrew_name_source", SOURCE_SHA)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    out = gguf.GGUFReader(args.output)
    check(all(a.name == b.name and a.tensor_type == b.tensor_type
              and tuple(a.shape) == tuple(b.shape) and np.array_equal(a.data.view(np.uint8),
                                                                    b.data.view(np.uint8))
              for a, b in zip(reader.tensors, out.tensors, strict=True)), "neural weights changed")
    print(args.output, digest(args.output), args.output.stat().st_size)


if __name__ == "__main__":
    main()
