#!/usr/bin/env python3
"""Compare the diacritizer engine with ONNX Runtime on the same input.

  python tools/diacritics/parity.py LIBRARY MODEL.gguf MODEL.onnx TEXT.txt [--limit N]

TEXT has one passage a line; marks that the model adds are removed first. The
passages go through both engines as character numbers, so this compares the
network alone. Reported: the largest and mean difference of the scores, and how
many characters get another label. Exit status 1 if any label differs in a
model with 32-bit weights.
"""

import argparse
import ctypes as C
import json
import sys
import time

import numpy as np
import onnxruntime as ort
from gguf import GGUFReader


def field(reader, name):
    f = reader.fields["diacritizer." + name]
    return f.contents()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library")
    p.add_argument("gguf")
    p.add_argument("onnx")
    p.add_argument("text")
    p.add_argument("--limit", type=int, default=200, help="passages (default 200)")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()

    lib = C.CDLL(a.library)
    lib.crispembed_diacritizer_open.restype = C.c_void_p
    lib.crispembed_diacritizer_open.argtypes = [C.c_char_p, C.c_int, C.c_char_p, C.c_size_t]
    lib.crispembed_diacritizer_close.argtypes = [C.c_void_p]
    lib.crispembed_diacritizer_label_count.restype = C.c_size_t
    lib.crispembed_diacritizer_label_count.argtypes = [C.c_void_p]
    lib.crispembed_diacritizer_scores.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
    error = C.create_string_buffer(256)
    model = lib.crispembed_diacritizer_open(a.gguf.encode(), a.threads, error, len(error))
    if not model:
        sys.exit(error.value.decode())
    labels = lib.crispembed_diacritizer_label_count(model)

    reader = GGUFReader(a.gguf)
    ids = dict(zip(field(reader, "char.codepoints"), field(reader, "char.ids")))
    skip, window = set(field(reader, "char.skip")), field(reader, "window")
    unknown = field(reader, "unknown_id")
    sizes = [len(field(reader, f"head.{h}.labels")) for h in field(reader, "heads")]
    assert sum(sizes) == labels
    exact = all(t.tensor_type.name == "F32" for t in reader.tensors)

    options = ort.SessionOptions()
    options.intra_op_num_threads = a.threads
    session = ort.InferenceSession(a.onnx, options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    kind = np.int64 if "int64" in session.get_inputs()[0].type else np.int32 if "int32" in session.get_inputs()[0].type else np.float32

    largest = total = count = characters = different = 0
    seconds = [0.0, 0.0]
    with open(a.text, encoding="utf-8") as f:
        for line in list(f)[: a.limit]:
            row = [ids.get(ord(c), unknown) for c in line.strip() if ord(c) not in skip][:window]
            if not row:
                continue
            x = np.array(row, dtype=np.int32)
            mine = np.zeros((len(row), labels), dtype=np.float32)
            t = time.perf_counter()
            status = lib.crispembed_diacritizer_scores(model, x.ctypes.data, len(row), mine.ctypes.data, mine.size)
            seconds[0] += time.perf_counter() - t
            assert status == 0, status
            t = time.perf_counter()
            outputs = session.run(None, {name: x[None].astype(kind)})
            seconds[1] += time.perf_counter() - t
            theirs = np.concatenate([o[0] for o in sorted_outputs(outputs, sizes)], axis=-1)
            difference = np.abs(mine - theirs)
            largest = max(largest, float(difference.max()))
            total += float(difference.sum())
            count += difference.size
            characters += len(row)
            start = 0
            wrong = np.zeros(len(row), dtype=bool)
            for n in sizes:
                wrong |= mine[:, start : start + n].argmax(-1) != theirs[:, start : start + n].argmax(-1)
                start += n
            different += int(wrong.sum())
    lib.crispembed_diacritizer_close(model)
    print(json.dumps({
        "characters": characters, "labels_different": different, "largest_difference": largest,
        "mean_difference": total / count, "seconds_engine": round(seconds[0], 3), "seconds_onnx": round(seconds[1], 3),
    }))
    return 1 if different and exact else 0


def sorted_outputs(outputs, sizes):
    """The outputs in the order of the heads, found by their widths."""
    if len(sizes) == 1:
        return outputs[:1]
    by_size = {o.shape[-1]: o for o in outputs}
    assert len(by_size) == len(outputs), "two heads with the same width"
    return [by_size[n] for n in sizes]


if __name__ == "__main__":
    sys.exit(main())
