"""Audit Tesseract line evidence and storage types before publishing a candidate."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from gguf_merge_core import read_gguf
from tesseract_languages import LINES, sha

STAGES = {"input_image", "after_convolve", "after_conv_fc", "after_maxpool",
          "after_lstm_0", "after_lstm_1", "after_lstm_2", "after_lstm_3", "logits"}
TYPES = {"f32": 0, "f16": 1, "q8_0": 8, "q4_k": 12}


def check_lines(lang, model, precision):
    """Require complete nine-stage evidence and exact logical-order line reads."""
    lines = model["lines"]
    if "error" in model or [line["truth"] for line in lines] != LINES[lang]:
        raise ValueError("Missing or changed control")
    for i, line in enumerate(lines):
        result = line["native"][precision]
        values = result["cosine"]
        if (not result["parity"] or set(values) != STAGES or
                not all(math.isfinite(x) and 0.99 <= x <= 1.000001 for x in values.values())):
            raise ValueError(f"Line {i} missing or failed parity")
        if not (line["truth"] == line["numpy"] == result["text"] == line["official"]):
            raise ValueError(f"Line {i} transcript disagreement")


def inspect_file(path, model, precision):
    file = model["files"][precision]
    if path.stat().st_size != file["bytes"] or sha(path) != file["sha256"]:
        raise ValueError("Changed GGUF")
    gguf = read_gguf(str(path))
    meta = gguf.metadata
    if (meta["general.architecture"] != "tesseract_lstm"
            or meta["tesseract_lstm.source_sha256"] != model["source_sha256"]
            or meta["general.license"] != "Apache-2.0"):
        raise ValueError("Unexpected provenance")
    counts = Counter(t.dtype for t in gguf.tensors if len(t.shape) >= 2)
    if TYPES[precision] not in counts:
        raise ValueError(f"No {precision} matrices in {counts}")
    return counts
