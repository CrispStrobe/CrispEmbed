"""Bundle the Colab probe or validate its compact per-stage measurements."""
import base64
import json
import math
from pathlib import Path
import re
import sys
import zlib

import reference

HERE = Path(__file__).resolve().parent
PAGES = ("en-2col-eb1911-v25-5", "en-2col-eb1911-v04-246", "en-table-climatic-26")
MODES = ("native", "unmasked", "projection", "both")
STAGES = ("raw_memory", "enc_output", "scores", "queries_init", "ref_points",
          *(f"{tag}_{i}" for i in range(6) for tag in ("sa", "ca", "dec", "ref")), "logits", "boxes")


def bundle():
    prefix = (HERE / "reference.py").read_text(encoding="utf-8").split("def main():")[0]
    probe = (HERE / "stage.py").read_text(encoding="utf-8")
    return prefix + probe[probe.index("import hashlib"):]


def check(rows):
    env, *data = rows
    spec = json.loads((HERE.parent / "layout/pages.json").read_text(encoding="utf-8"))["layout_model"]
    if (env["base"], env["ggml"], env["revision"], env["gguf"]) != (
            reference.BASE, reference.GGML, reference.MODEL, spec["sha256"]):
        raise ValueError("unexpected source or weights")
    index = {(r["name"], r["mode"]): r for r in data}
    if len(index) != len(data) or set(index) != {(p, m) for p in PAGES for m in MODES}:
        raise ValueError("missing or duplicate comparison")
    for (name, mode), row in index.items():
        metrics = row["metrics"]
        if set(metrics) != set(STAGES) or not 1 <= row["shared"] <= 300:
            raise ValueError("stage or proposal count")
        for val in metrics.values():
            if not (-1.000001 <= val["cos"] <= 1.000001 and 0 <= val["mae"] <= val["peak"] < math.inf):
                raise ValueError("invalid metric")
        if mode in ("projection", "both") and metrics["enc_output"]["peak"] != 0:
            raise ValueError("failed projection injection")
        if mode == "both" and metrics["raw_memory"]["peak"] != 0:
            raise ValueError("failed memory injection")
    return index


if __name__ == "__main__":
    path = HERE / "stages.json"
    if sys.argv[1:] == ["--bundle"]:
        Path("heron-stage.py").write_text(bundle(), encoding="utf-8")
        sys.exit()
    if sys.argv[1:]:
        rows = [json.loads(zlib.decompress(base64.b64decode(x))) for x in
                re.findall(rb"HERON1 ([a-zA-Z0-9+/=]+)", Path(sys.argv[1]).read_bytes())]
        check(rows)
        path.write_bytes((json.dumps(rows, indent=2, allow_nan=False) + "\n").encode())
    index = check(json.loads(path.read_text(encoding="utf-8")))
    print("page mode shared", *STAGES)
    for (page, mode), row in index.items():
        print(page, mode, row["shared"], *(round(row["metrics"][s]["cos"], 6) for s in STAGES))
