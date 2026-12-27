"""Measure quantization sensitivity on the fixed precision panel, without reading any UD labels."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from pos_parity import compare

CASES = {
    "character": ["pos.chars.*", "pos.char.*", "pos.trans.*"],
    "sentence": ["pos.l*", "pos.highway*", "pos.gate*"],
    "projection": ["pos.upos*"],
    "lexical": ["pos.word.*", "pos.pre.*"],
    "recurrent": ["pos.l*", "pos.chars.*"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repair-q8", action="store_true")
    args = parser.parse_args()
    fmt = "q8_0" if args.repair_q8 else "q4_0"
    folder = args.folder
    report = json.loads((folder / "parity.json").read_text())
    lang = report["language"]
    words = report["panel"]["tokens"]
    payload = "".join(" ".join(row) + "\n" for row in words)
    ref = [np.asarray(row, dtype=np.float32) for row in report["reference"]["logits"]]
    source = next(folder.glob("*-f32.gguf"))
    results = {}
    best = None
    if args.repair_q8:
        q8 = next(
            m
            for p, m in report["models"].items()
            if p.endswith(("-q8_0.gguf", "-q8.gguf"))
        )
        if q8["exact_tokens"] == q8["total_tokens"]:
            return

    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "candidate.gguf"
        for name, group in CASES.items():
            if "processors" not in report["reference"]:
                group = [key for key in group if key != "pos.pre.*"]
            group = group + (
                ["arc.weight"]
                if lang in ("ar", "grc")
                else ["labels.weight"]
                if lang == "fa"
                else []
            )
            keep = [arg for key in group for arg in ("--tensor-type", key + "=f16")]
            subprocess.run(
                [args.build / "crispembed-quantize", source, output, fmt, *keep],
                check=True,
                capture_output=True,
            )
            result = compare(args.build / "eval-crisp-ar", output, lang, payload, ref)
            results[name] = dict(**result, f16=group, bytes=output.stat().st_size)
            size = output.stat().st_size
            if (
                args.repair_q8
                and result["exact_tokens"] == result["total_tokens"]
                and (best is None or size < best)
            ):
                import shutil

                best = size
                shutil.copyfile(output, folder / (lang + "_v3_md-mixed.gguf"))
            output.unlink()
            print(
                lang, name, result["exact_tokens"], result["total_tokens"], flush=True
            )
    (folder / ("q8-sweep.json" if args.repair_q8 else "precision.json")).write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
