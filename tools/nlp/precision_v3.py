"""Measure Q4 sensitivity on the fixed precision panel, without reading any UD labels."""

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
    args = parser.parse_args()
    folder = args.folder
    report = json.loads((folder / "parity.json").read_text())
    lang = report["language"]
    words = report["panel"]["tokens"]
    payload = "".join(" ".join(row) + "\n" for row in words)
    ref = [np.asarray(row, dtype=np.float32) for row in report["reference"]["logits"]]
    source = next(folder.glob("*-f32.gguf"))
    results = {}
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "candidate.gguf"
        for name, group in CASES.items():
            group = group + (
                ["arc.weight"]
                if lang in ("ar", "grc")
                else ["labels.weight"]
                if lang == "fa"
                else []
            )
            keep = [arg for key in group for arg in ("--tensor-type", key + "=f16")]
            subprocess.run(
                [args.build / "crispembed-quantize", source, output, "q4_0", *keep],
                check=True,
                capture_output=True,
            )
            result = compare(args.build / "eval-crisp-ar", output, lang, payload, ref)
            results[name] = dict(**result, f16=group, bytes=output.stat().st_size)
            output.unlink()
            print(
                lang, name, result["exact_tokens"], result["total_tokens"], flush=True
            )
    (folder / "precision.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
