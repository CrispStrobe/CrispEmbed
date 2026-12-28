"""Measure Latin Q8 sensitivity on permitted development inputs without UD labels."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from distill_pos import read_rows
from pos_parity import compact_reference, compare
from precision_v3 import CASES
from report_refinement import check, digest, read


def main():
    run = read(Path("result.json"))["training"]["names"]
    source = Path("la.soft.jsonl")
    weights = Path("names/final.pt")
    check(digest(source) == run["original"] and digest(weights) == run["weights"],
          "wrong training input or checkpoint")
    _, dev = read_rows(source, None)
    words = [row for row, _ in dev]
    payload = "".join(" ".join(row) + "\n" for row in words)
    reference, metadata = compact_reference(weights, words, None)
    report = dict(weights=run["weights"], source=run["original"], split="dev",
                  sentences=len(words), torch=metadata["version"], models={})

    def measure(name, model, keep):
        result = compare(Path("build/eval-crisp-ar"), model, "la", payload, reference)
        check(result["total_tokens"] == run["total"], "development coverage changed")
        report["models"][name] = dict(result, bytes=model.stat().st_size,
                                      sha256=digest(model), f16=keep)
        print(name, result["exact_tokens"], result["total_tokens"], flush=True)

    for kind in ("f32", "q8"):
        model = Path(f"names/la-{kind}.gguf")
        check(digest(model) == run["precision"][kind]["sha256"], "unexpected GGUF")
        measure(kind, model, [])
    with TemporaryDirectory() as temp:
        for name, patterns in CASES.items():
            keep = [key for key in patterns if key != "pos.pre.*"]
            output = Path(temp) / f"{name}.gguf"
            flags = [arg for key in keep for arg in ("--tensor-type", key + "=f16")]
            subprocess.run(["build/crispembed-quantize", "names/la-f32.gguf", output,
                            "q8_0", *flags], check=True, stdout=subprocess.DEVNULL)
            measure(name, output, keep)
    Path("precision.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
