"""Requantize sealed Arabic splitter candidates and verify native precision."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import gguf
import numpy as np

import arabic_single_pass_split as trial
from cheikho_clitic_projection import trace_rows
from pos_parity import panel
from report_refinement import check, digest, read

F32_SYNTAX = Path("ar_v2_md-f32.gguf")
POS_WEIGHTS = Path("ar.refined.pt")


def precision(arm, direct, checkpoint):
    stem = direct.with_suffix("")
    reference = Path(f"{stem}-f32.gguf")
    quantized = Path(f"{stem}-requant.gguf")
    parity = Path(f"{stem}-parity.json")
    subprocess.run([sys.executable, Path(__file__).with_name("export_v3.py"), "ar", F32_SYNTAX, reference,
                    "--compact", POS_WEIGHTS, "--split", checkpoint], check=True)
    subprocess.run(["build/crispembed-quantize", reference, quantized, "q8_0", "--tensor-type",
                    "arc.weight=f16"], check=True)
    direct_tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(direct).tensors}
    quant_tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(quantized).tensors}
    check(direct_tensors.keys() == quant_tensors.keys(), "requantized tensor inventory changed")
    for name in direct_tensors:
        a, b = direct_tensors[name], quant_tensors[name]
        check(a.tensor_type == b.tensor_type and np.array_equal(a.shape, b.shape)
              and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)), f"requantized {name} differs")
    types = {name: tensor.tensor_type.name for name, tensor in quant_tensors.items()}
    for name in ("split.table", "split.head", "split.bias"):
        check(types[name] == "F32", f"splitter {name} lost F32")
    check(types["arc.weight"] == "F16", "dependency arc precision changed")
    native = trial.literal.native.BINARY
    subprocess.run([sys.executable, Path(__file__).with_name("pos_parity.py"), native, "ar", parity,
                    reference, direct, quantized, "--compact", POS_WEIGHTS, "--split", checkpoint,
                    "--diff", "build/crispembed-diff-arabic"], check=True)
    words, panel_info = panel("ar")
    texts = [" ".join(row) for row in words]
    before, after = [trace_rows(native, path, texts, raw=False) for path in (reference, direct)]
    same = [a == b for a, b in zip(before, after, strict=True)]
    traces = dict(panel=panel_info, sentences=len(texts), equal_sentences=sum(same),
                  equal_tokens=sum(a[span] == b[span] for a, b in zip(before, after, strict=True) for span in a))
    result = read(parity)
    return dict(arm=arm, same_tensor_payloads=len(types), types=types, traces=traces,
                models=result["models"], native_diff=result["diff"],
                files={str(path): dict(sha256=digest(path), bytes=path.stat().st_size)
                       for path in (reference, direct, quantized)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    args = parser.parse_args()
    paths = trial.candidates(args.seal)
    baseline = gguf.GGUFReader(paths["released"])
    check(digest(F32_SYNTAX) == baseline.fields["base.sha256"].contents()
          and digest(POS_WEIGHTS) == baseline.fields["pos.sha256"].contents(),
          "wrong full-precision sources")
    records = read(trial.FIT)
    reports = {}
    for arm in trial.ARMS:
        epoch = records["arms"][arm]["chosen"]
        checkpoint = trial.FOLDER / f"{arm}-{epoch}.pt"
        check(digest(checkpoint) == records["arms"][arm]["epochs"][str(epoch)]["export"]["splitter"],
              "changed checkpoint after sealing")
        reports[arm] = precision(arm, paths[arm], checkpoint)
    (trial.FOLDER / "precision.json").write_text(json.dumps(dict(seal=args.seal, variants=reports),
                                                           indent=2) + "\n")


if __name__ == "__main__":
    main()
