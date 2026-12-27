"""Corpus-free C++ parity test with a forced representative change and a full sentence."""

from pathlib import Path
import subprocess
import sys
import tempfile
import torch

from export_v3 import export
from pos_parity import compare, compact_reference
from train_pos import Model, SPECIAL
from train_split import Classifier, IDENTITY, edit, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arabic_nlp"))
import fit


def main(build, tmp):
    torch.manual_seed(47)
    torch.set_num_threads(1)
    base, weights, split, output = [
        tmp / x for x in ("base.gguf", "pos.pt", "split.pt", "v3.gguf")
    ]
    fit.export(base, fit.Model(32).state_dict(), "sm", "fixture")
    vocab = dict(
        word=SPECIAL + ["و", "قال", "في"],
        char=SPECIAL + list("وقالفي"),
        upos=SPECIAL + ["NOUN", "VERB", "ADP"],
    )
    torch.save(
        dict(lang="ar", model=Model(vocab).state_dict(), vocab=vocab, source="0" * 64),
        weights,
    )
    model = Classifier(2)
    with torch.no_grad():
        model.output.bias[1] = 100
    torch.save(
        dict(
            model=model.state_dict(),
            rules=[IDENTITY, edit("وقال", ("و", "قال"), 1)],
            margin=0.0,
        ),
        split,
    )
    export("ar", tmp, base, output, split, weights)
    samples = [["وقال", "في", "وقال"], ["وَقَالَ"], ["وقال"] * 512]
    expand = load(split)
    assert expand(samples[0]) == (["و", "قال", "في", "و", "قال"], [1, 2, 4])
    assert expand(samples[-1]) == (samples[-1], list(range(512)))
    reference, _ = compact_reference(weights, samples, split)
    payload = "".join(" ".join(row) + "\n" for row in samples)
    binary = build / "eval-crisp-ar"
    for fmt in ("f32", "q8_0"):
        path = output
        if fmt != "f32":
            path = tmp / (fmt + ".gguf")
            subprocess.run(
                [build / "crispembed-quantize", output, path, fmt], check=True
            )
        stats = compare(binary, path, "ar", payload, reference)
        print(fmt, stats)
        assert stats["max_abs"] < (1e-4 if fmt == "f32" else 0.1)
    assert subprocess.run([binary, output, "he"], input=b"word\n").returncode == 1
    assert (
        subprocess.run([binary, output, "ar"], input=b"a " * 513 + b"\n").returncode
        == 1
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        main(Path(sys.argv[1]), Path(work))
