"""Small CPU checks for masked training, ggml parity and boundary sizes."""

import argparse
from pathlib import Path
import subprocess as sp
import tempfile

import torch

from fit import Model, features, losses, export
from precision import compare, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(47)
    panel = [
        ["قال"],
        ["هل", "العقل", "جوهر", "؟"],
        ["وَبِكُتُبِهِمْ", "و", "في", "دار", "السلام"],
    ]
    with tempfile.TemporaryDirectory() as work:
        for size, width in [("sm", 32), ("md", 96), ("lg", 192)]:
            model = Model(width).eval()
            x = features(panel[1])[None]
            length = torch.tensor([4])
            xp = torch.nn.functional.pad(x, (0, 0, 0, 3))
            for i, (a, b) in enumerate(
                zip(model(x, length), model(xp, length), strict=True)
            ):
                torch.testing.assert_close(a, b[:, :4, :4] if i == 2 else b[:, :4])
            labels = torch.full((1, 4, 4), -100)
            labels[0, 2, 2] = 1
            totals, counts = losses(model, x, length, labels)
            assert counts.tolist() == [0, 0, 1, 0] and totals.isfinite().all()
            totals.sum().backward()
            assert torch.isfinite(model.encoder.weight.grad).all()
            model_path = Path(work) / "random.gguf"
            ref = Path(work) / "ref.gguf"
            export(model_path, model.state_dict(), size, "fixture")
            gold = dump(ref, model_path, panel)
            fidelity = compare(args.build, model_path, ref, panel, gold)
            assert fidelity["strict"] and fidelity["exact_sentences"] == len(panel), (
                fidelity
            )
            result = sp.check_output(
                [args.build / "eval-crisp-ar", model_path],
                input=" ".join(["عن"] * 512) + "\n",
                text=True,
            )
            assert len(result.split()) == 512 and result.count("/root/") == 1
            print(size, "passed", flush=True)


if __name__ == "__main__":
    main()
