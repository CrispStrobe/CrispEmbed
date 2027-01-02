"""Verify the supported CANINE CLI's opt-in kernel through its public entry point."""

import json
import os
from pathlib import Path
import tempfile

from bench import assess, medians, read_logits, run, sha


def main():
    pairs = Path("canine-native-pairs.tsv")
    rows = json.loads(Path("canine-native-pairs.json").read_text())
    reference = json.loads(Path("onnx/reference.json").read_text())
    keys = [row["id"] for row in rows]
    assert keys == [row["id"] for row in reference]
    weight = Path("canine.gguf")
    assert (
        sha(weight)
        == "83e7031e2cc5c9cb1e605c8b1e841a0437fd0e0644bbf8729af7d1f74ac36540"
    )
    env_name = "CRISPEMBED_ENCODER_REPACK"

    def score(variant, mode, model, input_path):
        if mode is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = mode
        return run(
            [
                variant,
                model,
                input_path,
                "--threads",
                "2",
                "--batch-size",
                "2",
                "--compact-padding",
            ]
        )

    with tempfile.TemporaryDirectory() as work:
        warm = Path(work) / "warm.tsv"
        warm.write_text("\n".join(pairs.read_text().splitlines()[:8]) + "\n")
        stock, _, _ = score("./canine-release", None, weight, warm)
        disabled, off_log, _ = score("./canine-gated", "0", weight, warm)
        assert stock == disabled and "matrices packed" not in off_log
        baseline_f32, _, _ = score(
            "./canine-release", None, Path("canine-f32.gguf"), warm
        )
        gated_f32, f32_log, _ = score(
            "./canine-gated", "1", Path("canine-f32.gguf"), warm
        )
        assert baseline_f32 == gated_f32 and "matrices packed" not in f32_log
        _, opt_in_log, _ = score("./canine-gated", "1", weight, warm)
        assert "60 matrices packed in CPU_REPACK" in opt_in_log, opt_in_log

    old, _, _ = score("./canine-release", None, weight, pairs)
    results = {}
    scores = {}
    for i, order in enumerate([(None, "1"), ("1", None), (None, "1")]):
        for mode in order:
            stdout, stderr, elapsed = score("./canine-gated", mode, weight, pairs)
            if mode is None:
                assert stdout == old and "matrices packed" not in stderr
            else:
                assert "60 matrices packed in CPU_REPACK" in stderr
            name = "default" if mode is None else "opt-in"
            measured = read_logits(stdout, keys)
            if name in scores:
                assert measured == scores[name]
            scores[name] = measured
            results.setdefault(name, []).append(elapsed)
            print(name, i + 1, elapsed, flush=True)
    report = {
        name: {
            "runs": timings,
            "median": medians(timings),
            "parity": assess(reference, scores[name]),
        }
        for name, timings in results.items()
    }
    assert not report["default"]["parity"]["decision_mismatches"]
    assert not report["opt-in"]["parity"]["decision_mismatches"]
    report["q8_0_before_default_and_explicit_off_exact"] = True
    report["f32_opt_in_exact_and_plain"] = True
    Path("evidence/gated.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
