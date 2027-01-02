"""Run float32 CANINE on the same CPU with identical batch and padding shapes."""

from collections import Counter
import json
from pathlib import Path
import platform
import re
import sys
import tempfile

from bench import assess, medians, read_logits, run, sha


def main():
    pairs_path = Path("canine-native-pairs.json")
    tsv = Path("canine-native-pairs.tsv")
    pairs = json.loads(pairs_path.read_text())
    labels = [row["id"] for row in pairs]
    source = json.loads(Path("onnx/reference.json").read_text())
    assert labels == [row["id"] for row in source]
    paths = {"ggml-f32": Path("canine-f32.gguf"), "ort-f32": Path("onnx/model.onnx")}

    def command(variant, json_path, tsv_path):
        if variant == "ggml-f32":
            return [
                "./canine-release",
                paths[variant],
                tsv_path,
                "--threads",
                "2",
                "--batch-size",
                "4",
            ]
        return [sys.executable, "onnx-arm.py", paths[variant], json_path]

    samples = {name: [] for name in paths}
    predictions = {}
    with tempfile.TemporaryDirectory() as work:
        warm_json = Path(work) / "warm.json"
        warm_tsv = Path(work) / "warm.tsv"
        warm_json.write_text(json.dumps(pairs[:4], ensure_ascii=False))
        warm_tsv.write_text("\n".join(tsv.read_text().splitlines()[:4]) + "\n")
        for variant in paths:
            run(command(variant, warm_json, warm_tsv))
        for _ in range(3):
            for variant in (
                paths if len(samples["ggml-f32"]) % 2 == 0 else reversed(paths)
            ):
                output, err, duration = run(command(variant, pairs_path, tsv))
                scores = read_logits(output, labels)
                if variant in predictions:
                    assert scores == predictions[variant]
                predictions[variant] = scores
                if variant == "ort-f32":
                    duration.update(json.loads(err.splitlines()[-1]))
                else:
                    match = re.search(
                        r"CANINE pairs=\d+ threads=\d+ seconds=([0-9.]+)", err
                    )
                    duration["inference_seconds"] = float(match.group(1))
                print(variant, duration, flush=True)
                samples[variant].append(duration)

    result = {
        "worker": "Colab CPU",
        "platform": platform.platform(),
        "threads": 2,
        "batch_size": 4,
        "padded_positions": 128,
        "pairs": len(pairs),
        "panel_sha256": sha(pairs_path),
        "cpu": next(
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "arms": {
            name: {
                "bytes": path.stat().st_size,
                "sha256": sha(path),
                "runs": samples[name],
                "median": medians(samples[name]),
                "parity": assess(source, predictions[name]),
            }
            for name, path in paths.items()
        },
    }
    Path("evidence/matched.json").write_text(json.dumps(result, indent=2) + "\n")
    import onnxruntime as ort
    import numpy as np

    sys.path.insert(0, "repo/tools")
    import salamanca_canine as canine

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_profiling = True
    session = ort.InferenceSession(
        str(paths["ort-f32"]), sess_options=options, providers=["CPUExecutionProvider"]
    )
    _, batch = canine.batch(pairs[:8])
    for i in [0, 4]:
        (outputs,) = session.run(
            ["logits"], {name: v[i : i + 4] for name, v in batch.items()}
        )
        assert np.allclose(
            outputs,
            [row[1] for row in predictions["ort-f32"][i : i + 4]],
            rtol=2e-6,
            atol=2e-6,
        )
    events = json.loads(Path(session.end_profiling()).read_text())
    counts = Counter()
    elapsed = Counter()
    for event in events:
        if event.get("cat") == "Node" and "op_name" in event.get("args", {}):
            op = event["args"]["op_name"]
            elapsed[op] += event["dur"]
            counts[op] += 1
    result["ort_profile_eight_pairs"] = {
        "calls": dict(counts),
        "duration_us": dict(elapsed.most_common()),
    }
    Path("evidence/matched.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
