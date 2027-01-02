"""One fixed-batch CANINE ONNX Runtime pass for the backend comparison."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "repo/tools")
import salamanca_canine as canine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    pairs = json.loads(args.pairs.read_text())
    _, inputs = canine.batch(pairs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    started = time.monotonic()
    session = ort.InferenceSession(
        str(args.graph), sess_options=options, providers=["CPUExecutionProvider"]
    )
    ready = time.monotonic()
    for start in range(0, len(pairs), canine.ONNX_BATCH):
        size = min(canine.ONNX_BATCH, len(pairs) - start)
        chunk = {name: values[start : start + size] for name, values in inputs.items()}
        if size < canine.ONNX_BATCH:
            chunk = {
                name: np.pad(
                    values, ((0, canine.ONNX_BATCH - size), (0, 0)), mode="edge"
                )
                for name, values in chunk.items()
            }
        (logits,) = session.run(["logits"], chunk)
        if logits.shape != (canine.ONNX_BATCH,):
            raise ValueError(f"Unexpected output shape {logits.shape}")
        for pair, logit in zip(pairs[start : start + size], logits[:size], strict=True):
            result = canine.prediction(float(logit))
            print(
                f"{pair['id']}\t{logit:.9g}\t{result['nonbreaking_score']:.9g}\t{int(result['proposed_join'])}"
            )
    print(
        json.dumps(
            {
                "session_seconds": ready - started,
                "inference_seconds": time.monotonic() - ready,
            }
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
