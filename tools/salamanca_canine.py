#!/usr/bin/env python3
"""Export and check the Salamanca CANINE classifier for portable CPU inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import MethodType


MODEL = "mpilhlt/canine-salamanca-boundary-classifier"
WEIGHTS_REVISION = "5502953e716422f146b277b7f8967d33fef011f3"
WEIGHTS_SHA256 = "6fecd146edea5865f484cb6c5ced7c7083daa275bbf1e2ea569688487c6dd50a"
BACKBONE = "google/canine-s"
BACKBONE_REVISION = "75d6d0b3f4d0bffed0ca7ddd0b73949977d4ca02"
THRESHOLD = 0.0016470615519210696
WINDOW = 40
SEQUENCE = 128
ONNX_BATCH = 4
REFERENCE_BATCH = 32
PARITY_SCHEMA = "crispembed-salamanca-canine-onnx-v1"
MAX_LOGIT_ERROR = 2e-4
BOUNDARY = "↵"
CLS = 0xE000
SEP = 0xE001
EMBEDDED_SPECIALS = frozenset("\x00\ue000\ue001\ue002\ue003\ue004")

PROBES = [
    {"id": "split", "left": "ad provinciam crea", "right": "tor mundi pervenit."},
    {"id": "complete", "left": "Dixit quod intellexerit.", "right": "Et iterum dicit."},
    {"id": "combining", "left": "Quædã videre pote", "right": "ſt ſed non cognoscit."},
    {"id": "window", "left": "L" * 45 + " contra ", "right": "ὄν " + "R" * 45},
    {"id": "separate", "left": "In omnibus terminis", "right": "quantumlibet remotis."},
]


def context(left, right):
    for line in (left, right):
        if not isinstance(line, str) or not line.strip():
            raise ValueError("Expected two nonempty diplomatic lines")
        # Reject embedded structural tokens, including the tokenizer's whitespace-
        # consuming mask token. Ordinary spaces and combining marks stay intact.
        if any(c in EMBEDDED_SPECIALS or c in "\r\n" + BOUNDARY or 0xD800 <= ord(c) <= 0xDFFF
               for c in line):
            raise ValueError("A diplomatic line contains a reserved boundary or token")
    return left[-WINDOW:] + BOUNDARY + right[:WINDOW]


def encode(text):
    ids = [CLS, *map(ord, text), SEP]
    return ids + [0] * (SEQUENCE - len(ids)), [1] * len(ids) + [0] * (SEQUENCE - len(ids))


def prediction(logit):
    if not math.isfinite(logit):
        raise ValueError("Nonfinite boundary logit")
    e = math.exp(-abs(logit))
    probability = 1 / (1 + e) if logit >= 0 else e / (1 + e)
    return {
        "logit": logit,
        "nonbreaking_score": probability,
        "proposed_join": probability >= THRESHOLD,
    }


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batch(rows):
    import numpy as np

    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of line pairs")
    texts, ids, masks = [], [], []
    seen = set()
    for row in rows:
        name = row["id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Expected unique nonempty line pair IDs")
        seen.add(name)
        text = context(row["left"], row["right"])
        tokens, attention = encode(text)
        texts.append(text)
        ids.append(tokens)
        masks.append(attention)
    return texts, {"input_ids": np.asarray(ids, dtype=np.int64),
                   "attention_mask": np.asarray(masks, dtype=np.int64)}


def load_reference():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import CanineConfig, CanineModel

    source = Path(hf_hub_download(MODEL, "best_model.pt", revision=WEIGHTS_REVISION, token=False))
    if sha256(source) != WEIGHTS_SHA256:
        raise ValueError("Salamanca checkpoint checksum mismatch")
    threshold_path = hf_hub_download(MODEL, "threshold.json", revision=WEIGHTS_REVISION, token=False)
    if json.loads(Path(threshold_path).read_text())["threshold"] != THRESHOLD:
        raise ValueError("Salamanca threshold mismatch")
    config = CanineConfig.from_pretrained(BACKBONE, revision=BACKBONE_REVISION, token=False)

    class BoundaryClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.canine = CanineModel(config)
            self.classifier = torch.nn.Linear(config.hidden_size, 1)

        def forward(self, input_ids, attention_mask):
            output = self.canine(input_ids=input_ids, attention_mask=attention_mask)
            return self.classifier(output.last_hidden_state[:, 0]).squeeze(1)

    model = BoundaryClassifier()
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def onnx_predictions(path, inputs, threads):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    results = []
    length = len(inputs["input_ids"])
    for start in range(0, length, ONNX_BATCH):
        size = min(ONNX_BATCH, length - start)
        chunk = {name: values[start:start + size] for name, values in inputs.items()}
        if size < ONNX_BATCH:
            chunk = {name: np.pad(values, ((0, ONNX_BATCH - size), (0, 0)), mode="edge")
                     for name, values in chunk.items()}
        logits, = session.run(["logits"], chunk)
        if logits.shape != (ONNX_BATCH,):
            raise ValueError("Unexpected ONNX logits shape")
        results.extend(prediction(float(value)) for value in logits[:size])
    return results


def verify_export(graph):
    report = json.loads(graph.with_name("parity.json").read_text())
    if (report["schema"] != PARITY_SCHEMA
            or report["weights"]["sha256"] != WEIGHTS_SHA256
            or report["graph_input_shape"] != [ONNX_BATCH, SEQUENCE]
            or report["threshold"] != THRESHOLD
            or report["decision_mismatches"] != 0
            or not 0 <= report["max_logit_error"] <= MAX_LOGIT_ERROR
            or not report["pairs"]
            or report["graph_sha256"] != sha256(graph)):
        raise ValueError("ONNX graph does not match a passing Salamanca export receipt")


def reference_logits(model, inputs):
    import torch

    logits = []
    with torch.inference_mode():
        for start in range(0, inputs[0].shape[0], REFERENCE_BATCH):
            batch_inputs = tuple(tensor[start:start + REFERENCE_BATCH] for tensor in inputs)
            logits.extend(float(value) for value in model(*batch_inputs))
    return logits


def reference(rows, threads):
    import numpy as np
    import torch
    from transformers import CanineTokenizer

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    texts, inputs = batch(rows)
    tokenizer = CanineTokenizer.from_pretrained(BACKBONE, revision=BACKBONE_REVISION, token=False)
    original = tokenizer(texts, padding="max_length", max_length=SEQUENCE,
                         truncation=True, return_tensors="np")
    for name in inputs:
        if not np.array_equal(inputs[name], original[name]):
            raise ValueError(f"Portable CANINE tokenizer differs from upstream for {name}")

    model = load_reference()
    tensors = tuple(torch.from_numpy(value) for value in inputs.values())
    expected = [prediction(value) for value in reference_logits(model, tensors)]
    return model, tensors, inputs, expected


def export(output, rows, threads):
    import torch

    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    output.mkdir(parents=True)
    model, tensors, inputs, expected = reference(rows, threads)
    (output / "reference.json").write_text(json.dumps(
        [{"id": row["id"], **observed} for row, observed in zip(rows, expected, strict=True)],
        indent=2,
    ) + "\n")
    print(f"Reference logits captured for {len(rows)} pairs", flush=True)

    def gather_molecules(self, molecules, char_seq_length):
        # Equivalent to CANINE's repeat_interleave path at the pinned sequence
        # length. Its first molecule is the extra CLS position, and its last
        # molecule fills the final four text positions as well.
        rate = self.config.downsampling_rate
        last = SEQUENCE // rate - 1
        positions = torch.arange(SEQUENCE, device=molecules.device) // rate + 1
        return molecules.index_select(1, positions.clamp(max=last))

    model.canine._repeat_molecules = MethodType(gather_molecules, model.canine)
    rewritten = reference_logits(model, tensors)
    rewrite_error = max(abs(row["logit"] - value)
                        for row, value in zip(expected, rewritten, strict=True))
    if rewrite_error > 1e-6:
        raise RuntimeError("ONNX-friendly upsampling disagrees with unmodified CANINE")

    graph = output / "model.onnx"
    # Keep both dimensions fixed. Dynamic batch export changes broadcast ranks
    # in the traced final character attention graph.
    sample = tuple(tensor[:1].expand(ONNX_BATCH, -1).contiguous() for tensor in tensors)
    torch.onnx.export(
        model, sample, graph, dynamo=False, opset_version=17, input_names=list(inputs),
        output_names=["logits"],
    )
    actual = onnx_predictions(graph, inputs, threads)
    errors = [abs(a["logit"] - b["logit"]) for a, b in zip(expected, actual, strict=True)]
    switches = sum(a["proposed_join"] != b["proposed_join"]
                   for a, b in zip(expected, actual, strict=True))
    report = {
        "schema": PARITY_SCHEMA,
        "weights": {"repo": MODEL, "revision": WEIGHTS_REVISION, "sha256": WEIGHTS_SHA256,
                    "license": "CC-BY-4.0"},
        "backbone": {"repo": BACKBONE, "revision": BACKBONE_REVISION},
        "threshold": THRESHOLD,
        "graph_sha256": sha256(graph),
        "opset": 17,
        "graph_input_shape": [ONNX_BATCH, SEQUENCE],
        "pytorch_upsampling_rewrite_max_logit_error": rewrite_error,
        "max_logit_error": max(errors),
        "decision_mismatches": switches,
        "pairs": [{"id": row["id"], "input_ids": tokens.tolist(), "mask": mask.tolist(),
                   "reference": upstream, "onnx": portable}
                  for row, tokens, mask, upstream, portable in zip(
                      rows, inputs["input_ids"], inputs["attention_mask"], expected, actual, strict=True)],
    }
    (output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    if max(errors) > MAX_LOGIT_ERROR or switches:
        raise RuntimeError("Portable graph failed the upstream logit or decision check")
    print(f"CPU parity passes, max logit error {max(errors):.8g}, {switches} decision mismatches", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("export", help="Export pinned weights and check CPU parity")
    build.add_argument("output", type=Path)
    build.add_argument("--pairs", type=Path, help="JSON array with id, left, and right")
    infer = subcommands.add_parser("predict", help="Score supplied line pairs with an exported graph")
    infer.add_argument("graph", type=Path)
    infer.add_argument("pairs", type=Path)
    original = subcommands.add_parser("reference", help="Score pairs with the pinned PyTorch model")
    original.add_argument("pairs", type=Path)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4:
        parser.error("--threads must be between 1 and 4")
    rows = json.loads(args.pairs.read_text()) if args.pairs else PROBES
    if args.command == "export":
        export(args.output, rows, args.threads)
    else:
        if args.command == "reference":
            _, _, _, results = reference(rows, args.threads)
        else:
            verify_export(args.graph)
            _, inputs = batch(rows)
            results = onnx_predictions(args.graph, inputs, args.threads)
        print(json.dumps([{"id": row["id"], **result}
                          for row, result in zip(rows, results, strict=True)], indent=2))


if __name__ == "__main__":
    main()
