#!/usr/bin/env python3
"""Compare a native PP-DocLayoutV4 runtime GGUF against pinned CPU float32 inference.

Use one original image per invocation. Both branches start from exactly the
same RGB8 bytes. --capture-only creates the reference without running native
code. Keep the output directory outside version control.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from pp_doclayout_v4_reference import (
    MODEL, MODEL_SHA256, PROCESSOR_BLOB, REVISION, TRANSFORMERS_REVISION, git_blob, sha256_file,
)

MODEL_BLOB = "96fc74977730d05756eedd8557bb484090bfd79d"
BACKBONE_BLOB = "439058abd77f12890e6c0dd2e7e22d8b92b1ac03"
SOURCE_FILES = {
    "model.safetensors": MODEL_SHA256,
    "config.json": "e127db48760be55219b4873cd0e01e2284f4a6539193967b50dbf81014cf0aae",
    "preprocessor_config.json": "48755e11ce7ce77d0a9438cc85d1f2350ec3d37d2fbacff82f38e0150d747f29",
}


def capture(snapshot, image, threshold, threads):
    import torch
    import torchvision
    import transformers
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    for name, digest in SOURCE_FILES.items():
        if sha256_file(snapshot / name) != digest:
            raise ValueError(f"unrecognized snapshot file: {name}")
    torch.set_num_threads(threads)
    processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model, diagnostics = AutoModelForObjectDetection.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.float32, output_loading_info=True
    )
    if any(diagnostics.values()):
        raise ValueError(f"model load failure: {diagnostics}")
    model.eval()
    net = model.model
    backbone = net.backbone.model
    for component, blob in [(processor, PROCESSOR_BLOB), (model, MODEL_BLOB), (backbone, BACKBONE_BLOB)]:
        if git_blob(inspect.getfile(type(component))) != blob:
            raise ValueError(f"source mismatch for {type(component)}; install Transformers {TRANSFORMERS_REVISION}")

    inputs = processor(images=[image], return_tensors="pt")
    stages = {}

    def record(name, tensor):
        # Flatten spatial dimensions into rows, retaining features as columns.
        if tensor.ndim == 4:
            tensor = tensor.permute(0, 2, 3, 1)
        stages[name] = tensor.detach().reshape(-1, tensor.shape[-1]).contiguous().numpy().copy()

    def watch(layer, name):
        layer.register_forward_hook(lambda module, args, output: record(name, output))

    record("pixels", inputs.pixel_values)
    watch(backbone.embedder, "stem")
    watch(backbone.encoder.stages[0], "stage1")
    for i in range(3):
        watch(backbone.encoder.stages[i + 1], f"backbone{i}")
        watch(net.encoder_input_proj[i], f"projection{i}")
        watch(net.decoder_input_proj[i], f"decoder_input_{i}")
    watch(net.encoder.aifi[0], "aifi")
    for i in range(2):
        watch(net.encoder.fpn_blocks[i], f"fpn{i}")

    with torch.inference_mode():
        output = model(**inputs)
        parsed = processor.post_process_object_detection(
            output, threshold=threshold, target_sizes=[(image.height, image.width)]
        )[0]
    for i, tensor in enumerate(output.encoder_last_hidden_state):
        record(f"encoder{i}", tensor)
    record("enc_outputs_class", output.enc_outputs_class)
    record("init_reference_points", output.init_reference_points)
    for i in range(6):
        record(f"decoder_{i}", output.intermediate_hidden_states[:, i])
        record(f"reference_{i}", output.intermediate_reference_points[:, i])
    record("final_logits", output.logits)
    record("final_boxes", output.pred_boxes)
    record("final_relative", output.relative_order_logits)
    record("final_successor", output.successor_order_logits)
    record("warp", parsed["warp_params"])
    stages["regions"] = np.column_stack([
        parsed["labels"].numpy(), parsed["order_seq"].numpy(), parsed["scores"].numpy(),
        parsed["polygon_points"].numpy().reshape(-1, 8), parsed["boxes"].numpy(),
    ]).astype(np.float32)
    return stages, dict(
        schema="crispembed.pp_doclayout_v4.forward.v1", model=MODEL, revision=REVISION, files=SOURCE_FILES, transformers_revision=TRANSFORMERS_REVISION,
        blobs=dict(model=MODEL_BLOB, processor=PROCESSOR_BLOB, backbone=BACKBONE_BLOB),
        torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__,
    )


def native(binary, gguf, rgb_path, width, height, threshold, trace):
    subprocess.run(
        [str(binary.resolve()), str(gguf), str(rgb_path), str(width), str(height), str(threshold), str(trace)],
        check=True, timeout=600, env={**os.environ, "CRISPEMBED_PP_DOCLAYOUT_V4": "1"},
    )
    stages = {}
    with trace.open("rb") as stream:
        while header := stream.readline(128):
            name, rows, channels = header.decode("ascii").split()
            n, c = int(rows), int(channels)
            if name in stages or n < 0 or c < 1 or n * c > 32_000_000:
                raise ValueError(f"invalid stage: {header!r}")
            stages[name] = np.fromfile(stream, dtype=np.float32, count=n * c).reshape(n, c)
    return stages


def compare(reference, actual):
    """Report each stage separately. Explicitly enforce decoded page agreement."""
    missing = set(reference) - set(actual)
    if missing:
        raise ValueError(f"missing native stages: {sorted(missing)}")
    for key in reference:
        for tensor in (reference[key], actual[key]):
            if not np.isfinite(tensor).all():
                raise ValueError(f"nonfinite values in {key}")
        if key != "regions" and reference[key].shape != actual[key].shape:
            raise ValueError(f"shape mismatch in {key}: {reference[key].shape} vs {actual[key].shape}")

    # The proposal score sort can permute near ties. Compare the same spatial
    # query on both sides, including both axes of each pairwise order head.
    def proposals(arrays):
        return np.argsort(-arrays["enc_outputs_class"].max(axis=1), kind="stable")[:300]

    expected_ids, ids = proposals(reference), proposals(actual)
    same_set = set(expected_ids) == set(ids)
    positions = {idx: pos for pos, idx in enumerate(ids)}
    permutation = [positions[idx] for idx in expected_ids] if same_set else None
    metrics = {}
    # Use execution order even though some reference fields are collected at
    # the end of the forward call.
    keys = [key for key in reference if key != "regions" and not key.startswith("decoder_input_")]
    split = keys.index("enc_outputs_class")
    keys[split:split] = [key for key in reference if key.startswith("decoder_input_")]
    for key in keys:
        target, test = reference[key], actual[key]
        if same_set and key.startswith(("init_reference", "reference_", "decoder_", "final_")):
            if not key.startswith("decoder_input_"):
                test = test[permutation]
                if key in ("final_relative", "final_successor"):
                    test = test[:, permutation]
        delta = np.subtract(target, test, dtype=np.float64)
        maximum = float(np.abs(delta).max())
        baseline = target
        if key == "final_successor":
            # Ignore the -10,000 mask when measuring relative error. A large
            # diagonal may otherwise conceal a broken off-diagonal prediction.
            baseline = target.copy()
            np.fill_diagonal(baseline, 0)
        rms = float(np.sqrt(np.mean(np.square(delta))))
        scale = max(1e-8, float(np.sqrt(np.mean(np.square(baseline, dtype=np.float64)))))
        metrics[key] = dict(shape=list(target.shape), ref_abs_max=float(np.abs(target).max()),
                            native_abs_max=float(np.abs(test).max()), max_abs=maximum, rmse=rms,
                            rel_rmse=rms / scale,
                            match=(maximum == 0 if key == "pixels" else maximum <= 1e-4 or rms / scale <= 0.001))
    first_failure = next((name for name, values in metrics.items() if not values["match"]), None)
    a, b = reference["regions"], actual["regions"]
    structure = np.array_equal(a[:, :2], b[:, :2])
    score_error = geom_error = None
    if structure:
        score_error = float(np.max(np.abs(a[:, 2] - b[:, 2]), initial=0))
        geom_error = float(np.max(np.abs(a[:, 3:] - b[:, 3:]), initial=0))
    decoded = structure and score_error <= 0.001 and geom_error <= 0.5 and metrics["warp"]["max_abs"] <= 0.001
    return dict(stages=metrics, first_failure=first_failure, same_proposals=same_set,
                region_fields=["label", "reading_rank", "score", "x1", "y1", "x2", "y2", "x3", "y3", "x4",
                               "y4", "left", "top", "right", "bottom"],
                reference_warp=reference["warp"][0].tolist(), native_warp=actual["warp"][0].tolist(),
                reordered_queries=int((ids != expected_ids).sum()), reference_regions=a.tolist(),
                native_regions=b.tolist(), structure=structure, score_max_abs=score_error,
                region_max_abs_px=geom_error, decoded_match=decoded,
                match=bool(same_set and first_failure is None and decoded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    if not args.capture_only and (not args.binary or not args.gguf):
        parser.error("--binary and --gguf are required for native comparison")
    if args.threads < 1 or not 0 <= args.threshold <= 1:
        parser.error("invalid threshold or thread count")
    args.output.mkdir(parents=True)
    image = Image.open(args.image).convert("RGB")
    rgb = args.output / "page.rgb"
    rgb.write_bytes(image.tobytes())
    expected, report = capture(args.snapshot, image, args.threshold, args.threads)
    raw = args.output / "reference.npz"
    np.savez(raw, **expected)
    repo = Path(__file__).resolve().parents[1]
    sources = [*sorted((repo / "src").glob("pp_doclayout_v4*.cpp")),
               *sorted((repo / "src").glob("pp_doclayout_v4*.h")),
               repo / "models/convert-pp-doclayout-v4-to-gguf.py",
               repo / "tests/test_pp_doclayout_v4_forward.cpp", repo / "tests/pp_doclayout_v4_preprocess.h",
               repo / "tools/pp_doclayout_v4_reference.py", Path(__file__).resolve()]
    report.update(source_sha256={p.relative_to(repo).as_posix(): sha256_file(p) for p in sources},
                  input_sha256=sha256_file(args.image), rgb_sha256=sha256_file(rgb),
                  width=image.width, height=image.height, threshold=args.threshold,
                  reference_sha256=sha256_file(raw), capture_only=args.capture_only)
    if not args.capture_only:
        trace = args.output / "native.bin"
        actual = native(args.binary, args.gguf, rgb, image.width, image.height, args.threshold, trace)
        report.update(binary_sha256=sha256_file(args.binary), gguf_sha256=sha256_file(args.gguf),
                      trace_sha256=sha256_file(trace), **compare(expected, actual))
        print(f"first failing stage: {report['first_failure']}; decoded match: {report['decoded_match']}")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if args.capture_only or report["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
