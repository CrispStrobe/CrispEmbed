#!/usr/bin/env python3
"""Development-only pinned PP-DocLayoutV4 reference capture and native replay.

Requires torch, torchvision, Pillow, numpy, scipy, huggingface_hub and the
specific Transformers source identified below. It runs the original forward
model only; the native executable receives frozen raw tensors for postprocess.
"""
import argparse
import hashlib
import inspect
import json
import pathlib
import subprocess
import time

MODEL = "PaddlePaddle/PP-DocLayoutV4_safetensors"
REVISION = "129c3f7aa406953441d56d443ac6883733d69f24"
MODEL_SHA256 = "93a2f6c7a0bdfe5c1d362d8494f042529fe62418967adeaa9126450a48cc38ee"
TRANSFORMERS_REVISION = "be298fb8854d068d0f0eeeba29bbeedafb02b909"
PROCESSOR_BLOB = "819d629b06956dd8069180cead7a2cc1ae407031"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob(path):
    data = pathlib.Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def replay(binary, width, height, threshold, arrays, warp):
    """The executable is dependency-free; transmit full float32 precision."""
    n = arrays[0].shape[0]
    fields = [f"{width} {height} {n} {threshold} {int(warp is not None)}"]
    fields.extend(" ".join(format(float(v), ".9g") for v in x.reshape(-1)) for x in arrays)
    if warp is not None:
        fields.append(" ".join(format(float(v), ".9g") for v in warp))
    result = subprocess.run(
        [str(binary), "--replay"], input="\n".join(fields), text=True, capture_output=True,
        check=True, timeout=120
    )
    lines = result.stdout.splitlines()
    n_regions = int(lines[0])
    records = []
    for line in lines[1:n_regions + 1]:
        fields = line.split()
        if len(fields) != 16:
            raise ValueError(f"unexpected native result line: {line}")
        records.append(dict(query=int(fields[0]), label=int(fields[1]), rank=int(fields[2]),
                            score=float(fields[3]), quad=[float(v) for v in fields[4:12]],
                            box=[float(v) for v in fields[12:16]]))
    if len(records) != n_regions or len(lines) != 1 + n_regions + int(warp is not None):
        raise ValueError("unexpected native result record count")
    result_warp = [float(v) for v in lines[-1].split()] if warp is not None else None
    return records, result_warp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--snapshot", type=pathlib.Path, help="Local copy of the exact pinned snapshot")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("images", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or not 0 <= args.threshold <= 1:
        parser.error("invalid batch size, threads or threshold")
    if args.output.exists():
        parser.error("output already exists; choose a fresh directory")
    args.binary = args.binary.resolve()

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    torch.set_num_threads(args.threads)
    snapshot = args.snapshot or pathlib.Path(snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["model.safetensors", "config.json", "preprocessor_config.json"]
    ))
    model_sha = sha256_file(snapshot / "model.safetensors")
    if model_sha != MODEL_SHA256:
        raise ValueError(f"wrong model SHA-256: {model_sha}")
    processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    processor_sha = git_blob(inspect.getfile(type(processor)))
    if processor_sha != PROCESSOR_BLOB:
        raise ValueError(f"wrong image processor Git blob: {processor_sha}")
    model = AutoModelForObjectDetection.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.float32
    ).eval()
    if (model.config.model_type != "pp_doclayout_v4" or model.config.num_queries != 300
            or model.config.num_coords != 10 or model.config.num_labels != 25):
        raise ValueError("unexpected model configuration")

    args.output.mkdir(parents=True)
    records = []
    all_match = True
    for start in range(0, len(args.images), args.batch_size):
        paths = args.images[start:start + args.batch_size]
        images = [Image.open(path).convert("RGB") for path in paths]
        sizes = [(image.height, image.width) for image in images]
        inputs = processor(images=images, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = model(**inputs)
        t1 = time.perf_counter()
        expected = processor.post_process_object_detection(output, threshold=args.threshold, target_sizes=sizes)
        for i, (path, image) in enumerate(zip(paths, images)):
            arrays = [getattr(output, key)[i].detach().float().cpu().numpy() for key in
                      ("logits", "pred_boxes", "relative_order_logits", "successor_order_logits")]
            warp = None
            if output.warp_params is not None:
                warp = output.warp_params[i].detach().float().cpu().numpy()
            raw_path = args.output / f"page-{start + i:04d}.npz"
            raw = dict(zip(("logits", "pred_boxes", "relative_order_logits", "successor_order_logits"), arrays))
            raw["pixel_values"] = inputs.pixel_values[i].cpu().numpy()
            if warp is not None:
                raw["warp_params"] = warp
            np.savez(raw_path, **raw)
            ref = {k: v.detach().cpu().tolist() for k, v in expected[i].items()}
            native, native_warp = replay(args.binary, image.width, image.height, args.threshold, arrays, warp)
            structure_ok = ([x["label"] for x in native] == ref["labels"]
                            and [x["rank"] for x in native] == ref["order_seq"])
            count_ok = len(native) == len(ref["scores"])

            def max_error(key, ref_key, shape):
                if not count_ok:
                    return None
                if not native:
                    return 0.0
                actual = np.asarray([x[key] for x in native]).reshape(shape)
                expected_array = np.asarray(ref[ref_key]).reshape(shape)
                return float(np.max(np.abs(actual - expected_array)))

            errors = {
                "score": max_error("score", "scores", (-1,)),
                "quad": max_error("quad", "polygon_points", (-1, 4, 2)),
                "box": max_error("box", "boxes", (-1, 4)),
                "warp": (float(np.max(np.abs(np.asarray(native_warp) - np.asarray(ref["warp_params"]))))
                         if warp is not None else 0.0),
            }
            ok = bool(structure_ok and count_ok and errors["score"] <= 1e-6 and
                      errors["quad"] <= 0.002 and errors["box"] <= 0.002 and errors["warp"] <= 1e-6)
            all_match &= ok
            records.append(dict(input=str(path), input_sha256=sha256_file(path), width=image.width,
                                height=image.height, raw_file=raw_path.name, raw_sha256=sha256_file(raw_path),
                                reference=ref, native=native, native_warp=native_warp,
                                errors=errors, match=ok, batch_forward_ms=(t1 - t0) * 1000))
    report = dict(model=MODEL, revision=REVISION, model_sha256=model_sha,
                  transformers_revision=TRANSFORMERS_REVISION, transformers_version=transformers.__version__,
                  processor_blob=processor_sha, torch_version=torch.__version__,
                  config_sha256=sha256_file(snapshot / "config.json"),
                  preprocessor_sha256=sha256_file(snapshot / "preprocessor_config.json"),
                  binary_sha256=sha256_file(args.binary), threshold=args.threshold, batch_size=args.batch_size,
                  match=all_match, pages=records)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{sum(x['match'] for x in records)}/{len(records)} postprocessing matches")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
