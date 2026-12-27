#!/usr/bin/env python3
"""Replay a native block 0 boundary through the original 0.8B model and greedy decoder."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from nuqta_ocr_dump import SOURCE, check, digest, validate_ids
from nuqta_ocr_isolate import cache_rows, raw_tensor
from nuqta_ocr_operator_report import report
from nuqta_ocr_operators import PREFIX

BOUNDARY = PREFIX + "layer.0"
TRIALS = ("f32", "cascade", "precise")


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def anchor(name, array, taps):
    spec = taps[name]
    if (list(array.shape) != spec["shape"] or str(array.dtype) != spec["dtype"] or sha(array) != spec["sha256"]):
        raise ValueError(f"Original replay changed {name}")


def compare(got, expected):
    import numpy as np
    if got.shape != expected.shape or got.ndim != 2 or got.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError("Invalid propagated array")
    stats = cache_rows(got[None, None], expected[None, None])
    delta = np.abs(got - expected).astype(np.float64)
    return dict(max_abs=float(delta.max()), peak_row=int(delta.argmax()) // got.shape[-1],
                rms=float(np.sqrt(np.mean(delta ** 2))), mean_abs=float(delta.mean()),
                min_cos=stats["min_cos"], global_cos=stats["global_cos"], sha256=sha(got))


def generate(network, inputs, taps, limit, replacement=None):
    import torch

    values = {}

    def record(name):
        def observe(module, args, output):
            if name in values:
                raise ValueError(f"Repeated vision stage {name}")
            data = output.detach().cpu().numpy().copy()
            if name == BOUNDARY:
                anchor(name, data, taps)
                if replacement is not None:
                    if data.shape != replacement.shape or data.dtype != replacement.dtype:
                        raise ValueError("Unexpected native boundary")
                    values[name] = replacement.copy()
                    return torch.from_numpy(replacement.copy())
            values[name] = data
        return observe

    visual = network.model.visual
    if len(visual.blocks) != 12:
        raise ValueError("Wrong vision depth")
    with ExitStack() as stack:
        for i, block in enumerate(visual.blocks):
            stack.callback(block.register_forward_hook(record(PREFIX + f"layer.{i}")).remove)
        stack.callback(visual.merger.register_forward_hook(record(PREFIX + "merger")).remove)
        output = network.generate(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                                  return_dict_in_generate=True, output_scores=True)
    ids = output.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    validate_ids(ids, len(output.scores))
    for i, score in enumerate(output.scores):
        if score.shape != (1, 248320) or not torch.isfinite(score).all() or int(score.argmax()) != ids[i]:
            raise ValueError(f"Wrong score {i}")
        values[f"generated.scores.{i}"] = score.detach().cpu().numpy().copy()
    if len(values) != 13 + len(ids):
        raise ValueError("Missing propagation outputs")
    if replacement is None:
        for name, value in values.items():
            anchor(name, value, taps)
    return ids, values


def propagate(directory, image, model, raw, output=None):
    import torch
    import transformers
    from PIL import Image

    capture = json.loads((directory / "capture.json").read_text())
    taps = json.loads((directory / "taps.json").read_text())["tensors"]
    if (digest(image) != capture["image_sha256"] or torch.__version__ != capture["versions"]["torch"]
            or transformers.__version__ != capture["versions"]["transformers"] or capture["threads"] != 4):
        raise ValueError("Wrong source image or execution environment")
    check(model, SOURCE)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    processor = transformers.AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    rgb = Image.open(image).convert("RGB")
    if list(rgb.size) != capture["size"] or sha(rgb) != capture["rgb_sha256"]:
        raise ValueError("Expected an unscaled RGB crop")
    inputs = processor(text=[capture["rendered_prompt"]], images=[rgb], return_tensors="pt",
                       return_mm_token_type_ids=True)
    for name, value in inputs.items():
        anchor("input." + name, value.numpy(), taps)
    network = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        model, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager").eval()
    result = dict(taps=digest(directory / "taps.json"), capture=digest(directory / "capture.json"), trials={})
    with torch.inference_mode():
        ids, original = generate(network, inputs, taps, capture["max_new_tokens"])
        if ids != capture["f32"]["ids"]:
            raise ValueError("Original IDs changed")
        if output:
            save(output, "original", original)
        for mode in TRIALS:
            path = raw / (mode + "-raw")
            audit = report(directory, directory / (mode + ".ops"), path, True)
            x = raw_tensor(path, BOUNDARY, original[BOUNDARY].shape)
            if sha(x) != audit["results"][BOUNDARY]["sha256"]:
                raise ValueError("Wrong intervention")
            selected, values = generate(network, inputs, taps, capture["max_new_tokens"], x)
            if output:
                save(output, mode, values)
            # Scores remain comparable up to and including the first changed decision.
            first = next((i for i, (a, b) in enumerate(zip(ids, selected)) if a != b), None)
            if first is None and len(selected) != len(ids):
                raise ValueError("Unequal lengths without an EOS difference")
            depth = len(ids) if first is None else first + 1
            keep = [key for key in original if key.startswith(PREFIX)] + [f"generated.scores.{i}" for i in range(depth)]
            result["trials"][mode] = dict(ids=selected, text=processor.decode(selected, skip_special_tokens=True),
                                          first_difference=first, log_sha256=audit["log_sha256"],
                                          stages={k: compare(values[k], original[k]) for k in keep})
    return result


def save(output, mode, values):
    import numpy as np
    output.mkdir(parents=True, exist_ok=True)
    with (output / (mode + ".npz")).open("xb") as stream:
        np.savez(stream, **values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "image", "model", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    print(json.dumps(propagate(args.directory, args.image, args.model, args.raw, args.save), indent=2,
                     ensure_ascii=False, allow_nan=False))
