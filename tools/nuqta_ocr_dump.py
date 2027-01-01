#!/usr/bin/env python3
"""Offline Nuqta 0.8B and 4B original BF16 and eager F32 controls for small RGB fixtures."""
import argparse
from functools import partial
import hashlib
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import qwen35_nuqta_profile as profile
from dump_qwen35_ocr_reference import dump_reference

SOURCE = {
    "config.json": "6dd1045d27e5808bd0feb0f7afd9afa680c2520c5ad48e8c10553f95efaf9fe7",
    "processor_config.json": "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    "generation_config.json": "e92258e3c39afbaa73fd53a98640c56f6d42fb091e1664697bd5396a1dcbb761",
    "tokenizer_config.json": "dcb88c4a1dff8096b6fd919e458d987351b499f86db65d1b997ed515a90cc35c",
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "model.safetensors.index.json": "d1beedff75456998c15ec7b3d6843b31dc74b8986747581834691ae711fe6b39",
    "model.safetensors": "5a1b7aa447e4e972ad2d0e3c88cb856706b21d4ef0be0ca972cff0c756e1061b",
}
UPSTREAM = {
    "preprocess.py": "83136c8f5191367474db3e0a1ef1da30d16b9d8089c940e8fc481453d62733cb",
    "backends.py": "1f2969e6f412243b41e33c3933a650460a1d09ac34c8bac6ce309fe4d16245e9",
}
STOPS = {248044, 248046}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(root, pins):
    for name, sha in pins.items():
        if digest(root / name) != sha:
            raise ValueError(f"Pin mismatch: {name}")


def upstream(root, name):
    path = root / name
    module = module_from_spec(spec_from_file_location(path.stem, path))
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != UPSTREAM[name]:
        raise ValueError(f"Pin mismatch: {name}")
    exec(compile(code, name, "exec"), module.__dict__)
    return module


def validate_ids(ids, count):
    if not ids or len(ids) != count or ids[-1] not in STOPS or STOPS.intersection(ids[:-1]):
        raise ValueError("Incomplete score history or wrong stop position")


def original_profile(large):
    if large:
        from nuqta_ocr_4b import FILES, WEIGHTS, REVISION
        pins = {**FILES, **{k: v[1] for k, v in WEIGHTS.items()}}
        return profile.LARGE_MODEL.removesuffix("-GGUF"), REVISION, pins, (24, 34)
    return profile.MODEL.removesuffix("-GGUF"), profile.SOURCE_REVISION, SOURCE, (12, 26)


def capture(root, source, image_path, out, limit=64, threads=4, *, large=False):
    import numpy as np
    import torch
    from transformers import AutoProcessor

    model_id, revision, pins, depths = original_profile(large)
    check(root, pins)
    if not 1 <= limit <= 256 or not 1 <= threads <= 8:
        raise ValueError("Diagnostic bounds exceeded")
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    prep = upstream(source, "preprocess.py")
    backend = upstream(source, "backends.py")
    rgb = prep.load_image(image_path)
    size = profile.target_size(*rgb.size)
    image = prep.prepare(rgb)
    if image.size != size:
        raise ValueError("Unexpected Nuqta resize")
    processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    template = partial(processor.apply_chat_template, enable_thinking=False, add_generation_prompt=True)
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": profile.PROMPT}]}]
    expected = template(messages, tokenize=True, return_dict=True, return_tensors="pt")
    if len(expected["pixel_values"]) > 1024:
        raise ValueError("Use a bounded crop for the small native vision path")
    out.mkdir(parents=True, exist_ok=False)
    prepared = out / "prepared.png"
    image.save(prepared)
    # Scope the Nuqta template to this invocation of the shared single-process dumper.
    with patch.object(AutoProcessor, "from_pretrained", return_value=processor), \
            patch.object(processor, "apply_chat_template", template):
        report = dump_reference(root, prepared, out / "reference.npz", profile.PROMPT, limit, threads)
    ids = report["generated_ids"][0]
    stages = report["stages"]
    validate_ids(ids, sum(name.startswith("generated.scores.") for name in stages))
    if (report["rendered_prompt"] != template(messages, tokenize=False)
            or set(report["generation_config"]["eos_token_id"]) != STOPS
            or (report["vision_layers"], report["decoder_layers"]) != depths):
        raise ValueError("Incompatible generation profile")
    with np.load(out / "reference.npz") as data:
        for name, tensor in expected.items():
            np.testing.assert_array_equal(data["input." + name], tensor.numpy())
        np.testing.assert_array_equal(data["input.rgb"], np.asarray(image))
        np.testing.assert_array_equal(data["input.mm_token_type_ids"], data["input.input_ids"] == 248056)
        for i, token in enumerate(ids):
            score = data[f"generated.scores.{i}"]
            if score.shape != (1, 248320) or score.argmax() != token:
                raise ValueError(f"Invalid original score row {i}")
    if large:
        # Release eager model hooks before allocating the independent BF16 backend.
        import gc
        gc.collect()
    # Execute the author's own backend. Observe its unmodified greedy sequences.
    original = backend.TransformersBackend(str(root), device_map="cpu")
    captured = []
    generate = original.model.generate

    def observe(**kwargs):
        for name, tensor in expected.items():
            if not torch.equal(kwargs[name], tensor):
                raise ValueError(f"Original backend changed {name}")
        result = generate(**kwargs, return_dict_in_generate=True, output_scores=True)
        captured.append(result)
        return result.sequences

    with patch.object(original.model, "generate", observe):
        text = original.generate([(image, profile.PROMPT)], max_new_tokens=limit)[0]
    result, = captured
    n = expected["input_ids"].shape[1]
    bf_ids = result.sequences[0, n:].tolist()
    validate_ids(bf_ids, len(result.scores))
    scores = torch.cat(result.scores).float().cpu().numpy()
    if (set(original.eos) != STOPS or not np.isfinite(scores).all()
            or scores.shape != (len(bf_ids), 248320) or scores.argmax(1).tolist() != bf_ids):
        raise ValueError("Invalid BF16 generation")
    np.savez(out / "bf16.npz", ids=bf_ids, scores=scores)
    summary = dict(source=model_id, revision=revision,
                   upstream=profile.PREPROCESS_REVISION, source_hashes=pins, upstream_hashes=UPSTREAM,
                   versions={k: version(k) for k in ("torch", "torchvision", "transformers", "tokenizers",
                                                     "numpy", "pillow", "gguf", "accelerate")},
                   threads=threads, max_new_tokens=limit, stops=sorted(STOPS), enable_thinking=False,
                   rendered_prompt=report["rendered_prompt"], image_sha256=digest(image_path),
                   rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(), size=list(image.size),
                   prompt_tokens=n, grid=expected["image_grid_thw"].tolist(), npz_stages=len(stages),
                   cached_vs_full_prefix_max_abs=report["cached_vs_full_prefix_max_abs"],
                   bf16=dict(ids=bf_ids, text=text), f32=dict(ids=ids, text=report["decoded"][0]),
                   artifacts={p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "capture.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("bf16", "f32")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream_src_nuqta", "image", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--4b", dest="large", action="store_true", help="require both original 4B shards")
    parser.add_argument("--limit", type=int, default=64, help="maximum number of generated tokens (1–256)")
    opt = parser.parse_args()
    capture(opt.model, opt.upstream_src_nuqta, opt.image, opt.output, limit=opt.limit, large=opt.large)
