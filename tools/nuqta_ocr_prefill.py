#!/usr/bin/env python3
"""Replay the original prefill against existing Nuqta 0.8B anchors and export a small probe GGUF."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from nuqta_ocr_dump import SOURCE, UPSTREAM, check, digest, profile
from nuqta_ocr_propagate import anchor, sha

INPUT = "prefill.linear.1.input"
STATE = "prefill.cache.1.recurrent_states"
CONV = "prefill.cache.1.conv_states"
EMBEDS = "prefill.decoder.inputs_embeds"
MIXED = "prefill.linear.0.output"
LAYER = "prefill.decoder.layer.0"
PREFIX = "prefill.linear.1."
FRONT = ("input.image_grid_thw", "input.pixel_values", "input.mm_token_type_ids", "prefill.vision.merger", EMBEDS)
FIELDS = (*FRONT, "input.rgb", "input.input_ids", MIXED, LAYER, INPUT, PREFIX + "qkv", PREFIX + "a",
          PREFIX + "b", CONV, STATE)


def record(model, inputs):
    import torch

    values = {}

    def save(name, value):
        if name in values:
            raise ValueError(f"Repeated original tap {name}")
        values[name] = value.detach().cpu().numpy().copy()

    def hook(name):
        def observe(module, args, value):
            save(name, value[0] if isinstance(value, tuple) else value)
        return observe

    language = model.model.language_model
    second = language.layers[1].linear_attn
    with ExitStack() as stack:
        for module, name in [(model.model.visual.merger, "prefill.vision.merger"),
                             (language.layers[0].linear_attn, MIXED), (language.layers[0], LAYER),
                             (second.in_proj_qkv, PREFIX + "qkv"), (second.in_proj_a, PREFIX + "a"),
                             (second.in_proj_b, PREFIX + "b")]:
            stack.callback(module.register_forward_hook(hook(name)).remove)
        stack.callback(second.in_proj_qkv.register_forward_pre_hook(lambda m, args: save(INPUT, args[0])).remove)
        stack.callback(language.register_forward_pre_hook(
            lambda m, args, kw: save(EMBEDS, kw["inputs_embeds"]), with_kwargs=True).remove)
        with torch.inference_mode():
            positions = model._prepare_position_ids_for_generation(inputs["input_ids"], dict(inputs))
            prepared = model.prepare_inputs_for_generation(**inputs, position_ids=positions, use_cache=True,
                                                           is_first_iteration=True, logits_to_keep=1)
            output = model(**prepared)
            layer = output.past_key_values.layers[1]
            save(STATE, layer.recurrent_states)
            save(CONV, layer.conv_states)
            save("prefill.logits", output.logits[:, -1])
    return values


def capture(directory, image, model, out):
    import gguf
    import numpy as np
    import torch
    import transformers
    from PIL import Image

    receipt = json.loads((directory / "capture.json").read_text())
    taps = json.loads((directory / "taps.json").read_text())["tensors"]
    if (receipt["source_hashes"] != SOURCE or receipt["upstream_hashes"] != UPSTREAM
            or receipt["revision"] != profile.SOURCE_REVISION or receipt["upstream"] != profile.PREPROCESS_REVISION
            or digest(image) != receipt["image_sha256"] or torch.__version__ != receipt["versions"]["torch"]
            or transformers.__version__ != receipt["versions"]["transformers"] or receipt["threads"] != 4):
        raise ValueError("Wrong original or CPU environment")
    check(model, SOURCE)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    processor = transformers.AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    rgb = Image.open(image).convert("RGB")
    if list(rgb.size) != receipt["size"] or sha(rgb) != receipt["rgb_sha256"]:
        raise ValueError("Expected unscaled RGB crop")
    inputs = processor(text=[receipt["rendered_prompt"]], images=[rgb], return_tensors="pt",
                       return_mm_token_type_ids=True)
    network = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        model, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="eager").eval()
    arrays = record(network, inputs)
    arrays.update({"input." + k: v.numpy() for k, v in inputs.items()})
    arrays["input.rgb"] = np.asarray(rgb)
    for name, a in arrays.items():
        anchor(name, a, taps)
        if not np.isfinite(a).all():
            raise ValueError(name)
    if arrays["prefill.logits"].argmax() != receipt["f32"]["ids"][0]:
        raise ValueError("Original prefill decision changed")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "prefill.gguf"
    writer = gguf.GGUFWriter(str(path), "nuqta_ocr_prefill")
    for name in FIELDS:
        data = arrays[name].astype(np.float32)
        np.testing.assert_array_equal(arrays[name], data)
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(path)
    if len(reader.tensors) != len(FIELDS) or {t.name for t in reader.tensors} != set(FIELDS):
        raise ValueError("Wrong GGUF inventory")
    for tensor in reader.tensors:
        np.testing.assert_array_equal(tensor.data, arrays[tensor.name])
    result = dict(version=1, taps=digest(directory / "taps.json"), capture=digest(directory / "capture.json"),
                  sha256=digest(path), tensors={t.name: sha(t.data) for t in reader.tensors})
    (out / "prefill.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "image", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    capture(args.directory, args.image, args.model, args.output)
