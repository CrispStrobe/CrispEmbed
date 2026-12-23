#!/usr/bin/env python3
"""Dump a real upstream OpenGVLab/InternVL2-1B comparison reference.

This uses the pinned upstream remote-code model (not the numpy rewrite in
tools/dump_internvl2_reference.py) on one RGB page with the exact README
dynamic-tiling recipe. It records:

  * the normalized tile tensor (`tiles.f32`: n_tiles x 3 x 448 x 448 F32),
  * the exact upstream chat prompt token IDs (`prompt.ids`),
  * the free-running upstream completion token IDs (`completion.ids`),
  * a GGUF with per-tile vision stages, pixel-unshuffle/projector stages,
    teacher-forced decoder layer outputs, final norm and the C generated-
    position logits (the decode prefix is prompt + completion[:-1]).

Run only on a hosted CPU runner or an authorized machine.

  python tools/dump_internvl2_upstream_reference.py \
    --model /path/to/snapshot --image page.png --output ref.gguf \
    --result-json upstream.json --tiles-out tiles.f32 \
    --prompt-ids-out prompt.ids --completion-ids-out completion.ids \
    --max-new-tokens 128 --threads 4
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np

MODEL_REPO = "OpenGVLab/InternVL2-1B"
MODEL_REVISION = "0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187"
WEIGHTS_SHA256 = "9420916a7fab7d2009f7907cdffa341c9cb6be7c5e0cf4ee193de16fde647dea"
QUESTION = "Read all the text in this image. Output the exact text content only."
IMG_START = "<img>"
IMG_END = "</img>"
IMG_CONTEXT = "<IMG_CONTEXT>"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_ids(path, ids):
    Path(path).write_text(" ".join(str(int(x)) for x in ids) + "\n", encoding="utf-8")


def load_upstream_conversation(model_dir):
    path = Path(model_dir) / "conversation.py"
    spec = importlib.util.spec_from_file_location("internvl2_conversation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_transform(input_size):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
         if i * j <= max_num and i * j >= min_num},
        key=lambda x: x[0] * x[1],
    )
    best_diff = float("inf")
    best_ratio = (1, 1)
    area = orig_width * orig_height
    best = None
    for ratio in target_ratios:
        target_aspect = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - target_aspect)
        if diff < best_diff:
            best_diff = diff
            best = ratio
        elif diff == best_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best = ratio
    best_ratio = best or (1, 1)
    target_width = image_size * best_ratio[0]
    target_height = image_size * best_ratio[1]
    blocks = best_ratio[0] * best_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed.append(resized_img.crop(box))
    if use_thumbnail and len(processed) != 1:
        processed.append(image.resize((image_size, image_size)))
    return processed


def output_tensor(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="local snapshot at the pinned revision")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path, help="reference GGUF path")
    ap.add_argument("--result-json", required=True, type=Path)
    ap.add_argument("--tiles-out", required=True, type=Path)
    ap.add_argument("--prompt-ids-out", required=True, type=Path)
    ap.add_argument("--completion-ids-out", required=True, type=Path)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-patches", type=int, default=1)
    ap.add_argument("--max-patches", type=int, default=12)
    ap.add_argument("--skip-reference", action="store_true",
                    help="Run only prompt/completion (no stage GGUF); for local probing")
    args = ap.parse_args(argv)

    import gguf
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoTokenizer, GenerationConfig

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    started = time.perf_counter()

    model_dir = args.model
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"missing {weights}")
    weights_sha = sha256_file(weights)
    if weights_sha != WEIGHTS_SHA256:
        raise SystemExit(f"model.safetensors sha256 {weights_sha} != pinned {WEIGHTS_SHA256}")

    packages = {}
    import importlib.metadata
    for name in ("torch", "torchvision", "transformers", "tokenizers", "numpy", "Pillow", "safetensors",
                 "huggingface_hub", "accelerate", "einops", "timm", "gguf"):
        try:
            packages[name] = importlib.metadata.version(name)
        except Exception:
            packages[name] = None

    # Exact README preprocessing and prompt construction.
    image = Image.open(args.image).convert("RGB")
    if image.size == (0, 0):
        raise SystemExit("empty image")
    transform = build_transform(448)
    tiles_pil = dynamic_preprocess(image, min_num=args.min_patches, max_num=args.max_patches,
                                   image_size=448, use_thumbnail=True)
    pixel_values = torch.stack([transform(tile) for tile in tiles_pil]).contiguous().float()
    n_tiles = int(pixel_values.shape[0])
    n_image_tokens = n_tiles * 256
    if n_tiles <= 0:
        raise SystemExit("no tiles produced")
    print(f"image {image.size} -> {n_tiles} tiles ({n_image_tokens} image tokens)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
    conv_mod = load_upstream_conversation(model_dir)
    template = conv_mod.get_conv_template(model.template)
    template.system_message = model.system_message
    question = QUESTION
    if "<image>" not in question:
        question = "<image>\n" + question
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    image_tokens = IMG_START + IMG_CONTEXT * (model.num_image_token * n_tiles) + IMG_END
    query = query.replace("<image>", image_tokens, 1)
    prompt_enc = tokenizer(query, return_tensors="pt")
    input_ids = prompt_enc["input_ids"]
    attention_mask = prompt_enc["attention_mask"]
    prompt_ids = input_ids[0].tolist()
    print(f"prompt tokens: {len(prompt_ids)} ({n_tiles} tiles)", flush=True)

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.convert_tokens_to_ids(template.sep.strip()),
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
    )
    with torch.inference_mode():
        generated = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_cfg,
        )
    if isinstance(generated, dict):
        generated = generated.get("sequences", generated)
    completion_ids = generated[0].tolist() if generated.ndim == 2 else generated.tolist()
    # Some versions return prompt+completion; upstream chat treats the tensor as
    # the completion only, so keep that contract and record it verbatim.
    completion_text = tokenizer.batch_decode([completion_ids], skip_special_tokens=True)[0]
    completion_raw = tokenizer.decode(completion_ids, skip_special_tokens=False)
    print(f"completion tokens: {len(completion_ids)} | text={completion_text[:160]!r}", flush=True)

    args.tiles_out.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(pixel_values.numpy(), dtype=np.float32).tofile(args.tiles_out)
    write_ids(args.prompt_ids_out, prompt_ids)
    write_ids(args.completion_ids_out, completion_ids)

    result = {
        "schema": "crispembed.internvl2.upstream-reference.v1",
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "weights_sha256": weights_sha,
        "image": str(args.image),
        "image_sha256": sha256_file(args.image),
        "image_size": list(image.size),
        "n_tiles": n_tiles,
        "n_image_tokens": n_image_tokens,
        "max_new_tokens": args.max_new_tokens,
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "completion_text": completion_text,
        "completion_raw_text": completion_raw,
        "packages": packages,
        "platform": platform.platform(),
        "threads": args.threads,
        "template": getattr(model, "template", None),
        "system_message": getattr(model, "system_message", None),
        "prompt_sha256": sha256_bytes(json.dumps(prompt_ids).encode()),
        "completion_sha256": sha256_bytes(json.dumps(completion_ids).encode()),
    }

    if not args.skip_reference:
        tf_ids = prompt_ids + completion_ids[:-1]
        n_pred = len(completion_ids)
        tf = torch.tensor([tf_ids], dtype=torch.long)
        tf_attn = torch.ones_like(tf)
        image_flags = torch.ones((n_tiles, 1), dtype=torch.long)
        stages = {}
        handles = []

        def add(name, value):
            t = value.detach().float().cpu().numpy()
            stages[name] = np.ascontiguousarray(t)

        def on_embeddings(_m, _a, out):
            out = output_tensor(out)
            for t in range(out.shape[0]):
                add(f"vis_patch_embed_t{t}", out[t])

        def on_vis_layer(i):
            def hook(_m, _a, out):
                out = output_tensor(out)
                for t in range(out.shape[0]):
                    add(f"vis_layer_{i}_t{t}", out[t])
            return hook

        def on_mlp_pre(_m, args_):
            x = args_[0] if isinstance(args_, (tuple, list)) else args_
            x = x.detach().float().cpu().numpy()
            for t in range(x.shape[0]):
                stages[f"vis_pixel_unshuffle_t{t}"] = np.ascontiguousarray(x[t])

        def on_mlp(_m, _a, out):
            x = output_tensor(out).detach().float().cpu().numpy()
            for t in range(x.shape[0]):
                stages[f"vis_proj_output_t{t}"] = np.ascontiguousarray(x[t])
            stages["image_embeds"] = np.ascontiguousarray(x.reshape(-1, x.shape[-1]))

        def on_llm_layer(i):
            def hook(_m, _a, out):
                x = output_tensor(out).detach().float().cpu().numpy()
                stages[f"llm_layer_{i}"] = np.ascontiguousarray(x[0])
            return hook

        def on_norm(_m, _a, out):
            x = output_tensor(out).detach().float().cpu().numpy()
            stages["llm_output_norm"] = np.ascontiguousarray(x[0])

        vis = model.vision_model
        lm = model.language_model
        handles.append(vis.embeddings.register_forward_hook(on_embeddings))
        for i, layer in enumerate(vis.encoder.layers):
            handles.append(layer.register_forward_hook(on_vis_layer(i)))
        handles.append(model.mlp1.register_forward_pre_hook(on_mlp_pre))
        handles.append(model.mlp1.register_forward_hook(on_mlp))
        for i, layer in enumerate(lm.model.layers):
            handles.append(layer.register_forward_hook(on_llm_layer(i)))
        handles.append(lm.model.norm.register_forward_hook(on_norm))
        try:
            with torch.inference_mode():
                # Capture the language-model input embedding (pre-splice).
                emb = lm.get_input_embeddings()(tf)[0].detach().float().cpu().numpy()
                stages["llm_embed"] = np.ascontiguousarray(emb)
                out = model(
                    pixel_values=pixel_values,
                    input_ids=tf,
                    attention_mask=tf_attn,
                    image_flags=image_flags,
                    use_cache=False,
                    return_dict=True,
                )
        finally:
            for h in handles:
                h.remove()
        logits = out.logits[0].detach().float().cpu().numpy()
        if logits.shape[0] != len(tf_ids):
            raise RuntimeError(f"unexpected logits length {logits.shape} for T={len(tf_ids)}")
        stages["llm_logits"] = np.ascontiguousarray(logits[-n_pred:])
        print(f"captured {len(stages)} stages; logits rows={n_pred}", flush=True)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = gguf.GGUFWriter(str(args.output), "internvl2_ref")
        writer.add_string("general.name", MODEL_REPO.split("/")[-1].lower().replace("-", "_") + "_upstream_reference")
        writer.add_string("internvl2.reference.model", MODEL_REPO)
        writer.add_string("internvl2.reference.revision", MODEL_REVISION)
        writer.add_string("internvl2.reference.weights_sha256", weights_sha)
        writer.add_string("internvl2.reference.image_sha256", sha256_file(args.image))
        writer.add_uint32("internvl2.reference.n_tiles", n_tiles)
        writer.add_uint32("internvl2.reference.prompt_tokens", len(prompt_ids))
        writer.add_uint32("internvl2.reference.completion_tokens", n_pred)
        for name, arr in stages.items():
            writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32),
                              raw_dtype=gguf.GGMLQuantizationType.F32)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        result["reference_gguf"] = str(args.output)
        result["reference_gguf_sha256"] = sha256_file(args.output)
        result["stages"] = {k: list(v.shape) for k, v in stages.items()}
    else:
        result["reference_gguf"] = None
        result["reference_gguf_sha256"] = None
        result["stages"] = {}

    result["elapsed_s"] = round(time.perf_counter() - started, 2)
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "tiles": n_tiles, "prompt": len(prompt_ids),
                      "completion": len(completion_ids), "elapsed_s": result["elapsed_s"],
                      "completion_text": completion_text[:200]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
