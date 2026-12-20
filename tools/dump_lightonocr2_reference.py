#!/usr/bin/env python3
"""Capture a real Transformers LightOnOCR-2-1B reference trace.

Uses the pinned processor chat template (the README image-only conversation),
the real PyTorch model and forward hooks: no reconstructed equations. The
reference is meant for stage attribution/trace parity, not for RL sampling or
publishing GGUF bytes. Defaults are deterministic greedy float32/eager CPU;
pass --dtype bfloat16 --device cuda --attn sdpa to mirror the CUDA README arm.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--model-revision", default=None)
    args = ap.parse_args()
    if not 1 <= args.max_new_tokens <= 2048:
        ap.error("bounded reference cap must be in [1, 2048]")
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("reference output directory must be empty; never overwrite a frozen receipt")

    import torch
    from PIL import Image
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
    import transformers

    torch.set_num_threads(4)
    torch.manual_seed(0)
    if args.device == "cpu":
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    args.output.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, dict] = {}

    def tensor_cpu(value):
        if isinstance(value, (tuple, list)):
            value = value[0]
        if hasattr(value, "last_hidden_state"):
            value = value.last_hidden_state
        if isinstance(value, torch.Tensor):
            return value.detach().to("cpu", dtype=torch.float32).numpy()
        return np.asarray(value, dtype=np.float32)

    def put(name: str, value) -> None:
        if name in arrays:
            return
        a = np.ascontiguousarray(tensor_cpu(value))
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite original stage {name}")
        np.save(args.output / f"{name}.npy", a, allow_pickle=False)
        arrays[name] = {"shape": list(a.shape), "count": int(a.size),
                        "sha256": sha256(args.output / f"{name}.npy")}

    model, loading = LightOnOcrForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=getattr(torch, args.dtype), attn_implementation=args.attn,
        local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("unexpected_keys") or loading.get("mismatched_keys"):
        raise ValueError(f"Original checkpoint did not load completely: {loading}")
    model.to(args.device).eval()
    processor = LightOnOcrProcessor.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False)
    image = Image.open(args.image).convert("RGB")
    # Exact README conversation: image-only user turn, which expands the pinned
    # chat template to <|im_start|>system<|im_end|>\n<|im_start|>user\n...
    conversation = [{"role": "user", "content": [{"type": "image", "image": image}]}]
    inputs = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: (v.to(args.device, dtype=getattr(torch, args.dtype))
                  if isinstance(v, torch.Tensor) and v.is_floating_point()
                  else v.to(args.device)) for k, v in inputs.items()}
    ids = inputs["input_ids"][0].tolist()
    image_token_id = getattr(processor, "image_token_id", 151655)
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    if not image_positions or image_positions != list(range(image_positions[0], image_positions[-1] + 1)):
        raise ValueError("Processor prompt does not contain one contiguous image placeholder span")
    expected_prefix = [151644, 8948, 151645, 198, 151644, 872, 198]
    expected_suffix = [151645, 198, 151644, 77091, 198]
    if ids[:len(expected_prefix)] != expected_prefix or ids[-len(expected_suffix):] != expected_suffix:
        raise ValueError("Processor prompt differs from the pinned README chat-template contract")
    put("prompt_ids", np.asarray(ids, dtype=np.int32))
    put("pixel_values", inputs["pixel_values"][0])

    hooks = []
    visual = model.model.vision_encoder
    projection = model.model.vision_projection
    language = model.model.language_model

    def output_hook(name):
        return lambda _m, _a, value: put(name, value)

    def patch_hook(_m, _a, value):
        # [1, D, Hp, Wp] -> [Hp*Wp, D] in row-major patch-grid order.
        put("patch_conv", value[0].permute(1, 2, 0).reshape(-1, value.shape[1]))

    hooks.append(visual.patch_conv.register_forward_hook(patch_hook))
    hooks.append(visual.ln_pre.register_forward_hook(output_hook("vis_ln_pre")))
    for index, layer in enumerate(visual.transformer.layers):
        hooks.append(layer.register_forward_hook(output_hook(f"vis_layer_{index}")))
    hooks.append(projection.norm.register_forward_hook(output_hook("proj_norm")))
    hooks.append(projection.register_forward_hook(output_hook("proj_out")))

    def first_hidden(args_, kwargs):
        value = args_[0] if args_ else kwargs["hidden_states"]
        # LightOnOcrModel passes inputs_embeds; Qwen3 layers may pass
        # hidden_states positionally or by keyword depending on version.
        return value

    hooks.append(language.layers[0].register_forward_pre_hook(
        lambda m, a, k: put("decoder_embed", first_hidden(a, k)), with_kwargs=True))
    for index, layer in enumerate(language.layers):
        hooks.append(layer.register_forward_hook(output_hook(f"llm_layer_{index}")))
    hooks.append(language.norm.register_forward_hook(output_hook("llm_final_norm")))

    vocab = int(model.config.text_config.vocab_size)
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs, do_sample=False, num_beams=1, use_cache=True,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=[151645, 151643], pad_token_id=151643,
            forced_eos_token_id=None, forced_bos_token_id=None,
            return_dict_in_generate=True, output_logits=True, logits_to_keep=1,
        )
    seconds = time.perf_counter() - start
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    for hook in hooks:
        hook.remove()
    output_ids = generated.sequences[0, len(ids):].tolist()
    if not output_ids or len(output_ids) > args.max_new_tokens:
        raise ValueError("unexpected generated ID count")
    if len(generated.logits) != len(output_ids):
        raise ValueError("Original generate did not return every decisive logit")
    for index, logits in enumerate(generated.logits):
        a = logits.detach().to("cpu", dtype=torch.float32)
        if a.ndim == 3:
            a = a[0, -1]
        elif a.ndim == 2:
            a = a[0]
        a = a.reshape(-1)
        if a.shape != (vocab,):
            raise ValueError(f"Unexpected logits shape at step {index}: {tuple(a.shape)}")
        if int(a.argmax()) != output_ids[index]:
            raise ValueError("Original IDs do not match full-vocabulary greedy raw logits")
        put(f"logits_step{index}", a)
    put("generated_ids", np.asarray(output_ids, dtype=np.int32))
    text = processor.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    (args.output / "decoded.txt").write_text(text, encoding="utf-8")
    (args.output / "forced-ids.txt").write_text(" ".join(map(str, output_ids)) + "\n", encoding="utf-8")
    config_path = args.model_dir / "config.json"
    checkpoint_path = args.model_dir / "model.safetensors"
    metadata = {
        "schema_version": 1,
        "kind": "lightonocr2-transformers-reference",
        "model_dir": str(args.model_dir),
        "model_revision": args.model_revision,
        "config_sha256": sha256(config_path) if config_path.exists() else None,
        "checkpoint_sha256": sha256(checkpoint_path) if checkpoint_path.exists() else None,
        "checkpoint_bytes": checkpoint_path.stat().st_size if checkpoint_path.exists() else None,
        "image_sha256": sha256(args.image),
        "image_size": list(image.size),
        "dtype": args.dtype,
        "device": args.device,
        "attention": args.attn,
        "do_sample": False,
        "use_cache": True,
        "max_new_tokens": args.max_new_tokens,
        "prompt_tokens": len(ids),
        "image_tokens": len(image_positions),
        "prompt_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "token_ids": output_ids,
        "decoded_sha256": sha256(args.output / "decoded.txt"),
        "forced_ids_sha256": sha256(args.output / "forced-ids.txt"),
        "seconds": seconds,
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__,
                     "python": platform.python_version()},
        "arrays": arrays,
    }
    (args.output / "reference.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"prompt_tokens": len(ids), "generated_tokens": len(output_ids),
                      "seconds": round(seconds, 3), "arrays": len(arrays)}), flush=True)


if __name__ == "__main__":
    main()
