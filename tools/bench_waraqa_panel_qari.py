#!/usr/bin/env python3
"""Hosted-GPU runner for Qari OCR (Qwen2-VL-2B-Instruct family) on frozen WARAQA crops.

Intended to run inside a hosted GPU session (e.g. Google Colab); it reads a
WARAQA-style manifest + crops directory, runs the prompt documented on the
Qari model cards for every line and writes JSONL records keyed by line id
(``id``, ``hyp``, ``wall_ms``, ``total_ms``, ``input_tokens``,
``generated_tokens``) plus a receipt-ready engine metadata JSON.  Score the
JSONL locally with::

  python3 tools/bench_waraqa_panel.py --manifest tests/results/waraqa/20270101/manifest.json \
      --engine predictions --predictions preds.jsonl --engine-meta engine.json \
      --label qari-ocr-0.2.2.1-vl-2b-instruct \
      --output tests/results/waraqa/20270101/cer-panel-qari-0.2.2.1.json --per-line

The v0.2.2.1 and v0.1 repos are PEFT LoRA adapters trained on
``unsloth/Qwen2-VL-2B-Instruct-unsloth-bnb-4bit``; they are loaded on the
bf16/fp16 ``Qwen/Qwen2-VL-2B-Instruct`` weights and merged (merge_and_unload).
Under transformers 5.x the base state dict names the language tower
``model.language_model.layers.*`` and the vision tower ``model.visual.*``
whereas the saved adapters use ``model.layers.*`` / ``visual.*``; the script
remaps those adapter keys before loading PEFT (0 missing keys after remap).
The v0.3 repo is a full Qwen2VLForConditionalGeneration checkpoint.
"""

import argparse
import json
import sys
import time
from pathlib import Path

MODELS = {
    "qari-v0.2.2.1": {
        "repo": "NAMAA-Space/Qari-OCR-0.2.2.1-VL-2B-Instruct",
        "adapter": True,
    },
    "qari-v0.3": {
        "repo": "NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct",
        "adapter": False,
    },
    "qari-v0.1": {
        "repo": "NAMAA-Space/Qari-OCR-0.1-VL-2B-Instruct",
        "adapter": True,
    },
}
BASE_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
PROMPT = (
    "Below is the image of one page of a document, as well as some raw textual "
    "content that was previously extracted for it. Just return the plain text "
    "representation of this document as if you were reading it naturally. Do not hallucinate."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--root", default="/content/waraqa-panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=999999)
    ap.add_argument("--max-new-tokens", type=int, default=2000)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    try:
        from peft import PeftModel
    except ImportError:
        PeftModel = None

    spec = MODELS[args.model]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and "T4" not in gpu:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float16
    print(f"[qari] model={args.model} repo={spec['repo']} gpu={gpu} dtype={dtype}", flush=True)

    repo = spec["repo"]
    adapter_remap = None
    if spec["adapter"]:
        if PeftModel is None:
            raise SystemExit("peft is required for adapter repos")
        import huggingface_hub
        from safetensors.torch import load_file, save_file

        base = Qwen2VLForConditionalGeneration.from_pretrained(
            BASE_MODEL, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa"
        )
        sd = load_file(huggingface_hub.hf_hub_download(repo, "adapter_model.safetensors"))
        names = set(base.state_dict())
        remapped = {}
        n_lang = n_vis = 0
        for k, v in sd.items():
            if k.startswith("base_model.model.model.layers.") and any(
                    n.startswith("model.language_model.layers.") for n in names):
                k = "base_model.model.model.language_model.layers." + k[len("base_model.model.model.layers."):]
                n_lang += 1
            elif k.startswith("base_model.model.visual.") and any(
                    n.startswith("model.visual.") for n in names):
                k = "base_model.model.model.visual." + k[len("base_model.model.visual."):]
                n_vis += 1
            remapped[k] = v
        local_dir = Path(f"/content/adapter_cache/{args.model}")
        local_dir.mkdir(parents=True, exist_ok=True)
        save_file(remapped, str(local_dir / "adapter_model.safetensors"))
        (local_dir / "adapter_config.json").write_text(
            Path(huggingface_hub.hf_hub_download(repo, "adapter_config.json")).read_text()
        )
        adapter_remap = {"language_keys": n_lang, "visual_keys": n_vis,
                         "reason": "transformers 5.x model.language_model/model.visual naming"}
        model = PeftModel.from_pretrained(base, str(local_dir))
        model = model.merge_and_unload()
        model.eval()
        processor = AutoProcessor.from_pretrained(repo)
        recipe = (f"base {BASE_MODEL} + PEFT adapter {repo} (key-remapped for "
                  f"transformers 5.x naming, merge_and_unload), {dtype}")
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            repo, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa"
        )
        model.eval()
        processor = AutoProcessor.from_pretrained(repo)
        recipe = f"weights {repo}, {dtype}"

    import huggingface_hub
    import peft
    import transformers

    meta = {
        "engine": "qari",
        "model": repo,
        "repo_revision": huggingface_hub.model_info(repo).sha,
        "base_model": BASE_MODEL if spec["adapter"] else None,
        "base_revision": huggingface_hub.model_info(BASE_MODEL).sha if spec["adapter"] else None,
        "recipe": recipe,
        "adapter_remap": adapter_remap,
        "prompt": PROMPT,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy (do_sample=False)",
        "runtime": {
            "host": "hosted GPU session",
            "gpu": gpu,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__ if spec["adapter"] else None,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
        },
    }
    Path(args.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)

    root = Path(args.root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = manifest["rows"][args.start:args.end]
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    print(f"[qari] slice {args.start}:{args.end} of {len(manifest['rows'])}, already done {len(done)}", flush=True)

    t_all = time.perf_counter()
    with out.open("a") as f:
        for row in rows:
            if row["id"] in done:
                continue
            img_path = root / "crops" / row["file"]
            if not img_path.exists():
                raise SystemExit(f"missing image {img_path}")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{img_path}"},
                    {"type": "text", "text": PROMPT},
                ],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
            )
            inputs = inputs.to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, generated_ids)]
            out_text = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            hyp = " ".join(out_text.split())
            rec = {
                "id": row["id"],
                "hyp": hyp,
                "wall_ms": wall_ms,
                "total_ms": wall_ms,
                "input_tokens": int(inputs.input_ids.shape[1]),
                "generated_tokens": int(trimmed[0].shape[0]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[qari] {row['id']} {wall_ms:.0f} ms gen={rec['generated_tokens']} hyp={hyp[:120]!r}", flush=True)

    print(f"[qari] done slice in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
