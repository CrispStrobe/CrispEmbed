#!/usr/bin/env python3
"""Capture bounded original OvisOCR3 Markdown inference on hosted CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen35_ovis3_profile as source
from ovisocr3_document_contract import CONTRACT, PROMPT_SHA256, STOPS, sha, strict_json, validate_contract
from ovisocr3_markdown_smoke import GOLD, score


TOKEN_LIMIT = 256
TASK_PROMPT = "prompts/document_markdown.txt"


def validate_inputs():
    contract = validate_contract(strict_json(CONTRACT.read_text(encoding="utf-8")))
    gold = strict_json(GOLD.read_text(encoding="utf-8"))
    if gold["protocol_sha256"] != sha(CONTRACT) or gold["task"] != contract["task"]["name"]:
        raise ValueError("Authored gold does not match the Markdown protocol")
    for case in gold["cases"]:
        if sha(GOLD.parent / case["image"]) != case["image_sha256"]:
            raise ValueError(f"{case['id']}: PNG bytes differ")
    source.metadata_files()
    return contract, gold


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def capture(contract, gold, out, *, audit=None):
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if transformers.__version__ != "5.16.1" or torch.__version__.split("+")[0] != "2.14.0":
        raise ValueError("Original CPU software versions differ")
    torch.set_num_threads(4)
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "model": source.MODEL,
        "revision": source.REVISION,
        "checkpoint_sha256": source.CHECKPOINT_SHA256,
        "gold_sha256": sha(GOLD),
        "protocol_sha256": gold["protocol_sha256"],
        "task": gold["task"],
        "scope": "Transformers eager CPU F32, bounded authored smoke. The full upstream vLLM protocol is separate.",
        "token_limit": TOKEN_LIMIT,
        "framework": {"torch": torch.__version__, "transformers": transformers.__version__},
        "cases": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)
    metadata = source.metadata_files()
    snapshot = Path(snapshot_download(source.MODEL, revision=source.REVISION, token=False,
                                      allow_patterns=list(metadata) + ["model.safetensors"]))
    source_profile = source.load_profile(snapshot, source.MODEL, source.REVISION)
    source.verify_checkpoint(snapshot / "model.safetensors", source_profile)
    if sha(snapshot / TASK_PROMPT) != PROMPT_SHA256:
        raise ValueError("Markdown task prompt bytes differ")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": (snapshot / TASK_PROMPT).read_text(encoding="utf-8")},
    ]}]
    prompt = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    (out / "rendered-prompt.txt").write_bytes(prompt.encode("utf-8"))
    report["rendered_prompt_sha256"] = sha(out / "rendered-prompt.txt")
    report["pixel_budget"] = {key: contract["processor"][key] for key in ("min_pixels", "max_pixels")}
    report["processor_class"] = type(processor).__name__
    report["image_processor_class"] = type(processor.image_processor).__name__
    write_json(out / "report.json", report)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).eval()
    for case in gold["cases"]:
        case_dir = out / case["id"]
        case_dir.mkdir()
        with Image.open(GOLD.parent / case["image"]) as image_source:
            image = image_source.convert("RGB")
        if image.size != (case["width"], case["height"]) or hashlib.sha256(image.tobytes()).hexdigest() != case["rgb_sha256"]:
            raise ValueError(f"{case['id']}: decoded RGB differs")
        inputs = processor(text=[prompt], images=[image], return_tensors="pt",
                           return_mm_token_type_ids=True, images_kwargs=report["pixel_budget"])
        if audit is not None:
            audit(case["id"], model, snapshot, prompt, image, inputs, report["pixel_budget"])
        arrays = {key: value.numpy() for key, value in inputs.items()}
        np.savez_compressed(case_dir / "inputs.npz", **arrays)
        row = {
            "id": case["id"],
            "grid": arrays["image_grid_thw"].tolist(),
            "inputs_sha256": sha(case_dir / "inputs.npz"),
            "phase": "generating",
        }
        report["cases"].append(row)
        write_json(out / "report.json", report)
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=TOKEN_LIMIT, do_sample=False, use_cache=True,
                eos_token_id=list(STOPS), forced_eos_token_id=None,
                output_logits=True, return_dict_in_generate=True,
            )
        ids = generated.sequences[0, arrays["input_ids"].shape[1]:].tolist()
        if not ids or len(generated.logits) != len(ids):
            raise ValueError("Original raw logit count differs from emitted IDs")
        stop = ids[-1] in STOPS
        if not stop and len(ids) != TOKEN_LIMIT:
            raise ValueError("Original generation ended without EOS or the configured cap")
        observed = {
            "image_sha256": case["image_sha256"],
            "rgb_sha256": case["rgb_sha256"],
            "raw_markdown": processor.tokenizer.decode(ids, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False),
            "token_ids": ids,
            "finish_reason": "stop" if stop else "length",
            "forced_eos": False,
        }
        write_json(case_dir / "capture.json", observed)
        row.update(phase="decoded", capture_sha256=sha(case_dir / "capture.json"),
                   scores=score(case, observed))
        write_json(out / "report.json", report)
        logits = torch.cat(generated.logits, dim=0).float().cpu().numpy()
        if logits.shape != (len(ids), model.config.text_config.vocab_size) or not np.isfinite(logits).all():
            raise ValueError("Original raw logits have unexpected shape or nonfinite values")
        np.save(case_dir / "logits.npy", logits, allow_pickle=False)
        row.update(phase="complete", logits_shape=list(logits.shape),
                   logits_sha256=sha(case_dir / "logits.npy"))
        write_json(out / "report.json", report)
        del generated, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-inputs", action="store_true")
    args = parser.parse_args()
    contract, gold = validate_inputs()
    if args.validate_inputs:
        print(f"Verified the pinned OvisOCR3 Markdown source contract and {len(gold['cases'])} PNG inputs")
        return
    capture(contract, gold, Path(os.environ["HEAVY_OUT"]) / "ovisocr3-markdown-hf-smoke")


if __name__ == "__main__":
    main()
