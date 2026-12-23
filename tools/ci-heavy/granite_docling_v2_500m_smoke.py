#!/usr/bin/env python3
"""Replay the source Granite Docling V2 500M density route on one authored page."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / "tests/fixtures/ovisocr3-markdown-authored/structure.png"
IMAGE_SHA256 = "80a3c11b6cee88cde27a6f676f90d8e69d499d3aec5c2cdaf2c49f53df0ec35b"
IMAGE_RGB_SHA256 = "b52895a97e08dd695cefebf961d7dbb1bcbe96eb058d003ee32cf313c26f5a9a"
MODEL = "ibm-granite/granite-docling-v2-500m"
REVISION = "5c755096c2bda47ca448794fb842f758dd959a58"
FILES = {
    "chat_template.jinja": "a4b0bf4348b014acca131da664d05b61e39d5dc8af980f1913846a57ccc6d289",
    "config.json": "95410800f2199a6df5b83199712888c8384690f658edc8b8014997a97371b4c9",
    "generation_config.json": "a9841f04a9bdc454da2b014adabe9af0e2a8fa7b6a2672db28b61748628badc0",
    "processor_config.json": "cf36736a8c0cdc9cb2e357f293747d8d777e7b96b01c952e5eb569834ef259cd",
    "tokenizer_config.json": "3dbc3e8ffeec5820216ad7dbcf2aadb9c39e2d532ddc95d561693435df444924",
    "tokenizer.json": "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461",
    "model.safetensors": "eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338",
}
EOS = 100257
LIMIT = 320


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: source digest differs")


def capture():
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if transformers.__version__ != "5.23.0" or torch.__version__.split("+")[0] != "2.14.0":
        raise ValueError("Original CPU software versions differ")
    torch.set_num_threads(4)
    out = Path(os.environ["HEAVY_OUT"]) / "granite-docling-v2-500m-smoke.json"
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "model": MODEL, "revision": REVISION, "checkpoint_sha256": FILES["model.safetensors"],
        "image_sha256": IMAGE_SHA256, "image_rgb_sha256": IMAGE_RGB_SHA256,
        "task": "<doclang>", "eos_id": EOS, "token_limit": LIMIT,
        "framework": {"torch": torch.__version__, "transformers": transformers.__version__},
        "scope": "Original Transformers CPU F32, one authored structure page. No parse-quality or native claim.",
        "phase": "downloading",
    }

    def save():
        out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")

    save()
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), token=False))
    for name, digest in FILES.items():
        verify(snapshot / name, digest)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
    ).eval()
    if processor.tokenizer.eos_token_id != EOS or model.generation_config.eos_token_id != EOS:
        raise ValueError("Source EOS differs")
    with Image.open(IMAGE) as raw:
        image = raw.convert("RGB")
    if hashlib.sha256(image.tobytes()).hexdigest() != IMAGE_RGB_SHA256:
        raise ValueError("Decoded fixture RGB differs")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": report["task"]},
    ]}]

    def prepare(fine_route=False):
        return processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"fine_route": fine_route},
        )

    with torch.inference_mode():
        inputs = prepare()
        fine = bool(model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0])
        if fine:
            inputs = prepare(fine_route=True)
        report.update(
            phase="generating", fine_route=fine,
            input_fields={name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                 "sha256": hashlib.sha256(value.numpy().tobytes()).hexdigest()}
                          for name, value in inputs.items()},
            input_ids=inputs["input_ids"][0].tolist(),
        )
        save()
        output = model.generate(
            **inputs, max_new_tokens=LIMIT, do_sample=False, forced_eos_token_id=None,
        )
    ids = output[0, inputs["input_ids"].shape[1]:].tolist()
    if not ids or EOS in ids[:-1] or (ids[-1] != EOS and len(ids) != LIMIT):
        raise ValueError("Source generation has an unexpected ending")
    doclang = processor.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    report.update(
        phase="complete", token_ids=ids, finish_reason="eos" if ids[-1] == EOS else "length",
        raw_doclang=doclang, doclang=doclang.removesuffix(processor.tokenizer.eos_token),
    )
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-inputs", action="store_true")
    args = parser.parse_args()
    verify(IMAGE, IMAGE_SHA256)
    if args.validate_inputs:
        print("Verified the authored structure page SHA-256")
        return
    capture()


if __name__ == "__main__":
    main()
