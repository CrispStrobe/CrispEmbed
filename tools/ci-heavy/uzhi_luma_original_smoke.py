"""Compare single-page Markdown requests on two pinned upstream checkpoints."""

import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/regression/images/cc0/simple_table.jpg"
FIXTURE_SHA256 = "c3ade02d88e72d88b8c4c37271e906e3b02380732b138efd0ff9bba8a41e4ed8"
PROMPT_FILE = "prompts/document_markdown.txt"
EOS = [248044, 248046]
TOKEN_LIMIT = 256
SHARED_FILES = {
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    PROMPT_FILE: "dbf31d5899a86047ce0cd4d0d12cdc5616df1bea5d9a600b823098442c32997c",
}
CHECKPOINTS = {
    "Uzhi-AI/Uzhi-OCR-Luma-3.1": (
        "a6ea1b4e7edc2a6b88c6ca0c24a1b7d8062d7f22",
        {
            "config.json": "fd17d11b743352d8a45d90fda49ed6e83dcf43e10100478cd9f703d841d65d5c",
            "generation_config.json": "32adfa185e39bfd1ef206110d82574529a0c675ed8a682027a0bab8ce1ccbd01",
            "model.safetensors": "7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb",
        },
    ),
    "ATH-MaaS/OvisOCR3": (
        "5f6ce6932efee9ec10c30746db55bd780214b7fd",
        {
            "config.json": "37674e15aefced4df9aa8123f6634b7201d72756685e2e1b591d8f7d8d3b69bc",
            "generation_config.json": "c3ff3171724248f377efaf37197cce6f7bf1f4918a1ed3f31ef2ce53be91ecc1",
            "model.safetensors": "aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600",
        },
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 differs for {path.name}")


def main():
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(4)
    if transformers.__version__ != "5.16.1" or torch.__version__.split("+")[0] != "2.14.0":
        raise ValueError("Unexpected upstream framework version")
    verify(FIXTURE, FIXTURE_SHA256)
    with Image.open(FIXTURE) as source:
        image = source.convert("RGB")
    out = Path(os.environ["HEAVY_OUT"]) / "uzhi-ovis3-original-smoke.json"
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "framework": {"torch": torch.__version__, "transformers": transformers.__version__},
        "scope": "One public document fixture, single-pass Transformers CPU F32, no native or benchmark claim",
        "task": "document_markdown",
        "fixture_sha256": FIXTURE_SHA256,
        "token_limit": TOKEN_LIMIT,
        "image_pixels": {"min": 448**2, "max": 2880**2},
        "rows": [],
    }

    def save():
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    save()
    for repo, (revision, pins) in CHECKPOINTS.items():
        files = SHARED_FILES | pins
        root = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files), token=False))
        for name, digest in files.items():
            verify(root / name, digest)
        processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": (root / PROMPT_FILE).read_text(encoding="utf-8")}
        ]}]
        prompt = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(
            text=[prompt], images=[image], return_tensors="pt", return_mm_token_type_ids=True,
            images_kwargs={"min_pixels": 448**2, "max_pixels": 2880**2},
        )
        input_fields = {name: hashlib.sha256(value.numpy().tobytes()).hexdigest() for name, value in inputs.items()}
        row = {
            "repository": repo,
            "revision": revision,
            "model_sha256": pins["model.safetensors"],
            "rendered_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "input_sha256": input_fields,
            "image_grid": inputs["image_grid_thw"].tolist(),
            "phase": "generation",
        }
        report["rows"].append(row)
        save()
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            root, local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="eager",
        ).eval()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=TOKEN_LIMIT, do_sample=False, eos_token_id=EOS)
        ids = output[0, inputs["input_ids"].shape[1]:].tolist()
        finish = "eos" if ids and ids[-1] in EOS else "length" if len(ids) == TOKEN_LIMIT else "other"
        row.update(
            phase="complete", token_ids=ids, finish=finish,
            text=processor.tokenizer.decode(ids, skip_special_tokens=True),
        )
        save()
        del model
        gc.collect()
    first, second = report["rows"]
    report["same_prompt_and_processor_inputs"] = (
        first["rendered_prompt_sha256"] == second["rendered_prompt_sha256"]
        and first["input_sha256"] == second["input_sha256"]
    )
    save()
    if not report["same_prompt_and_processor_inputs"]:
        raise ValueError("Upstream processor inputs differ between the two checkpoints")


if __name__ == "__main__":
    main()
