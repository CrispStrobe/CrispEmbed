"""Original OvisOCR3 with the Space processor on CPU. Measure the effect of max_pixels."""
import json
import os
from pathlib import Path
import time

import ovisocr3_markdown_hf_smoke as hf
from ovisocr3_document_contract import observe_output
import ocr_quality

SPACE = "971a58106d546add1a230de2dd9936648c600f2b"
PAPER = "fc92cd29cd1bb164b3b2cc434a5e6f9325a20b3c719c45d9051fa9f854f8aa04"


def main():
    for key in ("HF_TOKEN", "HF_TOKEN_2", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)
    import torch
    import transformers
    from PIL import Image
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(4)
    out = Path(os.environ["HEAVY_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    hf.validate_inputs()
    snapshot = Path(snapshot_download(hf.source.MODEL, revision=hf.source.REVISION, token=False,
                                     allow_patterns=list(hf.source.metadata_files()) + ["model.safetensors"]))
    profile = hf.source.load_profile(snapshot, hf.source.MODEL, hf.source.REVISION)
    hf.source.verify_checkpoint(snapshot / "model.safetensors", profile)
    if hf.sha(snapshot / hf.TASK_PROMPT) != hf.PROMPT_SHA256:
        raise ValueError("Markdown task bytes differ")
    prompt = (snapshot / hf.TASK_PROMPT).read_text(encoding="utf-8").strip()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    paper = Path(hf_hub_download("hugging-apps/ovisocr3", "examples/paper_page.png",
                                 repo_type="space", revision=SPACE, token=False))
    panel = json.loads((hf.ROOT / "tests/regression/ocr-quality/panel.json").read_bytes())
    columns = next(c for c in panel["cases"] if c["id"] == "two-column-page")
    gold_bytes = (hf.ROOT / columns["gold"]).read_bytes().replace(b"\r\n", b"\n")
    import hashlib
    if hashlib.sha256(gold_bytes).hexdigest() != columns["gold_sha256"]:
        raise ValueError("Two-column gold drift")
    report = dict(model=hf.source.MODEL, revision=hf.source.REVISION, space=SPACE,
                  runtime="CPU F32 SDPA, Space processor and Markdown settings",
                  torch=torch.__version__, transformers=transformers.__version__, max_new_tokens=4096, runs=[])
    for key, path, expected, gold in [
        ("paper", paper, PAPER, None),
        ("two-column", hf.ROOT / columns["source"], columns["source_sha256"], json.loads(gold_bytes)),
    ]:
        if hf.sha(path) != expected:
            raise ValueError("Input image drift")
        with Image.open(path) as source:
            image = source.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": prompt}]}]
        seen = set()
        for limit in (2880**2, 1024 * 256, 4096 * 256):
            processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                                      min_pixels=448**2, max_pixels=limit)
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt", enable_thinking=False)
            grid = inputs["image_grid_thw"][0].tolist()
            patches = int(inputs["pixel_values"].shape[0])
            if patches > limit // 256 or patches in seen:
                raise ValueError(f"Unapplied or duplicate image budget {limit}: {grid}")
            seen.add(patches)
            print(key, limit, grid, flush=True)
            start = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=4096, do_sample=False,
                                           temperature=None, top_p=None, top_k=None)
            ids = generated[0, inputs["input_ids"].shape[1]:].tolist()
            raw = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            reason = "stop" if ids[-1] in hf.STOPS else "length"
            if reason == "length" and len(ids) != 4096:
                raise ValueError("Unexpected generation stop")
            view = observe_output(raw, ids, reason, forced_eos=False)
            text = view["upstream_default_markdown"]
            row = dict(case=key, image_sha256=expected, max_pixels=limit, grid=grid, patches=patches,
                       seconds=time.monotonic()-start, prompt_ids=inputs["input_ids"][0].tolist(), output=view)
            if gold:
                row["quality"] = ocr_quality.score(gold, text, complete=view["generation_complete"])
            report["runs"].append(row)
            hf.write_json(out / "resolution.json", report)
            print(key, patches, reason, len(ids), flush=True)


if __name__ == "__main__":
    main()
