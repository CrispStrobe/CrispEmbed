"""Hosted test only. Run the Space Markdown task at a 4096-patch ceiling or --paper-full."""
import hashlib
import json
import os
import subprocess
import sys
import numpy as np

from ovis_markdown_compare import (ROOT, WORK, BUILD, OUT, PY, digest, run, hf, metrics,
                                   build_native, audit_prefill)
import ocr_quality
from ovisocr3_document_contract import observe_output
from ovisocr3_resolution import SPACE, PAPER

# Pinned original completion hashes from resolution run 50734675754.
IDS = {"paper": "d5640747de48822211da53db4f5ee2152b9a13b017480214d1cd5875d2a4bab3",
       "two-column": "71250634101dcfb26eae98850c4979512d2873f404126b8bc94fdcdd9b85746d"}
FULL = "--paper-full" in sys.argv
TARGET = "test-ovisocr3-markdown-paper" if FULL else "test-ovisocr3-markdown-4k"
if FULL:
    IDS = {"paper": "00d136548b4f8a8c6e23292881de1d8c8db9685ae460e30b708e11896ef97779"}


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def reference(columns):
    from pathlib import Path
    from PIL import Image
    from huggingface_hub import hf_hub_download, snapshot_download
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(4)
    snapshot = Path(snapshot_download(hf.source.MODEL, revision=hf.source.REVISION, token=False,
                                     allow_patterns=list(hf.source.metadata_files()) + ["model.safetensors"]))
    profile = hf.source.load_profile(snapshot, hf.source.MODEL, hf.source.REVISION)
    hf.source.verify_checkpoint(snapshot / "model.safetensors", profile)
    if hf.sha(snapshot / hf.TASK_PROMPT) != hf.PROMPT_SHA256:
        raise ValueError("Markdown task bytes differ")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    paper = Path(hf_hub_download("hugging-apps/ovisocr3", "examples/paper_page.png",
                                 repo_type="space", revision=SPACE, token=False))
    budget = dict(min_pixels=448**2, max_pixels=2880**2 if FULL else 4096 * 256)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, **budget)
    task = (snapshot / hf.TASK_PROMPT).read_text(encoding="utf-8").strip()
    for key, path, sha in [("two-column", ROOT / columns["source"], columns["source_sha256"]),
                           ("paper", paper, PAPER)]:
        if key not in IDS:
            continue
        if digest(path) != sha:
            raise ValueError("Input file drift")
        with Image.open(path) as original:
            image = original.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": task}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt", enable_thinking=False)
        if inputs["pixel_values"].shape[0] != (14628 if FULL else 4032):
            raise ValueError("Processor geometry drift")
        audit_prefill(key, model, snapshot, prompt, image, inputs, budget)
        scratch = WORK / key
        # Feed the exact decoded RGB bytes to stb, avoiding JPEG library drift.
        image.save(scratch / "rgb.png")
        (scratch / "prompt.txt").write_bytes(prompt.encode())
        np.savez(scratch / "inputs.npz", **{k: v.numpy() for k, v in inputs.items()})


def main():
    for key in ("HF_TOKEN", "HF_TOKEN_2", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    panel = json.loads((ROOT / "tests/regression/ocr-quality/panel.json").read_bytes())
    columns = next(c for c in panel["cases"] if c["id"] == "two-column-page")
    if os.environ.get("OVIS_4K_REFERENCE") == "1":
        reference(columns)
        return
    run("reference", PY, __file__, *sys.argv[1:], OVIS_4K_REFERENCE="1")
    model, env = build_native(TARGET)
    report = {}
    if FULL:
        env.update(CRISPEMBED_QWEN35_OCR_GRAPH_DECODER="1", CRISPEMBED_QWEN35_GRAPH_DECODER="1",
                   CRISPEMBED_QWEN35_VISION_PRECISE_ATTN="1")
    for key in IDS:
        scratch = WORK / key
        log = OUT / (key + ".log")
        with log.open("wb") as stream:
            subprocess.run(["stdbuf", "-oL", BUILD / TARGET, model, scratch / "rgb.png", "2048", "4"],
                           cwd=scratch, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=4200 if FULL else 1800)
        text = log.read_text()
        result = json.loads(next(l.split(" ", 1)[1] for l in text.splitlines()
                                 if l.startswith("OVIS3_QUALITY_RESULT ")))
        ids = result["token_ids"]
        decoded = bytes.fromhex(result["raw_text_utf8_hex"]).decode()
        observed = observe_output(decoded, ids, "stop" if result["stop_id"] is not None else "length",
                                  forced_eos=False)
        inputs = {}
        with np.load(scratch / "inputs.npz") as arrays:
            for name in ("input_ids", "mm_token_type_ids", "image_grid_thw", "pixel_values"):
                values = np.fromfile(scratch / (name + ".bin"), np.float32 if name == "pixel_values" else np.int32)
                inputs[name] = metrics(arrays[name], values)
        stages = [l for l in text.splitlines() if l.startswith(("PASS prefill.", "FAIL prefill."))]
        row = dict(output=observed, exact_ids=ids_digest(ids) == IDS[key], inputs=inputs,
                   prompt_equal=(scratch / "prompt.bin").read_bytes() == (scratch / "prompt.txt").read_bytes(),
                   prefill_pass=len(stages) == 40 and "MARKDOWN_PREFILL_FAILURES 0" in text,
                   prefill_sha256=digest(scratch / "prefill.gguf"), native_seconds=result["wall_seconds"])
        if key == "two-column":
            gold = (ROOT / columns["gold"]).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(gold).hexdigest() != columns["gold_sha256"]:
                raise ValueError("Gold changed")
            row["quality"] = ocr_quality.score(json.loads(gold), observed["upstream_default_markdown"],
                                               complete=observed["generation_complete"])
        report[key] = row
        hf.write_json(OUT / "page-report.json", report)
    if not all(row["exact_ids"] and row["prompt_equal"] and row["prefill_pass"]
               and all(v["max_abs"] == 0 for v in row["inputs"].values()) for row in report.values()):
        raise ValueError("Markdown page comparison differs. Keep the existing runtime limit.")


if __name__ == "__main__":
    main()
