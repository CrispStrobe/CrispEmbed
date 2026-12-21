"""Re-bake the two original document captures and replay the reviewed F16 weights."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from ocr_reference_recovery import ROOT, WORK, BUILD, OUT, PY, digest, run
import ovisocr3_markdown_hf_smoke as hf
import ovisocr3_quality_f16 as quality
from ovis_reference_replay import CAPTURES


def example_geometry(space, messages):
    from huggingface_hub import hf_hub_download
    from PIL import Image

    revision = "971a58106d546add1a230de2dd9936648c600f2b"
    report = {}
    for filename in ("paper_page.png", "financial_table.jpg", "handwriting.jpg",
                     "math_textbook.png", "magazine_page.png"):
        path = Path(hf_hub_download("hugging-apps/ovisocr3", "examples/" + filename,
                                    repo_type="space", revision=revision, token=False))
        with Image.open(path) as source:
            image = source.convert("RGB")
        messages[0]["content"][0]["image"] = image
        data = space.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt", enable_thinking=False)
        grid = data["image_grid_thw"][0].tolist()
        patches = int(np.prod(grid))
        report[filename] = dict(sha256=digest(path), size=image.size, grid=grid, patches=patches,
                                markdown_prompt_tokens=data["input_ids"].shape[1], fits_native=patches <= 1024)
    hf.write_json(OUT / "space-geometry.json", dict(revision=revision, examples=report))


def audit_prefill(key, model, snapshot, prompt, image, inputs, budget):
    """Match the Space's processor call, then observe the original F32 prefill."""
    from contextlib import ExitStack
    import gguf
    import torch
    from transformers import AutoProcessor

    scratch = WORK / key
    scratch.mkdir()
    space = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, **budget)
    task = (snapshot / hf.TASK_PROMPT).read_text(encoding="utf-8").strip()
    messages = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                             {"type": "text", "text": task}]}]
    packed = space.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt", enable_thinking=False)
    checks = {name: torch.equal(value, packed[name]) if name in packed else None for name, value in inputs.items()}
    checks["prompt"] = space.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) == prompt
    hf.write_json(OUT / (key + "-space-inputs.json"), checks)

    if not (OUT / "space-geometry.json").exists():
        example_geometry(space, messages)

    language, vision = model.model.language_model, model.model.visual
    arrays = {}

    def record(name, value):
        tensor = value[0] if isinstance(value, tuple) else value
        if name in arrays or not torch.isfinite(tensor).all():
            raise ValueError(name)
        arrays[name] = tensor.detach().float().cpu().contiguous().numpy().copy()

    def output(name):
        return lambda module, args, value: record(name, value)

    with torch.inference_mode(), ExitStack() as stack:
        def tap(handle):
            stack.callback(handle.remove)
        tap(vision.blocks[0].register_forward_pre_hook(lambda module, args: record("vision.embedded", args[0])))
        tap(language.register_forward_pre_hook(
            lambda module, args, kwargs: record("decoder.inputs_embeds", kwargs["inputs_embeds"]), with_kwargs=True))
        for label, blocks in (("vision", vision.blocks), ("decoder", language.layers)):
            for idx, block in enumerate(blocks):
                tap(block.register_forward_hook(output(f"{label}.layer.{idx}")))
        tap(vision.merger.register_forward_hook(output("vision.merger")))
        tap(language.norm.register_forward_hook(output("decoder.norm")))
        writer = gguf.GGUFWriter(str(scratch / "prefill.gguf"), "ovisocr3_prefill")
        for phase in ("prefill", "backend_off"):
            arrays.clear()
            positions = model._prepare_position_ids_for_generation(inputs["input_ids"], dict(inputs))
            prepared = model.prepare_inputs_for_generation(
                **inputs, position_ids=positions, use_cache=True, is_first_iteration=True, logits_to_keep=1)
            with torch.backends.mkldnn.flags(enabled=phase == "prefill"):
                model(**prepared)
            if len(arrays) != 40:
                raise ValueError("Incomplete original prefill")
            for name, value in arrays.items():
                if phase == "prefill" or name.startswith("vision.") or name == "decoder.norm":
                    writer.add_tensor(f"{phase}.{name}", value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


def metrics(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if a.shape != b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid trace")
    x, y = np.linalg.norm(a), np.linalg.norm(b)
    return dict(count=len(a), hf_norm=float(x), native_norm=float(y),
                cosine=float(a @ b / (x * y)) if x and y else None,
                max_abs=float(np.max(np.abs(a - b))), rms=float(np.sqrt(np.mean((a - b)**2))))


def compare(case, original, scratch, log):
    if digest(original / "capture.json") != CAPTURES[case["id"]]:
        raise ValueError("Original Markdown capture drift")
    gold = json.loads((original / "capture.json").read_text())
    row = quality.parse_native_result(log, dict(case, cap=hf.TOKEN_LIMIT, png_sha256=case["image_sha256"]))
    capture = dict(image_sha256=case["image_sha256"], rgb_sha256=row["rgb_sha256"],
                   raw_markdown=row["raw_text"], token_ids=row["token_ids"], forced_eos=False,
                   finish_reason="stop" if row["stop_id"] is not None else "length")
    if (scratch / "prompt.bin").read_bytes() != (original.parent / "rendered-prompt.txt").read_bytes():
        raise ValueError("Rendered prompt differs")
    inputs = {}
    with np.load(original / "inputs.npz", allow_pickle=False) as arrays:
        if not np.all(arrays["attention_mask"] == 1):
            raise ValueError("Unexpected padding")
        for key in ("image_grid_thw", "input_ids", "mm_token_type_ids", "pixel_values"):
            values = np.fromfile(scratch / (key + ".bin"), np.float32 if key == "pixel_values" else np.int32)
            inputs[key] = metrics(arrays[key], values)
    a, b = gold["token_ids"], row["token_ids"]
    scores = np.load(original / "logits.npy", mmap_mode="r")
    native = np.memmap(scratch / "logits.bin", dtype=np.float32, mode="r").reshape(len(b), 248320)
    steps = []
    for index, (left, right) in enumerate(zip(a, b)):
        steps.append(dict(step=index, hf_id=left, native_id=right,
                          hf_argmax=int(scores[index].argmax()), native_argmax=int(native[index].argmax()),
                          **metrics(scores[index], native[index])))
        if left != right:
            break
    return dict(inputs=inputs, matched_prefix_logits=steps, native=capture, exact=capture == gold,
                strict=hf.score(case, capture), border_only=hf.score(case, capture, presentation_only=True),
                original_border_only=hf.score(case, gold, presentation_only=True))


def build_native(target):
    # Verify the reviewed export. This run measures the current source independently.
    producer = json.loads(quality.NATIVE_MODEL_RECEIPT.read_text())["producer"]
    if quality.policy._canonical_sha256(producer) != quality.NATIVE_MODEL_PRODUCER_SHA256:
        raise ValueError("Export receipt drift")
    proof, _ = quality.native_audit.installed_hf_stop_probe(OUT)
    if digest(proof) != producer["hf_stop_runtime"]["proof_sha256"]:
        raise ValueError("Stop criterion drift")
    os.environ["CRISPEMBED_OVISOCR3_HF_STOP_PROOF"] = str(proof)
    model = WORK / "model.gguf"
    run("convert", PY, ROOT / "models/convert-qwen35-ocr-to-gguf.py", "--model", hf.source.MODEL,
        "--revision", hf.source.REVISION, "--profile", "ovisocr3-hf-reference", "--dtype", "f16", "--output", model)
    if digest(model) != producer["exports"]["f16"]["model_sha256"]:
        raise ValueError("F16 bytes differ")
    run("configure", "cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF", "-DGGML_BLAS=OFF", "-DCRISPEMBED_BUILD_SHARED=OFF")
    run("build", "cmake", "--build", BUILD, "--target", target, "--parallel", "3")
    env = quality.native_environment(quality.vision_env.reviewed_selection(producer))
    return model, env


def main():
    for key in ("HF_TOKEN", "HF_TOKEN_2", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    _, gold = hf.validate_inputs()
    if os.environ.get("OVIS_CAPTURE_PREFILL") == "1":
        contract, gold = hf.validate_inputs()
        hf.capture(contract, gold, OUT / "ovisocr3-markdown-hf-smoke", audit=audit_prefill)
        return
    run("original", PY, __file__, OVIS_CAPTURE_PREFILL="1")
    original = OUT / "ovisocr3-markdown-hf-smoke"
    if digest(original / "rendered-prompt.txt") != "890d3930713435978f292f4198aaa3ecc624dc80992647c5116fb10886633631":
        raise ValueError("Original prompt drift")
    model, env = build_native("test-ovisocr3-markdown")
    report = {}
    for case in gold["cases"]:
        key = case["id"]
        scratch = WORK / key
        for mode, flag in (("graph", "1"), ("scalar", "0")):
            env["CRISPEMBED_QWEN35_OCR_GRAPH_DECODER"] = flag
            log = OUT / (key + "-" + mode + ".log")
            with log.open("wb") as stream:
                subprocess.run([BUILD / "test-ovisocr3-markdown", model, hf.GOLD.parent / case["image"],
                                str(hf.TOKEN_LIMIT), "2"], cwd=scratch, env=env, check=True,
                               stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
            report[mode, key] = compare(case, original / key, scratch, log.read_text())
            text = log.read_text()
            rows = [line for line in text.splitlines() if line.startswith(("PASS prefill.", "FAIL prefill."))]
            if len(rows) != 40 or len({line.split()[1] for line in rows}) != 40:
                raise ValueError("Incomplete native prefill")
            report[mode, key]["prefill_sha256"] = digest(scratch / "prefill.gguf")
            report[mode, key]["prefill_pass"] = "MARKDOWN_PREFILL_FAILURES 0" in text
            report[mode, key]["space_inputs"] = json.loads((OUT / (key + "-space-inputs.json")).read_text())
            hf.write_json(OUT / ("comparison.json" if mode == "graph" else "scalar.json"),
                          {k: v for (m, k), v in report.items() if m == mode})
    if not all(row["exact"] and row["prefill_pass"] and all(row["space_inputs"].values())
               and all(v["max_abs"] == 0 for v in row["inputs"].values())
               for row in report.values()):
        raise ValueError("Original/native divergence, see comparison.json")


if __name__ == "__main__":
    main()
