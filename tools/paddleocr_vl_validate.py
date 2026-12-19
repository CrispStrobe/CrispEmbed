#!/usr/bin/env python3
"""Capture the original PaddleOCR-VL request and compare native output/timing.

Run model work on hosted CI or an authorized machine, never on a constrained
shared host. The reference is the upstream remote code shipped with the pinned
checkpoint (trust_remote_code, F32, CPU): its own processor, chat template and
PaddleOCRVLForConditionalGeneration. Nothing in the forward graph is
reimplemented here. The script retains actual input IDs, grid, completion IDs,
terminal EOS, decoded raw/processed text, package versions, source hashes and
cold/warm timings. An optional stage GGUF for test-paddleocr-vl-stage-diff is
captured in a separate untimed pass, and that pass must reproduce the timed
output exactly.

  python tools/paddleocr_vl_validate.py reference --model SNAPSHOT \
    --repository PaddlePaddle/PaddleOCR-VL-1.8 --revision SHA --image line.png \
    --task ocr --output ref.json --dump-reference ref.gguf
  python tools/paddleocr_vl_validate.py compare --reference ref.json \
    --native build/test-paddleocr-vl-run --gguf paddleocr-vl-1.8-f32.gguf \
    --image line.png --output cmp.json [--stage-reference ref.gguf]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:",
           "chart": "Chart Recognition:", "spotting": "Spotting:", "seal": "Seal Recognition:"}
EOS = {2}
GATES = ["CRISPEMBED_PADDLEOCR_VL_PREPROC", "CRISPEMBED_PADDLEOCR_VL_INTERP_POS", "CRISPEMBED_PADDLEOCR_VL_EXACT_OPS",
         "CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15", "QWEN2VL_OCR_FORCE_CPU", "CRISPEMBED_MAX_PIXELS",
         "CRISPEMBED_NO_KV_CACHE", "CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM", "CRISPEMBED_PADDLEOCR_STD_PROMPT",
         "CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH", "CRISPEMBED_QWEN2VL_BENCH"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def edit_distance(left, right):
    if len(left) > len(right):
        left, right = right, left
    row = list(range(len(left) + 1))
    for i, value in enumerate(right, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(left, 1):
            old = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (value != other))
            previous = old
    return row[-1]


def text_metrics(expected, actual):
    words = expected.split()
    char_errors = edit_distance(expected, actual)
    word_errors = edit_distance(words, actual.split())
    return {
        "exact": expected == actual,
        "reference_chars": len(expected), "native_chars": len(actual),
        "reference_lines": len(expected.splitlines()), "native_lines": len(actual.splitlines()),
        "character_errors": char_errors, "word_errors": word_errors,
        "cer": char_errors / max(1, len(expected)), "wer": word_errors / max(1, len(words)),
    }


def median_warm(report):
    runs = report["timing"]["runs_ms"]
    if len(runs) < 2 or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in runs):
        raise ValueError("need a cold run and at least one positive finite warm timing")
    return statistics.median(runs[1:])


def machine_fingerprint():
    # Host identity is hashed, not published.
    value = platform.node() + "\n" + platform.machine() + "\n" + platform.processor()
    return hashlib.sha256(value.encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def packages():
    result = {}
    for name in ["torch", "torchvision", "transformers", "tokenizers", "numpy", "safetensors", "pillow",
                 "einops", "huggingface_hub", "gguf", "sentencepiece"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def reference(args):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model_dir = Path(args.model)
    source_files = ["config.json", "generation_config.json", "preprocessor_config.json", "chat_template.jinja",
                    "tokenizer.json", "tokenizer_config.json", "modeling_paddleocr_vl.py",
                    "image_processing_paddleocr_vl.py", "processing_paddleocr_vl.py",
                    "configuration_paddleocr_vl.py", "model.safetensors"]
    source_hashes = {name: sha256(model_dir / name) for name in source_files if (model_dir / name).is_file()}

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32,
                                                 attn_implementation=args.attention).eval()
    load_ms = (time.perf_counter() - started) * 1000
    tokenizer = processor.tokenizer
    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": PROMPTS[args.task]}]}]
    try:
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        template_source = "processor"
    except (AttributeError, ValueError):
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        template_source = "tokenizer"

    def predict():
        inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False, use_cache=True)
        ids = inputs["input_ids"][0].tolist()
        completion = output[0].tolist()[len(ids):]
        text = processor.batch_decode([completion], skip_special_tokens=True)[0]
        return inputs, ids, completion, text

    runs, results = [], []
    with torch.inference_mode():
        for _ in range(args.repeat):
            start = time.perf_counter()
            results.append(predict())
            runs.append((time.perf_counter() - start) * 1000)
    if any(r[2] != results[0][2] for r in results):
        raise RuntimeError("original model was not deterministic across measured runs")
    inputs, input_ids, completion, text = results[0]
    grid = inputs["image_grid_thw"][0].tolist()

    # Untimed pass recording the raw per-step greedy decision margin (top-1 minus
    # top-2 logit), so a native token divergence can be classified as a near-tie
    # or a real error. It must reproduce the timed output exactly.
    with torch.inference_mode():
        scored_inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
        scored = model.generate(**scored_inputs, max_new_tokens=args.max_tokens, do_sample=False, use_cache=True,
                                return_dict_in_generate=True, output_logits=True)
    if scored.sequences[0].tolist()[len(input_ids):] != completion:
        raise RuntimeError("reference margin pass changed the generated output")
    step_margins = []
    for logits in scored.logits:
        top = torch.topk(logits[0].float(), 2)
        step_margins.append({"top1": int(top.indices[0]), "top2": int(top.indices[1]),
                             "margin": float(top.values[0] - top.values[1])})

    stage = {}
    if args.dump_reference:
        handles = []

        def output_hook(name):
            def hook(_module, _args, output):
                if name in stage:
                    return
                value = output[0] if isinstance(output, tuple) else output
                if isinstance(value, (list, tuple)):
                    value = torch.cat(list(value), dim=0)
                if name == "llm_logits_last":
                    value = value[:, -1, :]
                stage[name] = value.detach().float().cpu().squeeze(0).numpy().copy()
            return hook

        vision = model.visual.vision_model

        def visual_input(_module, _positional, kwargs):
            if "input_patches" not in stage:
                pixels = kwargs["pixel_values"].detach().float().cpu()
                stage["input_patches"] = pixels.reshape(-1, pixels.shape[-3] * pixels.shape[-2] * pixels.shape[-1]).numpy().copy()

        def language_input(_module, _positional, kwargs):
            if "llm_embed" not in stage:
                stage["llm_embed"] = kwargs["inputs_embeds"].detach().float().cpu()[0].numpy().copy()
                pos = kwargs.get("position_ids")
                if pos is None or pos.ndim != 3 or pos.shape[0] != 3:
                    raise RuntimeError("unexpected reference mRoPE position layout")
                stage["mrope_positions"] = pos[:, 0, :].T.detach().float().cpu().numpy().copy()

        handles.append(model.visual.register_forward_pre_hook(visual_input, with_kwargs=True))
        handles.append(vision.embeddings.register_forward_hook(output_hook("vis_patch_embed")))
        handles.extend(layer.register_forward_hook(output_hook(f"vis_layer_{i}"))
                       for i, layer in enumerate(vision.encoder.layers))
        handles.append(vision.post_layernorm.register_forward_hook(output_hook("vis_post_layernorm")))
        handles.append(model.mlp_AR.register_forward_hook(output_hook("vis_merger_output")))
        handles.append(model.model.register_forward_pre_hook(language_input, with_kwargs=True))
        handles.extend(layer.register_forward_hook(output_hook(f"llm_layer_{i}"))
                       for i, layer in enumerate(model.model.layers))
        handles.append(model.model.norm.register_forward_hook(output_hook("llm_final_norm")))
        handles.append(model.lm_head.register_forward_hook(output_hook("llm_logits_last")))
        try:
            with torch.inference_mode():
                observed = predict()
        finally:
            for handle in handles:
                handle.remove()
        if observed[1] != input_ids or observed[2] != completion:
            raise RuntimeError("reference stage observer changed the generated output")

        import gguf
        args.dump_reference.parent.mkdir(parents=True, exist_ok=True)
        writer = gguf.GGUFWriter(str(args.dump_reference), "paddleocr_vl_ref")
        writer.add_string("paddleocr_vl.model", args.repository)
        writer.add_string("paddleocr_vl.model_revision", args.revision)
        writer.add_string("paddleocr_vl.task", args.task)
        writer.add_string("paddleocr_vl.dtype", "f32")
        writer.add_string("paddleocr_vl.attention", args.attention)
        writer.add_string("paddleocr_vl.image_sha256", sha256(args.image))
        stage["input_ids"] = np.asarray(input_ids, dtype=np.float32)
        stage["grid_thw"] = np.asarray(grid, dtype=np.float32)
        for name, value in stage.items():
            writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()

    eos = bool(completion and completion[-1] in EOS)
    report = {
        "schema": "crispembed.paddleocr_vl.request.v1", "engine": "original-python",
        "repository": args.repository, "revision": args.revision, "source_sha256": source_hashes,
        "modeling_module": type(model).__module__, "packages": packages(),
        "image_sha256": sha256(args.image), "original_size": list(Image.open(args.image).size),
        "task": args.task, "prompt": PROMPTS[args.task], "rendered_prompt": prompt_text,
        "template_source": template_source, "dtype": "f32", "device": "cpu", "attention": args.attention,
        "threads": args.threads, "machine_fingerprint": machine_fingerprint(), "platform": platform.platform(),
        "max_tokens": args.max_tokens, "grid_thw": grid, "input_ids": input_ids, "token_ids": completion,
        "raw_text": tokenizer.decode(completion, skip_special_tokens=False, clean_up_tokenization_spaces=False),
        "text": text, "eos": eos, "capped": not eos and len(completion) >= args.max_tokens,
        "step_margins": step_margins,
        "timing": {"load_ms": load_ms, "runs_ms": runs,
                   "scope": "resident processor+vision+prefill+decode+detokenize"},
        "stages": sorted(stage),
        "stage_reference_sha256": sha256(args.dump_reference) if args.dump_reference else None,
    }
    write_json(args.output, report)
    print(json.dumps({"output": str(args.output), "generated_tokens": len(completion), "eos": eos,
                      "grid_thw": grid, "warm_median_ms": median_warm(report), "stage_count": len(stage),
                      "text": text[:200]}, ensure_ascii=False))
    return 0


def patch_check(stage_reference, dump_path):
    """Native preprocessing (CRISPEMBED_DUMP_PATCHES) versus the original pixel_values."""
    import numpy as np
    import gguf
    reader = gguf.GGUFReader(str(stage_reference))
    tensors = {t.name: t for t in reader.tensors}
    expected = np.asarray(tensors["input_patches"].data, dtype=np.float32).reshape(-1)
    raw = Path(dump_path).read_bytes()
    header = np.frombuffer(raw[:16], dtype=np.int32)
    native = np.frombuffer(raw[16:], dtype=np.float32)
    result = {"native_patches": int(header[0]), "native_row": int(header[1]),
              "native_grid_hw": [int(header[2]), int(header[3])],
              "native_elements": int(native.size), "reference_elements": int(expected.size)}
    if native.size != expected.size:
        result.update({"same_shape": False, "pass": False})
        return result
    diff = np.abs(native - expected)
    result.update({"same_shape": True, "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                   "mismatched_values": int((diff > 0).sum()), "pass": bool(diff.max() == 0.0)})
    return result


def compare(args):
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    if sha256(args.image) != ref["image_sha256"]:
        raise ValueError("native image bytes differ from the frozen reference")
    env = {**os.environ, "QWEN2VL_OCR_FORCE_CPU": "1"}
    dump = Path(str(args.output) + ".native-patches.bin")
    if args.stage_reference:
        env["CRISPEMBED_DUMP_PATCHES"] = str(dump)
    command = [str(args.native), "--model", str(args.gguf), "--image", str(args.image), "--task", ref["task"],
               "--max-tokens", str(ref["max_tokens"]), "--threads", str(ref["threads"]),
               "--repeat", str(len(ref["timing"]["runs_ms"])), "--plain-greedy", "1" if args.plain_greedy else "0"]
    start = time.perf_counter()
    process = subprocess.run(command, env=env, capture_output=True)
    elapsed = (time.perf_counter() - start) * 1000
    # Raw bytes are retained: a native decode can emit an incomplete UTF-8
    # sequence; the parsed report then shows U+FFFD in its place.
    Path(str(args.output) + ".native.stderr.log").write_bytes(process.stderr)
    Path(str(args.output) + ".native.stdout.json").write_bytes(process.stdout)
    process.stdout = process.stdout.decode("utf-8", errors="replace")
    if process.returncode:
        write_json(args.output, {"status": "native_failed", "returncode": process.returncode,
                                 "command": command, "subprocess_ms": elapsed})
        return 2
    native = json.loads(process.stdout)
    keys = ["task", "prompt", "max_tokens", "grid_thw", "input_ids", "token_ids", "eos", "capped", "text", "raw_text"]
    checks = {key: key in ref and key in native and ref[key] == native[key] for key in keys}
    repeat_keys = ["grid_thw", "input_ids", "token_ids", "eos", "capped", "text", "raw_text"]
    checks["resident_repeat_stability"] = bool(native.get("runs")) and all(
        all(run.get(key) == native.get(key) for key in repeat_keys) for run in native["runs"])
    first_id_diff = next((i for i, (a, b) in enumerate(zip(ref["input_ids"], native["input_ids"])) if a != b),
                         None if len(ref["input_ids"]) == len(native["input_ids"])
                         else min(len(ref["input_ids"]), len(native["input_ids"])))
    first_token_diff = next((i for i, (a, b) in enumerate(zip(ref["token_ids"], native["token_ids"])) if a != b),
                            None if len(ref["token_ids"]) == len(native["token_ids"])
                            else min(len(ref["token_ids"]), len(native["token_ids"])))
    request_pass = all(checks.values()) and bool(native.get("eos")) and not native.get("capped", True)
    ref_ms, native_ms = median_warm(ref), median_warm(native)
    native["machine_fingerprint"] = machine_fingerprint()
    comparable = (ref.get("device") == native.get("device") == "cpu" and ref.get("threads") == native.get("threads")
                  and ref.get("machine_fingerprint") == native["machine_fingerprint"])
    report = {
        "schema": "crispembed.paddleocr_vl.request-comparison.v1",
        "checks": checks, "first_input_id_difference": first_id_diff,
        "first_completion_id_difference": first_token_diff,
        "reference_margin_at_first_difference": (ref["step_margins"][first_token_diff]
                                                 if first_token_diff is not None and "step_margins" in ref
                                                 and first_token_diff < len(ref["step_margins"]) else None),
        "reference_min_margin": (min(m["margin"] for m in ref["step_margins"])
                                 if ref.get("step_margins") else None),
        "reference_tokens": len(ref["token_ids"]), "native_tokens": len(native["token_ids"]),
        "text_metrics": text_metrics(ref["text"], native["text"]),
        "raw_text_metrics": text_metrics(ref["raw_text"], native["raw_text"]),
        "request_parity_pass": request_pass,
        "speed_comparable": comparable, "python_warm_median_ms": ref_ms, "native_warm_median_ms": native_ms,
        "native_over_python": native_ms / ref_ms,
        "native_environment": {key: env.get(key) for key in GATES},
        "reference_sha256": sha256(args.reference), "gguf_sha256": sha256(args.gguf),
        "native_executable_sha256": sha256(args.native), "command": command, "native_subprocess_ms": elapsed,
        "native": native,
        "qualification": {
            "representative_corpus_quality": "not established by one request",
            "intermediate_numerical_parity": "requires the stage comparison report",
            "all_backends_speed": "not established by one host/backend",
        },
    }
    if args.stage_reference:
        report["preprocessing"] = patch_check(args.stage_reference, dump)
    if args.gold:
        gold = Path(args.gold).read_text(encoding="utf-8")
        report["ground_truth"] = {"sha256": sha256(args.gold), "python": text_metrics(gold, ref["text"]),
                                  "native": text_metrics(gold, native["text"])}
    write_json(args.output, report)
    summary = {key: report[key] for key in ["request_parity_pass", "first_input_id_difference",
                                            "first_completion_id_difference", "speed_comparable",
                                            "native_over_python"]}
    summary["cer"] = report["text_metrics"]["cer"]
    if "preprocessing" in report:
        summary["preprocessing_pass"] = report["preprocessing"]["pass"]
    print(json.dumps(summary))
    return 0 if request_pass else 1


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference")
    ref.add_argument("--model", type=Path, required=True, help="local snapshot directory at --revision")
    ref.add_argument("--repository", required=True)
    ref.add_argument("--revision", required=True)
    ref.add_argument("--image", type=Path, required=True)
    ref.add_argument("--task", choices=list(PROMPTS), default="ocr")
    ref.add_argument("--max-tokens", type=positive_int, default=512)
    ref.add_argument("--threads", type=positive_int, default=4)
    ref.add_argument("--repeat", type=positive_int, default=2)
    ref.add_argument("--attention", choices=["eager", "sdpa"], default="eager")
    ref.add_argument("--output", type=Path, required=True)
    ref.add_argument("--dump-reference", type=Path)
    ref.set_defaults(run=reference)
    comp = commands.add_parser("compare")
    comp.add_argument("--reference", type=Path, required=True)
    comp.add_argument("--native", type=Path, required=True)
    comp.add_argument("--gguf", type=Path, required=True)
    comp.add_argument("--image", type=Path, required=True)
    comp.add_argument("--stage-reference", type=Path, help="reference GGUF: also compare native preprocessing")
    comp.add_argument("--plain-greedy", type=int, choices=[0, 1], default=1,
                      help="1: original greedy decode; 0: production generation defaults")
    comp.add_argument("--gold", type=Path, help="optional human-transcribed expected text")
    comp.add_argument("--output", type=Path, required=True)
    comp.set_defaults(run=compare)
    args = parser.parse_args(argv)
    if args.command == "reference" and args.repeat < 2:
        parser.error("--repeat needs at least 2 (cold and warm)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
