#!/usr/bin/env python3
"""OXR-1.0 exact smaller-than-F16 candidate: final-position logits vs original F32.

Runs the pinned original Python OXR-1.0 model (F32, CPU) over all five frozen
cases and captures the raw lm_head logits at every generated position through a
forward hook (the same tensor position as the stage dump). Then converts the
pinned checkpoint to F32, quantizes the exact `f16layers_q8head_lmhead_f16`
recipe from that source, runs native `test-oxr-logits-dump` for every generated
position on CPU or CUDA, and scores per-position logits against the original.
A separate unobserved native run records clean CPU/CUDA latency. Full raw
logits hashes and every generated position's metrics are retained; raw rows
stay in hosted scratch because the five-case vocabulary stream is ~560 MB per
side.

    OXR_FINAL_DEVICE=cpu|cuda python tools/kaggle/oxr-final-logits/run.py BUILD_DIR
"""
import gc
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "oxr-kaggle-final-logits-v2"
DEVICE = os.environ.get("OXR_FINAL_DEVICE", "cpu")
COMMIT = os.environ.get("OXR_COMMIT")
RECIPE = "f16layers_q8head_lmhead_f16"
QARGS = ["--tensor-type", "llm.model.layers.*.*_proj.weight=f16",
         "--tensor-type", "llm.lm_head.weight=f16"]
QENV = {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0", "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}
EXPECTED_F32_SHA = "bc4d4e1916196f313ad0e063ef77032c31c7c401af01de90ccf52e4e9e4d6273"
EXPECTED_CANDIDATE_SHA = "aeec9184494722fc5f81ef97b4cd15d53e6de33c23b5436d8b24ca5da6844225"
ORDER = ["german", "formula", "japanese", "table", "receipt"]
IMAGES = {
    "formula": "formula_quadratic.png", "table": "cc0/simple_table.jpg",
    "japanese": "japanese_print.png", "receipt": "cc0/receipt_example.png",
    "german": "cc0/german_official_print.jpg",
}
SCRATCH = Path(os.environ.get("OXR_FINAL_SCRATCH", "/kaggle/temp/oxr-final-logits"))
OUT = Path(os.environ.get("OXR_FINAL_OUT", f"/kaggle/working/oxr-final-logits-{DEVICE}"))
REPORT = {"script_version": SCRIPT_VERSION, "commit": COMMIT, "device": DEVICE,
          "gpu": os.environ.get("OXR_GPU"), "platform": platform.platform(),
          "cpu_count": os.cpu_count(), "build_mode": "portable",
          "recipe": RECIPE, "quantize": {"type": "q8_0", "env": QENV, "args": QARGS},
          "original_model": {"id": "SoMarkAI/OXR-1.0",
                             "revision": "c708407f9d2b4df658f2543d9132b62bb7221df4",
                             "dtype": "f32", "device": "cpu", "attention": "sdpa", "threads": 4},
          "cases": {}, "resources": {}}


def mem_total_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1])
    return None


def update_resources():
    resources = REPORT["resources"]
    resources["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resources["children_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    resources["mem_total_kib"] = mem_total_kib()
    try:
        resources["scratch_free_bytes"] = shutil.disk_usage(SCRATCH).free if SCRATCH.exists() else None
    except OSError:
        resources["scratch_free_bytes"] = None


def save(phase):
    REPORT["phase"] = phase
    update_resources()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(REPORT, indent=2, ensure_ascii=False) + "\n")
    print(f"== {phase}", flush=True)


def gpu_memory_used_mib():
    if DEVICE != "cuda":
        return None
    try:
        value = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        return int(value)
    except Exception:
        return None


def run(command, timeout=3600, env=None, log_name=None):
    print("+", *command, flush=True)
    log = SCRATCH / (log_name or "step.log")
    started = time.monotonic()
    peak_rss_kib = 0
    peak_gpu_mib = gpu_memory_used_mib() or 0
    with log.open("w") as stream:
        process = subprocess.Popen([str(c) for c in command], stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, text=True)

        def monitor():
            nonlocal peak_rss_kib, peak_gpu_mib
            status = Path(f"/proc/{process.pid}/status")
            while process.poll() is None:
                try:
                    for line in status.read_text().splitlines():
                        if line.startswith("VmRSS:"):
                            peak_rss_kib = max(peak_rss_kib, int(line.split()[1]))
                except OSError:
                    pass
                if DEVICE == "cuda":
                    used = gpu_memory_used_mib()
                    if used is not None:
                        peak_gpu_mib = max(peak_gpu_mib, used)
                time.sleep(0.2)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            rc = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            rc = -9
        thread.join(timeout=1)
    meta = Path(str(log) + ".meta.json")
    meta.write_text(json.dumps({"returncode": rc, "seconds": round(time.monotonic() - started, 3),
                                "peak_rss_kib": peak_rss_kib, "peak_gpu_used_mib": peak_gpu_mib}) + "\n")
    return rc, log.read_text(errors="replace"), round(time.monotonic() - started, 3), \
        {"peak_rss_kib": peak_rss_kib, "peak_gpu_used_mib": peak_gpu_mib}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_original(checkpoint, oxr_validate, threads=4):
    import torch
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    model_class = get_class_from_dynamic_module("modeling_oxr.OXR", str(checkpoint), local_files_only=True)
    config_module = sys.modules[model_class.__module__.rsplit(".", 1)[0] + ".configuration_oxr"]
    config = config_module.OXRConfig.from_pretrained(str(checkpoint), local_files_only=True)
    config.llm_config._attn_implementation = "sdpa"
    model = model_class.from_pretrained(str(checkpoint), config=config, trust_remote_code=True,
                                        local_files_only=True, dtype=torch.float32,
                                        attn_implementation={"": "eager", "llm_config": "sdpa",
                                                             "vit_config": "eager"}).to(device="cpu", dtype=torch.float32).eval()
    remote = sys.modules[model_class.__module__]
    vocabulary = model.config.visual_vocab_size
    model.indicator_token_indices = torch.arange(vocabulary - len(remote.INDICATOR_IDS), vocabulary,
                                                 dtype=torch.long, device="cpu")
    for name, module in model.named_modules():
        if isinstance(module, remote.VisionRotaryEmbedding):
            module.inv_freq = remote.VisionRotaryEmbedding(module.dim, module.theta).inv_freq.to("cpu")
    if int(model.indicator_token_indices.min()) < 0 or int(model.indicator_token_indices.max()) >= model.vte.num_embeddings:
        raise ValueError("visual indicator indices fall outside the visual embedding table")
    model_source = Path(sys.modules[type(model).__module__].__file__)
    if sha256(model_source) != oxr_validate.sha256(checkpoint / "modeling_oxr.py"):
        raise ValueError("loaded OXR model code differs from authenticated checkpoint source")
    if model.llm.generation_config.use_cache is not False:
        raise ValueError("source-default generation cache setting changed from pinned use_cache=False")
    return model


def scores_sha256(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(np.ascontiguousarray(row, dtype="<f4").tobytes())
    return digest.hexdigest()


def original_scores(model, image_path, ref, cid):
    import torch
    from PIL import Image
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": ref["prompt"]}]}]
    options = {"do_sample": False, "repetition_penalty": ref["repetition_penalty"],
               "eos_token_id": [151643, 151645], "pad_token_id": 151643,
               "max_new_tokens": ref["max_tokens"], "use_cache": True}
    captured = []

    def observe_lm_head(_module, _inputs, output):
        value = output[0] if isinstance(output, (tuple, list)) else output
        if value.ndim == 3:
            row = value[0, -1, :]
        elif value.ndim == 2:
            row = value[-1, :]
        else:
            raise RuntimeError(f"{cid}: unexpected lm_head output rank {value.ndim}")
        captured.append(row.detach().float().cpu().numpy().astype(np.float32, copy=True).reshape(-1))
        return None

    handle = model.llm.lm_head.register_forward_hook(observe_lm_head)
    started = time.monotonic()
    try:
        with torch.inference_mode():
            ids, pixels, grid = model.preprocess_inputs(messages, min_pixels=ref["min_pixels"],
                                                        max_pixels=ref["max_pixels"])
            input_ids = ids[0].tolist()
            if input_ids != ref["input_ids"]:
                raise RuntimeError(f"{cid}: original prompt IDs drifted from frozen reference")
            if grid.detach().cpu()[0].tolist() != ref["grid_thw"]:
                raise RuntimeError(f"{cid}: original grid drifted from frozen reference")
            ids = ids.to("cpu")
            pixels = pixels.to(device="cpu", dtype=torch.float32)
            grid = grid.to("cpu")
            output = model.generate(ids, pixel_values=pixels, grid_thws=grid, **options)
    finally:
        handle.remove()
    elapsed = time.monotonic() - started
    if hasattr(output, "sequences"):
        output = output.sequences
    tokens = output[0].detach().cpu().tolist()
    scores = captured
    text = model.text_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if len(scores) != len(tokens):
        raise RuntimeError(f"{cid}: original lm_head logits rows {len(scores)} != generated tokens {len(tokens)}")
    if tokens != ref["token_ids"]:
        raise RuntimeError(f"{cid}: original generated IDs drifted from frozen reference")
    if text != ref["text"]:
        raise RuntimeError(f"{cid}: original decoded text drifted from frozen reference")
    return {"token_ids": tokens, "scores": scores, "text": text,
            "logits_sha256": scores_sha256(scores),
            "ids_exact_reference": tokens == ref["token_ids"],
            "text_exact_reference": text == ref["text"],
            "seconds": round(elapsed, 3)}


def native_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ("CRISPEMBED_OXR_FORCE_CPU", "CRISPEMBED_OXR_GPU")}
    env.update({"CRISPEMBED_OXR": "1", "CRISPEMBED_ACCEPT_OXR_LICENSE": "1",
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
    if DEVICE == "cuda":
        env["CRISPEMBED_OXR_GPU"] = "1"
    else:
        env["CRISPEMBED_OXR_FORCE_CPU"] = "1"
    return env


def parse_last_json(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError("no JSON line in runner output")


def main(argv):
    build = Path(argv[1]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    REPORT["resources"]["scratch_free_bytes_start"] = shutil.disk_usage(SCRATCH).free
    REPORT["resources"]["output_free_bytes_start"] = shutil.disk_usage(OUT).free
    tool = next(build.rglob("test-oxr-logits-dump"))
    runner = next(build.rglob("test-oxr-run"))
    quant = next(build.rglob("crispembed-quantize"))
    REPORT["executables"] = {name: {"path": str(path.name), "sha256": sha256(path)}
                             for name, path in (("test-oxr-logits-dump", tool),
                                                ("test-oxr-run", runner),
                                                ("crispembed-quantize", quant))}
    sys.path.insert(0, str(Path("tools").resolve()))
    import oxr_validate
    oxr_validate.validate_runtime(oxr_validate.package_versions())
    converter = oxr_validate.converter_module()
    parity = json.loads(Path("tests/results/oxr/hosted-parity.json").read_text())
    case_meta = {c["id"]: c for c in parity["cases"]}
    refs = {}
    images = {}
    for cid in ORDER:
        lane = case_meta[cid]["lane"]
        refs[cid] = json.loads(Path(f"tests/results/oxr/{lane}/{cid}/python.json").read_text())
        source = Path("tests/regression/images") / IMAGES[cid]
        image = SCRATCH / f"{cid}.png"
        from PIL import Image
        Image.open(source).convert("RGB").save(image)
        if sha256(image) != refs[cid]["image_sha256"]:
            raise RuntimeError(f"{cid}: PIL-decoded image hash differs from frozen reference")
        images[cid] = image
    REPORT["packages"] = oxr_validate.package_versions()
    REPORT["checks"] = {"image_hashes_match_reference": True,
                        "reference_source": "tests/results/oxr/hosted-parity.json"}
    save("setup")

    snapshot = SCRATCH / "checkpoint"
    from huggingface_hub import snapshot_download
    manifest = json.loads(Path("models/oxr-source.json").read_text())
    snapshot_download(manifest["model_id"], revision=manifest["revision"],
                      allow_patterns=list(manifest["files"]), local_dir=str(snapshot))
    hashes = converter.verify_source_files(snapshot)
    converter.validate_config(*[json.loads((snapshot / name).read_text(encoding="utf-8")) for name in [
        "config.json", "preprocessor_config.json", "generation_config.json"]])
    entries = converter.read_safetensors_header(snapshot / "model.safetensors")
    converter.validate_tensors(entries)
    converter.verify_tied_weights(snapshot / "model.safetensors", entries)
    REPORT["original_model"]["source_sha256"] = hashes
    save("download checkpoint")

    # Keep model load separate from the per-case loop for clear failure attribution.
    model = load_original(snapshot, oxr_validate)
    original = {}
    for cid in ORDER:
        entry = original_scores(model, images[cid], refs[cid], cid)
        original[cid] = entry
        REPORT["cases"].setdefault(cid, {})["original"] = {
            "tokens": len(entry["token_ids"]), "seconds": entry["seconds"],
            "vocab_size": int(entry["scores"][0].shape[0]) if entry["scores"] else None,
            "ids_exact_reference": entry["ids_exact_reference"],
            "text_exact_reference": entry["text_exact_reference"],
            "logits_sha256": entry["logits_sha256"]}
        save(f"original {cid}")
    del model
    gc.collect()

    f32 = SCRATCH / "oxr-f32.gguf"
    rc, log, secs, res = run([sys.executable, "models/convert-oxr-to-gguf.py", "--model", snapshot,
                              "--dtype", "f32", "--output", f32], log_name="convert-f32.log")
    if rc != 0 or not f32.exists():
        REPORT["conversion"] = {"returncode": rc, "seconds": secs, "resources": res, "log_tail": log[-1200:]}
        save("conversion failed")
        return 2
    f32_sha = sha256(f32)
    REPORT["conversion"] = {"returncode": rc, "seconds": secs, "resources": res,
                            "bytes": f32.stat().st_size, "sha256": f32_sha,
                            "sha256_expected": EXPECTED_F32_SHA,
                            "sha256_ok": f32_sha == EXPECTED_F32_SHA}
    save("convert f32")
    if f32_sha != EXPECTED_F32_SHA:
        return 2
    shutil.rmtree(snapshot, ignore_errors=True)
    candidate = SCRATCH / "oxr-exact-candidate.gguf"
    env = dict(os.environ, **QENV)
    rc, log, secs, res = run([quant, f32, candidate, "q8_0", *QARGS], env=env, log_name="quantize.log")
    if rc != 0 or not candidate.exists():
        REPORT["quantize"].update(returncode=rc, seconds=secs, resources=res, log_tail=log[-1200:])
        save("quantize failed")
        return 2
    candidate_sha = sha256(candidate)
    REPORT["quantize"].update(returncode=rc, seconds=secs, resources=res,
                              bytes=candidate.stat().st_size,
                              sha256=candidate_sha, sha256_expected=EXPECTED_CANDIDATE_SHA,
                              sha256_ok=candidate_sha == EXPECTED_CANDIDATE_SHA)
    f32.unlink(missing_ok=True)
    save("quantize candidate")
    if candidate_sha != EXPECTED_CANDIDATE_SHA:
        return 2

    native = native_env()
    for cid in ORDER:
        ref = refs[cid]
        rows_path = SCRATCH / f"{cid}.logits.f32"
        command = [tool, "--logits-out", rows_path, "--model", candidate, "--image", images[cid],
                   "--prompt", ref["prompt"], "--max-tokens", ref["max_tokens"], "--threads", "4",
                   "--repeat", "1", "--repetition-penalty", ref["repetition_penalty"], "--hf-generation", "1",
                   "--min-pixels", ref["min_pixels"], "--max-pixels", ref["max_pixels"]]
        rc, log, secs, res = run(command, env=native, log_name=f"{cid}-logits.log")
        case = REPORT["cases"].setdefault(cid, {})
        case["native"] = {"returncode": rc, "seconds": secs, "resources": res, "log_tail": log[-800:]}
        if rc != 0:
            save(f"native failed {cid}")
            return 2
        tool_out = parse_last_json(log)
        e_scores = original[cid]["scores"]
        rows = np.fromfile(rows_path, dtype="<f4")
        vocab = int(tool_out["row_width"])
        if rows.size % vocab:
            raise RuntimeError(f"{cid}: logits file not row aligned")
        rows = rows.reshape(-1, vocab)
        tokens = ref["token_ids"]
        if rows.shape[0] != len(e_scores) or rows.shape[0] != len(tokens) or len(tool_out["completion_ids"]) != len(tokens):
            raise RuntimeError(f"{cid}: native/original/token row count mismatch")
        if any(int(row.shape[0]) != vocab for row in e_scores):
            raise RuntimeError(f"{cid}: original/native vocabulary extent mismatch")
        if not np.isfinite(rows).all() or any(not np.isfinite(x).all() for x in e_scores):
            raise RuntimeError(f"{cid}: nonfinite logits")
        native_sha = scores_sha256(rows)
        cosines, top1 = [], []
        max_abs = 0.0
        chosen_max_abs = 0.0
        first_top1 = None
        first_chosen_diff = None
        per_position = []
        for pos, (a, b) in enumerate(zip(rows, e_scores)):
            x = a.astype(np.float64)
            y = b.astype(np.float64)
            cos = float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-300))
            cosines.append(cos)
            row_max_abs = float(np.max(np.abs(a - b)))
            max_abs = max(max_abs, row_max_abs)
            native_top1 = int(np.argmax(a))
            original_top1 = int(np.argmax(b))
            chosen = int(tokens[pos])
            chosen_error = abs(float(a[chosen]) - float(b[chosen]))
            chosen_max_abs = max(chosen_max_abs, chosen_error)
            match = native_top1 == original_top1
            top1.append(match)
            if not match and first_top1 is None:
                first_top1 = pos
            if chosen_error > 0.0 and first_chosen_diff is None:
                first_chosen_diff = pos
            per_position.append({
                "position": pos, "token_id": chosen, "cosine": cos, "max_abs": row_max_abs,
                "top1_match": match, "original_top1": original_top1, "native_top1": native_top1,
                "original_chosen_logit": float(b[chosen]), "native_chosen_logit": float(a[chosen]),
                "chosen_abs_error": chosen_error,
                "original_top1_logit": float(b[original_top1]),
                "native_top1_logit": float(a[native_top1])})
        worst = int(np.argmin(cosines))
        case["score"] = {
            "positions": len(cosines), "vocab_size": vocab,
            "final_cos_min": min(cosines), "final_cos_mean": sum(cosines) / len(cosines),
            "final_cos_worst_token_id": int(tokens[worst]), "worst_position": worst,
            "top1_agreement_count": sum(top1), "top1_agreement": sum(top1) / len(top1),
            "first_top1_mismatch": first_top1, "max_abs": max_abs,
            "chosen_logit_max_abs_error": chosen_max_abs, "first_chosen_logit_diff": first_chosen_diff,
            "original_logits_sha256": original[cid]["logits_sha256"],
            "native_logits_sha256": native_sha,
            "logits_identical_bytes": native_sha == original[cid]["logits_sha256"],
            "position_metrics": per_position}
        text_metrics = oxr_validate.text_metrics(ref["text"], tool_out["text"])
        case["decoded"] = {
            "ids_exact_reference": tool_out["completion_ids"] == tokens,
            "text_exact_reference": tool_out["text"] == ref["text"], "eos": tool_out["eos"],
            "capped": tool_out["capped"], "tokens": len(tool_out["completion_ids"]),
            "completion_ids": tool_out["completion_ids"], "text": tool_out["text"],
            "completion_ids_sha256": hashlib.sha256(
                json.dumps(tool_out["completion_ids"], separators=(",", ":")).encode()).hexdigest(),
            "text_metrics": text_metrics,
            "observer_inference_ms": round(tool_out["inference_ms"], 2)}
        timing_command = [runner, "--model", candidate, "--image", images[cid],
                          "--prompt", ref["prompt"], "--max-tokens", ref["max_tokens"], "--threads", "4",
                          "--repeat", "2", "--repetition-penalty", ref["repetition_penalty"],
                          "--hf-generation", "1", "--min-pixels", ref["min_pixels"],
                          "--max-pixels", ref["max_pixels"]]
        rc2, log2, secs2, res2 = run(timing_command, env=native, log_name=f"{cid}-timing.log")
        if rc2 == 0:
            timing = parse_last_json(log2)
            runs_ms = timing.get("timing", {}).get("runs_ms") or []
            ratios = [run_ms / (original[cid]["seconds"] * 1000.0) for run_ms in runs_ms]
            case["unobserved_timing"] = {
                "seconds_wall": secs2, "resources": res2,
                "load_ms": timing.get("timing", {}).get("load_ms"),
                "runs_ms": runs_ms,
                "warm_ms_median": sorted(runs_ms[1:])[len(runs_ms[1:]) // 2] if len(runs_ms) > 1 else None,
                "native_over_original_seconds": ratios,
                "ids_exact_reference": timing.get("token_ids") == tokens,
                "text_exact_reference": timing.get("text") == ref["text"],
                "eos": timing.get("eos"), "capped": timing.get("capped"),
                "device": timing.get("device"), "inference_ms": timing.get("inference_ms")}
        else:
            case["unobserved_timing"] = {"returncode": rc2, "resources": res2, "log_tail": log2[-800:]}
        rows_path.unlink(missing_ok=True)
        del original[cid]
        save(f"score {cid}")

    # Keep decoded IDs as lists in the final report without the sentinel helper field above.
    vals = [REPORT["cases"][cid]["score"]["final_cos_min"] for cid in ORDER]
    REPORT["summary"] = {
        "cases": len(ORDER), "min_final_logits_cos": min(vals),
        "mean_case_min_final_logits_cos": sum(vals) / len(vals),
        "mean_final_logits_cos": sum(REPORT["cases"][cid]["score"]["final_cos_mean"] for cid in ORDER) / len(ORDER),
        "worst_case": ORDER[int(np.argmin(vals))],
        "max_abs_logits": max(REPORT["cases"][cid]["score"]["max_abs"] for cid in ORDER),
        "precision_tier": "q8_0", "bar": 0.97, "bar_pass": min(vals) > 0.97,
        "decoded_ids_exact_reference": sum(REPORT["cases"][cid]["decoded"]["ids_exact_reference"] for cid in ORDER),
        "decoded_text_exact_reference": sum(REPORT["cases"][cid]["decoded"]["text_exact_reference"] for cid in ORDER),
        "cases_with_top1_mismatch": sum(1 for cid in ORDER if REPORT["cases"][cid]["score"]["top1_agreement"] < 1),
        "logits_bytes_per_side": sum(REPORT["cases"][cid]["score"]["positions"] *
                                     REPORT["cases"][cid]["score"]["vocab_size"] * 4 for cid in ORDER),
        "qualification": {"publication": False, "alias_or_default_change": False,
                          "metal_parity_measured": False}}
    save("done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as error:
        REPORT["error"] = f"{type(error).__name__}: {error}"
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            save("failed")
        finally:
            raise
