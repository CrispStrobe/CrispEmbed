"""Original-first, single-fixture OCR comparisons on a portable hosted CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FOX = ROOT / "tests/regression/images/fox.png"
OUT = Path(os.environ["HEAVY_OUT"])
WORK = Path(os.environ["HEAVY_SCRATCH"])
BUILD = WORK / "build"
PY = sys.executable
TOOLS = ROOT / "tools"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(label, *cmd, check=True, **extra):
    print(label, flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "3", **extra}
    with (OUT / (label + ".log")).open("wb") as stream:
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=2400)
    if result.returncode:
        print((OUT / (label + ".log")).read_text(errors="replace")[-2000:])
        if check:
            result.check_returncode()
    return result.returncode


def build(*targets):
    run("configure", "cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF", "-DGGML_BLAS=OFF", "-DGGML_OPENMP=OFF")
    run("build", "cmake", "--build", BUILD, "--target", *targets, "--parallel", "3")


def model(repo, revision, filename, expected):
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(repo, filename, revision=revision, token=False))
    if digest(p) != expected:
        raise ValueError(filename)
    return p


def score_stages(name, label, required):
    sys.path.insert(0, str(ROOT / "tests/regression"))
    import run_one
    entry = run_one.find_model(run_one.load_manifest(run_one.DEFAULT_MANIFEST), name)
    stages = run_one.parse_diff_stdout((OUT / (label + ".log")).read_text(errors="replace"))
    thresholds = entry["diff"]["thresholds"]
    failed, missing = run_one.evaluate_stage_thresholds(stages, thresholds)
    missing = sorted(set(missing).union(set(required) - stages.keys()))
    evidence = dict(min_cosines=stages, thresholds=thresholds, failed=failed, missing=missing)
    (OUT / (label + "-scores.json")).write_text(json.dumps(evidence, indent=2))
    return not failed and not missing


def paddle():
    from huggingface_hub import snapshot_download
    repo = "PaddlePaddle/PaddleOCR-VL"
    rev = "967022274027de13da6925a6ea615ac60c298aa8"
    source = Path(snapshot_download(repo, revision=rev, token=False,
                                   allow_patterns=["*.py", "*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"]))
    if digest(source / "model.safetensors") != "3085f1042e184f68f8a412aa0f64f2c4b8562989598bbfba326aaa11fc685de8":
        raise ValueError("Paddle checkpoint mismatch")
    gguf = model("cstr/paddleocr-vl-0.9b-GGUF", "b009ad150a651289c55c455bd10aa3767c93e949",
                 "paddleocr-vl-0.9b-q8_0.gguf", "d2d8b7fd9e8b10c70c4ad225d788725ee37781b21f9b8c15260a367ec40b1522")
    build("test-paddleocr-vl-stage-diff", "test-paddleocr-vl-run")
    # Published Q8 predates the source revision field. Preserve it as a
    # decoding control. Only compare activations with a source-bound export.
    validate = TOOLS / "paddleocr_vl_validate.py"
    ref, tensors = OUT / "reference.json", OUT / "reference.gguf"
    run("paddle-reference", PY, validate, "reference", "--model", source, "--repository", repo,
        "--revision", rev, "--image", FOX, "--max-tokens", "48", "--output", ref, "--dump-reference", tensors)
    sys.path.insert(0, str(TOOLS))
    import paddleocr_vl_suite as suite
    parity = {**suite.ARMS["original-exact-ops"][0], "CRISPEMBED_PADDLEOCR_VL_NO_DUMMY_PREFIX": "1"}
    f32 = WORK / "paddle-f32.gguf"
    passed = True

    def decode(label, weights, gates):
        report = OUT / (label + ".json")
        run(label, PY, validate, "compare", "--reference", ref, "--native", BUILD / "test-paddleocr-vl-run",
            "--gguf", weights, "--image", FOX, "--stage-reference", tensors, "--output", report,
            check=False, QWEN2VL_OCR_FORCE_CPU="1", **gates)
        result = json.loads(report.read_text())
        print(label, result["checks"], result["preprocessing"], flush=True)
        return all(result["checks"].values()) and result["preprocessing"]["max_abs"] == 0

    decode("q8-default", gguf, {})
    passed &= decode("q8-parity", gguf, parity)
    run("convert", PY, ROOT / "models/convert-paddleocr-vl-to-gguf.py", "--model", source,
        "--source", repo, "--revision", rev, "--expect-safetensors-sha256", digest(source / "model.safetensors"),
        "--dtype", "f32", "--output", f32)
    passed &= decode("f32-parity", f32, parity)
    status = run("f32-stages", BUILD / "test-paddleocr-vl-stage-diff", f32, tensors, "4",
                 check=False, QWEN2VL_OCR_FORCE_CPU="1", **parity)
    return status or int(not passed)


def intern():
    import internvl2_fresh_compare as upstream
    # The legacy test uses a gradient, while the actual OCR comparison uses the original chat model.
    rc = upstream.main(["--image", "fox:tests/regression/images/fox.png", "--variants", "f16,q4_k",
                        "--max-new-tokens", "48", "--keep-work", "--jobs", "3"])
    directory, models = upstream.ensure_sources(WORK, ["q4_k"])
    ref = OUT / "internvl2-1b-ref.gguf"
    run("gradient", PY, TOOLS / "dump_internvl2_reference.py", "--model", directory, "--output", ref)
    build("test-internvl2-diff")
    diff = run("gradient-diff", BUILD / "test-internvl2-diff", models["q4_k"]["path"], ref, check=False)
    passed = score_stages("internvl2-1b", "gradient-diff", ["vis_patch_embed", "vis_proj_output"])
    return rc or diff or int(not passed)


def qwen_source():
    import gguf
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    repo = "Qwen/Qwen2.5-VL-3B-Instruct"
    rev = "66285546d2b821cf421d4f5eb2576359d3770cd3"
    processor = AutoProcessor.from_pretrained(repo, revision=rev, use_fast=False, token=False)
    model_hf = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        repo, revision=rev, torch_dtype=torch.bfloat16, attn_implementation="eager", token=False).eval()
    visual = model_hf.model.visual
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read all text."}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[Image.open(FOX).convert("RGB")], return_tensors="pt")
    grid = inputs.image_grid_thw[0].tolist()
    tensors = {"input_patches": inputs.pixel_values, "token_ids": inputs.input_ids[0]}
    def save(name):
        def hook(module, args, value):
            tensors[name] = (value[0] if isinstance(value, tuple) else value).detach().float().clone()
        return hook
    visual.patch_embed.register_forward_hook(save("vis_patch_embed"))
    for i, block in enumerate(visual.blocks):
        block.register_forward_hook(save(f"vis_layer_{i}"))
    visual.register_forward_hook(save("vis_merger_output"))
    with torch.inference_mode():
        generated = model_hf.generate(**inputs, max_new_tokens=48, do_sample=False, return_dict_in_generate=True,
                                      output_logits=True)
    ids = generated.sequences[0, inputs.input_ids.shape[1]:].tolist()
    tensors["last_logits"] = generated.logits[0][0]
    ref = WORK / "qwen2.5-vl-3b-ref.gguf"
    writer = gguf.GGUFWriter(str(ref), "qwen2vl_ref")
    for name, value in tensors.items():
        writer.add_tensor(name, np.ascontiguousarray(value.float().numpy(), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    report = dict(repository=repo, revision=rev, dtype="bf16", grid=grid, input_sha256=digest(FOX),
                  prompt=prompt, ids=ids, text=processor.decode(ids, skip_special_tokens=True),
                  stages=list(tensors), reference_sha256=digest(ref))
    (OUT / "qwen-original.json").write_text(json.dumps(report, indent=2))


def qwen():
    # Keep research-only activations in runner scratch.
    run("qwen-reference", PY, __file__, "qwen-source", "--accept-qwen-research")
    gold = json.loads((OUT / "qwen-original.json").read_text())
    weights = model("cstr/qwen2.5-vl-3b-crispembed-GGUF", "6cd1ae05a3437a12a32f3d956803b28a281ac885",
                    "qwen2.5-vl-3b-q4_k.gguf", "4cc16e226005a2d7ecce7749d5a876704a499ca301428167f5ceb3b75b967312")
    build("test-qwen2vl-diff")
    env = dict(CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE="1", CRISPEMBED_GRID=",".join(map(str, gold["grid"])))
    passed = True
    required = [name for name in gold["stages"] if name not in ("input_patches", "token_ids")]
    for arm, args in (("native", ["--generate-native"]), ("reference", [])):
        run(arm, BUILD / "test-qwen2vl-diff", weights, WORK / "qwen2.5-vl-3b-ref.gguf", FOX, *args,
            **env, **({"GEN_FROM_REF": "1", "LLM_FROM_REF": "1"} if arm == "reference" else {}))
        log = (OUT / (arm + ".log")).read_text()
        match = re.search(r"gen tokens: ([0-9 ]+)", log)
        if not match or "last_logits:" not in log:
            raise ValueError("Incomplete decoder evidence")
        ids = list(map(int, match[1].split()))
        exact = ids == gold["ids"]
        result = dict(ids=ids, exact_ids=exact, native_last=ids[-1], original_last=gold["ids"][-1],
                      first_difference=next((i for i, (x, y) in enumerate(zip(ids, gold["ids"])) if x != y),
                                            None if exact else min(len(ids), len(gold["ids"]))))
        (OUT / (arm + ".json")).write_text(json.dumps(result, indent=2))
        passed &= score_stages("qwen2vl-3b", arm, required) and exact
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["paddle", "intern", "qwen", "qwen-source"])
    parser.add_argument("--accept-qwen-research", action="store_true")
    args = parser.parse_args()
    if args.case.startswith("qwen") and not args.accept_qwen_research:
        parser.error("Explicit Qwen research license acceptance required")
    for key in ("HF_TOKEN", "HF_TOKEN_2", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    raise SystemExit({"intern": intern, "paddle": paddle, "qwen": qwen, "qwen-source": qwen_source}[args.case]())
