#!/usr/bin/env python3
"""Replay pinned GLM-OCR and LightOnOCR-2 text controls on hosted CPU."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from ocr_document_eval import text_errors

MODELS = {
    "glm": (
        "cstr/glm-ocr-crispembed-GGUF", "0df19adef6735c2b3fb8daa9ef1744e357e35b65",
        "glm-ocr-q8_0.gguf", "26ce9595afa6967a20d0781c2c3e6d01a5eb9a82b7ab25786bbffc6ba9dbeab0",
    ),
    "lighton": (
        "cstr/lightonocr-GGUF", "f7c097777d5e971df3813e6b28a4ab5647553ffd",
        "lightonocr-1b-q4_k.gguf", "c162d1af62d24db1228fcbc3344e8aa3b572361240a5be741c738014e994536f",
    ),
}
MAX_CER = 0.03
MAX_TOKENS = 128


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def get_model(key, scratch):
    repo, revision, filename, expected = MODELS[key]
    model = scratch / filename
    if not model.is_file():
        temporary = model.with_suffix(".partial")
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                                    timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if sha256(temporary) != expected:
            raise ValueError(f"{filename} download SHA-256 mismatch")
        temporary.replace(model)
    if model.stat().st_size >= 3_000_000_000 or sha256(model) != expected:
        raise ValueError(f"{filename} fails the immutable model or size check")
    return model


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def run_case(cli, model, image, gold, label, env, out):
    args = [cli, "-m", model, "--ocr", image, "--ocr-max-tokens", str(MAX_TOKENS),
            "--gpu-backend", "cpu", "--json", "-t", "2"]
    start = time.monotonic()
    with (out / f"{label}.stderr").open("wb") as stderr, (out / f"{label}.stdout").open("wb") as stdout:
        result = subprocess.run(args, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, timeout=300)
    elapsed = time.monotonic() - start
    text = ""
    try:
        value = json.loads((out / f"{label}.stdout").read_text(encoding="utf-8"))
        if isinstance(value, dict) and isinstance(value.get("text"), str):
            text = value["text"]
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    metrics = text_errors(normalized(gold), normalized(text))
    return {"image": str(image.relative_to(ROOT)), "image_sha256": sha256(image),
            "expected_text": gold, "model": model.name, "seconds": elapsed, "returncode": result.returncode,
            "text": text, "finish_reason": None, "metrics": metrics,
            "passed_text_control": result.returncode == 0 and bool(text.strip()) and metrics["cer"] <= MAX_CER}


def main():
    out = Path(os.environ["HEAVY_OUT"]).resolve()
    scratch = Path(os.environ["HEAVY_SCRATCH"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    build = scratch / "build"
    report = {
        "schema": "crispembed.compact-ocr-smoke.v1", "backend": "cpu",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "ggml_commit": subprocess.check_output(["git", "-C", "ggml", "rev-parse", "HEAD"],
                                              cwd=ROOT, text=True).strip(),
        "normalization": "Unicode NFC and whitespace collapse, case and punctuation retained",
        "max_cer": MAX_CER, "max_tokens": MAX_TOKENS, "threads": 2, "model_qualified": False,
        "scope": "Development text controls. The direct CLI supplies no generation finish reason.",
        "models": {}, "cases": {},
    }
    fixture_manifest = json.loads((ROOT / "tests/fixtures/paddleocr-vl/cases.json").read_text(encoding="utf-8"))
    fox = next(row for row in fixture_manifest["cases"] if row["id"] == "fox")
    japanese = next(row for row in fixture_manifest["cases"] if row["id"] == "japanese-print")
    japanese_gold = (ROOT / japanese["gold_file"]).read_text(encoding="utf-8").strip()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GLM_OCR_", "CRISPEMBED_GLM_OCR_", "CRISPEMBED_LIGHTONOCR_"))}
    env.update(CRISPEMBED_OFFLINE="1", CRISPEMBED_FORCE_CPU="1", LC_ALL="C.UTF-8")
    try:
        expected_ggml = subprocess.check_output(["git", "rev-parse", "HEAD:ggml"], cwd=ROOT, text=True).strip()
        if report["ggml_commit"] != expected_ggml:
            raise ValueError("the ggml checkout does not match the recorded CrispEmbed pin")
        subprocess.run(["cmake", "-S", ROOT, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                        "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_BLAS=OFF",
                        "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF"], check=True)
        subprocess.run(["cmake", "--build", build, "--target", "crispembed-cli", "test-ocr-orchestrator",
                        "test-glm-ocr-diff", "--parallel", "2"], check=True)
        cli = build / "crispembed"
        report["binary_sha256"] = sha256(cli)
        controls_env = {k: v for k, v in env.items() if k != "CRISPEMBED_MODELS_DIR"}
        controls = subprocess.run([build / "test-ocr-orchestrator"], cwd=ROOT, env=controls_env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        (out / "orchestrator-controls.log").write_text(controls.stdout, encoding="utf-8")
        controls.check_returncode()
        report["orchestrator_controls_passed"] = True
        for key in MODELS:
            model = get_model(key, scratch)
            repo, revision, filename, digest = MODELS[key]
            report["models"][key] = {"repo": repo, "revision": revision, "filename": filename,
                                     "sha256": digest, "bytes": model.stat().st_size}
            label = f"{key}-fox"
            report["cases"][label] = run_case(cli, model, ROOT / fox["image"], fox["gold"], label, env, out)
            if key == "glm":
                label = "glm-japanese-print"
                report["cases"][label] = run_case(cli, model, ROOT / japanese["image"], japanese_gold,
                                                  label, env, out)
        report["passed"] = all(case["passed_text_control"] for case in report["cases"].values())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report.update(passed=False, error=str(error))
        raise
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
