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


def main():
    for key in ("HF_TOKEN", "HF_TOKEN_2", "GH_TOKEN", "GITHUB_TOKEN"):
        os.environ.pop(key, None)
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    _, gold = hf.validate_inputs()
    run("original", PY, hf.__file__)
    original = OUT / "ovisocr3-markdown-hf-smoke"
    if digest(original / "rendered-prompt.txt") != "890d3930713435978f292f4198aaa3ecc624dc80992647c5116fb10886633631":
        raise ValueError("Original prompt drift")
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
    run("build", "cmake", "--build", BUILD, "--target", "test-ovisocr3-markdown", "--parallel", "3")
    env = quality.native_environment(quality.vision_env.reviewed_selection(producer))
    report = {}
    for case in gold["cases"]:
        key = case["id"]
        scratch = WORK / key
        scratch.mkdir()
        log = OUT / (key + ".log")
        with log.open("wb") as stream:
            subprocess.run([BUILD / "test-ovisocr3-markdown", model, hf.GOLD.parent / case["image"],
                            str(hf.TOKEN_LIMIT), "2"], cwd=scratch, env=env, check=True,
                           stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        report[key] = compare(case, original / key, scratch, log.read_text())
        hf.write_json(OUT / "comparison.json", report)
    if not all(row["exact"] and all(v["max_abs"] <= 1e-6 for v in row["inputs"].values())
               for row in report.values()):
        raise ValueError("Original/native divergence, see comparison.json")


if __name__ == "__main__":
    main()
