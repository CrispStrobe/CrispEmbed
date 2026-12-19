#!/usr/bin/env python3
"""OXR-1.0 portable-CPU mixed-precision recipe screen (hypothesis: the German
one-token divergence is driven by the quantized LM head / activation rounding).

    python tools/kaggle/oxr-mixed-quality/run.py BUILD_DIR

Downloads the SHA-pinned published GGUFs, quantizes mixed recipes from the
published F16 GGUF (whose large tensors are F32), and for every committed case
runs the native CPU runner comparing token IDs with the original model's IDs
and native F16. Writes /kaggle/working/oxr-mixed-quality/report.json after
every step; every step has a timeout and output goes to files.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_VERSION = "oxr-kaggle-mixed-quality-v1"
HUB = "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/"
MODELS = {  # same URLs and SHA-256 as examples/cli/model_hashes.h
    "f16": (HUB + "f1e262e276349aa2647a85da6fc6326dd6aaf271/oxr-1.0-f16.gguf",
            "eac8754f4886ba4197416083d49089a3d86c8644f0e5650f44fcf69059d81a57"),
    "pub_q8_0": (HUB + "1fb6277433f0be816b2be1c165e23e0ac2ce3491/oxr-1.0-q8_0.gguf",
                 "f0a67a94b9f5416ff35e5c31b7873cea1a15b95743e09a2d032005ead44eca83"),
    "pub_q4_k_head": (HUB + "1fb6277433f0be816b2be1c165e23e0ac2ce3491/oxr-1.0-q4_k-head.gguf",
                      "037a31df623facd71ca96961e48d65d9010bd1b4b16bcd867254d68d57637709"),
}
LAST4 = [item for i in range(24, 28)
         for item in ("--tensor-type", f"llm.model.layers.{i}.*_proj.weight=f16")]
# name: (base quantizer condition, env additions, extra CLI args)
RECIPES_ROUND1 = {
    "q8_from_f16_control": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0",
                                     "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}, []),
    "q8_lmhead_f16": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0",
                               "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"},
                      ["--tensor-type", "llm.lm_head.weight=f16"]),
    "q8_lmhead_embed_f16": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0",
                                     "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"},
                            ["--tensor-type", "llm.lm_head.weight=f16",
                             "--tensor-type", "llm.model.embed_tokens.weight=f16"]),
    "q8_lmhead_last4_f16": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0",
                                     "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"},
                            ["--tensor-type", "llm.lm_head.weight=f16"] + LAST4),
    "q4khead_from_f16_control": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "mix",
                                          "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}, []),
    "q4khead_lmhead_f16": ("q8_0", {"CRISPEMBED_QUANTIZE_OXR_LARGE": "mix",
                                    "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"},
                           ["--tensor-type", "llm.lm_head.weight=f16"]),
}
LAST8 = [item for i in range(20, 28)
         for item in ("--tensor-type", f"llm.model.layers.{i}.*_proj.weight=f16")]
ALL_LAYERS = ["--tensor-type", "llm.model.layers.*.*_proj.weight=f16"]
Q4KH_LMH = {"CRISPEMBED_QUANTIZE_OXR_LARGE": "mix", "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}
Q8_LMH = {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0", "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}
RECIPES_ROUND2 = {
    "q4khead_lmhead_last4_f16": ("q8_0", Q4KH_LMH,
                                 ["--tensor-type", "llm.lm_head.weight=f16"] + LAST4),
    "q4khead_lmhead_last8_f16": ("q8_0", Q4KH_LMH,
                                 ["--tensor-type", "llm.lm_head.weight=f16"] + LAST8),
    "f16layers_q4khead_lmhead_f16": ("q8_0", Q4KH_LMH,
                                     ALL_LAYERS + ["--tensor-type", "llm.lm_head.weight=f16"]),
    "f16layers_q4khead_f32lmhead": ("q8_0", Q4KH_LMH,
                                    ALL_LAYERS + ["--tensor-type", "llm.lm_head.weight=f32"]),
    "f16layers_q4khead_lmhead_embed_f16": ("q8_0", Q4KH_LMH,
                                           ALL_LAYERS + ["--tensor-type", "llm.lm_head.weight=f16",
                                                         "--tensor-type",
                                                         "llm.model.embed_tokens.weight=f16"]),
    "f16layers_q8head_lmhead_f16": ("q8_0", Q8_LMH,
                                    ALL_LAYERS + ["--tensor-type", "llm.lm_head.weight=f16"]),
}
def layers_f16(start, stop):
    return [item for i in range(start, stop)
            for item in ("--tensor-type", f"llm.model.layers.{i}.*_proj.weight=f16")]


LMH = ["--tensor-type", "llm.lm_head.weight=f16"]
# Round 3: narrow the all-F16-layer exact recipe and try Q6_K/Q5_K/IQ4_NL
# visual heads with all LLM layers F16.
RECIPES_ROUND3 = {
    "q8hl_layers0_7_f16": ("q8_0", Q8_LMH, LMH + layers_f16(0, 8)),
    "q8hl_layers8_15_f16": ("q8_0", Q8_LMH, LMH + layers_f16(8, 16)),
    "q8hl_layers16_23_f16": ("q8_0", Q8_LMH, LMH + layers_f16(16, 24)),
    "q8hl_layers0_13_f16": ("q8_0", Q8_LMH, LMH + layers_f16(0, 14)),
    "q8hl_layers14_27_f16": ("q8_0", Q8_LMH, LMH + layers_f16(14, 28)),
    "q8hl_layers20_27_f16": ("q8_0", Q8_LMH, LMH + layers_f16(20, 28)),
    "q8hl_layers16_27_f16": ("q8_0", Q8_LMH, LMH + layers_f16(16, 28)),
    "q8hl_layers12_27_f16": ("q8_0", Q8_LMH, LMH + layers_f16(12, 28)),
    "f16layers_q6head_lmhead_f16": ("q8_0", Q8_LMH, ALL_LAYERS + LMH +
                                     ["--tensor-type", "visual_tokenizer.head.0.weight=q6_k"]),
    "f16layers_q5head_lmhead_f16": ("q8_0", Q8_LMH, ALL_LAYERS + LMH +
                                     ["--tensor-type", "visual_tokenizer.head.0.weight=q5_k"]),
    "f16layers_iq4nlhead_lmhead_f16": ("q8_0", Q8_LMH, ALL_LAYERS + LMH +
                                        ["--tensor-type", "visual_tokenizer.head.0.weight=iq4_nl"]),
}
ROUND = os.environ.get("OXR_MIXED_ROUND", "1")
RECIPES = {"1": RECIPES_ROUND1, "2": RECIPES_ROUND2, "3": RECIPES_ROUND3}.get(ROUND, RECIPES_ROUND1)
ORDER = ["german", "formula", "japanese", "table", "receipt"]
STAGES = "vision.merge,visual.embeddings,llm.norm,llm.logits"
SCRATCH = Path("/kaggle/temp/oxr")
OUT = Path("/kaggle/working/oxr-mixed-quality")
ENV = dict(os.environ, CRISPEMBED_OXR="1", CRISPEMBED_ACCEPT_OXR_LICENSE="1", CRISPEMBED_OXR_FORCE_CPU="1")
for _gate in ("CRISPEMBED_OXR_DECODE_F32_ACT", "CRISPEMBED_OXR_DEQUANT_VISION"):
    ENV.pop(_gate, None)
THREADS = str(os.cpu_count() or 4)
REPORT = {"script_version": SCRIPT_VERSION, "commit": os.environ.get("OXR_COMMIT"),
          "cpus": os.environ.get("OXR_CPUS"), "threads": THREADS, "build_mode": "portable",
          "round": ROUND, "models": {}, "recipes": {}, "cases": {}}


def save(phase):
    REPORT["phase"] = phase
    (OUT / "report.json").write_text(json.dumps(REPORT, indent=2, ensure_ascii=False) + "\n")
    print(f"== {phase}", flush=True)


def run(command, timeout=3600, env=None):
    print("+", *command, flush=True)
    out_p, err_p = SCRATCH / "step.out", SCRATCH / "step.err"
    started = time.monotonic()
    with open(out_p, "w") as out_f, open(err_p, "w") as err_f:
        try:
            rc = subprocess.run([str(c) for c in command], stdout=out_f, stderr=err_f, env=env or ENV,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    return rc, out_p.read_text(errors="replace"), err_p.read_text(errors="replace"), time.monotonic() - started


def sha256(path):
    rc, out, _, _ = run(["sha256sum", path], timeout=600)
    return out.split()[0] if rc == 0 and out else None


def first_diff(a, b):
    d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return min(len(a), len(b)) if d is None and len(a) != len(b) else d


def main(argv):
    build = Path(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    runner = next(build.rglob("test-oxr-run"))
    dumper = next(build.rglob("test-oxr-stage-dump"))
    quant = next(build.rglob("crispembed-quantize"))
    parity = json.loads(Path("tests/results/oxr/hosted-parity.json").read_text())
    save("setup")

    paths = {}
    model_names = ["f16"] if ROUND in ("2", "3") else list(MODELS)
    for name in model_names:
        url, digest = MODELS[name]
        path = SCRATCH / url.rsplit("/", 1)[1]
        rc, _, err, secs = run(["curl", "-sfL", "-o", path, url], timeout=3600)
        ok = rc == 0 and sha256(path) == digest
        REPORT["models"][name] = {"source": url, "sha256": digest, "sha256_ok": ok, "seconds": round(secs, 1),
                                  "error": err[-500:]}
        if ok:
            paths[name] = path
        save(f"download {name}")

    f16_path = paths.get("f16")
    for name, (qtype, qenv, qargs) in RECIPES.items():
        if f16_path is None:
            break
        path = SCRATCH / f"oxr-{name}.gguf"
        env = dict(ENV, **qenv)
        rc, out, err, secs = run([quant, f16_path, path, qtype, *qargs], timeout=3600, env=env)
        log_lines = [line for line in (out + err).splitlines()
                     if any(key in line for key in ("llm.model.embed_tokens.weight", "llm.lm_head.weight",
                                                    "vte.weight", "visual_tokenizer.head.0.weight",
                                                    "quantized,", "MB ->"))]
        REPORT["recipes"][name] = {
            "type": qtype, "env": qenv, "args": qargs, "returncode": rc, "seconds": round(secs, 1),
            "bytes": path.stat().st_size if path.exists() else 0,
            "sha256": sha256(path) if rc == 0 else None,
            "log_lines": log_lines, "error": err[-800:]}
        if rc == 0:
            paths[name] = path
        save(f"quantize {name}")

    from PIL import Image
    import numpy as np
    cases = sorted(parity["cases"], key=lambda c: ORDER.index(c["id"]))
    for case in cases:
        cid, lane = case["id"], case["lane"]
        ref = json.loads(Path(f"tests/results/oxr/{lane}/{cid}/python.json").read_text())
        image = SCRATCH / f"{cid}.png"
        source = Path("tests/regression/images") / {
            "formula": "formula_quadratic.png", "table": "cc0/simple_table.jpg", "japanese": "japanese_print.png",
            "receipt": "cc0/receipt_example.png", "german": "cc0/german_official_print.jpg"}[cid]
        Image.open(source).convert("RGB").save(image)  # decode JPEGs once, as the reference did
        entry = REPORT["cases"].setdefault(cid, {"reference_tokens": len(case["reference_ids"]), "arms": {}})
        arm_names = (["f16"] if ROUND == "2" else ["f16", "pub_q8_0", "pub_q4_k_head"]) + list(RECIPES)
        f16_ids = None
        for arm_name in arm_names:
            model = paths.get(arm_name)
            if model is None:
                continue
            if cid != "german" and arm_name in RECIPES and arm_name not in REPORT.get("finalists", []):
                continue
            if cid != "german" and arm_name not in ("f16", "pub_q8_0", "pub_q4_k_head") and arm_name not in RECIPES:
                continue
            rc, out, err, secs = run([runner, "--model", model, "--image", image, "--prompt", ref["prompt"],
                                      "--max-tokens", ref["max_tokens"], "--threads", THREADS, "--repeat", "1",
                                      "--repetition-penalty", ref["repetition_penalty"], "--hf-generation", "1",
                                      "--min-pixels", ref["min_pixels"], "--max-pixels", ref["max_pixels"]],
                                     timeout=7200, env=ENV)
            arm = {"returncode": rc, "seconds": round(secs, 2)}
            try:
                native = json.loads(out)
                ids = native.get("token_ids", [])
                if arm_name == "f16":
                    f16_ids = ids
                arm.update(ids_exact_reference=ids == case["reference_ids"],
                           first_divergence_reference=first_diff(ids, case["reference_ids"]),
                           ids_exact_f16=None if f16_ids is None else ids == f16_ids,
                           first_divergence_f16=None if f16_ids is None else first_diff(ids, f16_ids),
                           text_exact_reference=native.get("text") == ref["text"], tokens=len(ids),
                           eos=native.get("eos"), inference_ms=native.get("inference_ms"),
                           device=native.get("device"), token_ids=ids)
                d = arm["first_divergence_f16"]
                if f16_ids is not None and d is not None:
                    arm["at_divergence"] = {"f16_id": f16_ids[d] if d < len(f16_ids) else None,
                                            "this_id": ids[d] if d < len(ids) else None}
            except Exception as exc:  # retained verbatim: a failed arm is evidence too
                arm.update(error=f"{type(exc).__name__}: {exc}", stderr_tail=err[-1500:])
            dump = SCRATCH / f"dump-{cid}-{arm_name}"
            rc2, _, err2, _ = run([dumper, "--dump-dir", dump, "--only", STAGES, "--model", model, "--image",
                                   image, "--prompt", ref["prompt"], "--threads", THREADS, "--repeat", "1",
                                   "--hf-generation", "1", "--min-pixels", ref["min_pixels"],
                                   "--max-pixels", ref["max_pixels"]], timeout=3600, env=ENV)
            arm["stage_dump_rc"] = rc2
            if rc2 != 0:
                arm["stage_dump_stderr"] = err2[-800:]
            base = SCRATCH / f"dump-{cid}-f16"
            if rc2 == 0 and arm_name != "f16" and base.exists():
                cos = {}
                for st in STAGES.split(","):
                    a_, b_ = dump / f"{st}.f32", base / f"{st}.f32"
                    if a_.exists() and b_.exists():
                        x = np.fromfile(a_, np.float32).astype(np.float64)
                        y = np.fromfile(b_, np.float32).astype(np.float64)
                        if x.shape == y.shape:
                            cos[st] = {"cosine": float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-300)),
                                       "max_abs": float(np.abs(x - y).max())}
                arm["prefill_stages_vs_f16"] = cos
            entry["arms"][arm_name] = arm
            save(f"{cid} {arm_name}")
        if cid == "german":
            REPORT["finalists"] = [name for name in RECIPES
                                   if REPORT["cases"]["german"]["arms"].get(name, {}).get("ids_exact_reference")]
            save("german finalists")
    save("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
