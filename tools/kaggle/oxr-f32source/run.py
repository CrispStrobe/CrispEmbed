#!/usr/bin/env python3
"""OXR-1.0 exact mixed recipe rebuilt from the original checkpoint's F32 conversion.

Downloads the SHA-pinned published F16 GGUF, authenticates and converts the pinned
SoMarkAI/OXR-1.0 checkpoint to F32, quantizes the exact candidate recipe
(`f16layers_q8head_lmhead_f16`) from both sources, compares tensor payloads and
replays all five frozen cases plus prefill stage cosines vs F16 on portable CPU.

    python tools/kaggle/oxr-f32source/run.py BUILD_DIR
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_VERSION = "oxr-kaggle-f32source-v1"
HUB = "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/"
F16_URL = HUB + "f1e262e276349aa2647a85da6fc6326dd6aaf271/oxr-1.0-f16.gguf"
F16_SHA = "eac8754f4886ba4197416083d49089a3d86c8644f0e5650f44fcf69059d81a57"
RECIPE = "f16layers_q8head_lmhead_f16"
QARGS = ["--tensor-type", "llm.model.layers.*.*_proj.weight=f16",
         "--tensor-type", "llm.lm_head.weight=f16"]
QENV = {"CRISPEMBED_QUANTIZE_OXR_LARGE": "q8_0", "CRISPEMBED_QUANTIZE_OXR_VISION": "f16"}
ORDER = ["german", "formula", "japanese", "table", "receipt"]
STAGES = "vision.merge,visual.embeddings,llm.norm,llm.logits"
SCRATCH = Path("/kaggle/temp/oxr-f32")
OUT = Path("/kaggle/working/oxr-f32source")
ENV = dict(os.environ, CRISPEMBED_OXR="1", CRISPEMBED_ACCEPT_OXR_LICENSE="1", CRISPEMBED_OXR_FORCE_CPU="1")
for _gate in ("CRISPEMBED_OXR_DECODE_F32_ACT", "CRISPEMBED_OXR_DEQUANT_VISION"):
    ENV.pop(_gate, None)
THREADS = str(os.cpu_count() or 4)
REPORT = {"script_version": SCRIPT_VERSION, "commit": os.environ.get("OXR_COMMIT"),
          "cpus": os.environ.get("OXR_CPUS"), "threads": THREADS, "build_mode": "portable",
          "source_revision": os.environ.get("OXR_F32_SOURCE_REV"), "recipe": RECIPE,
          "quantize": {"type": "q8_0", "env": QENV, "args": QARGS},
          "models": {}, "quantized": {}, "cases": {}}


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
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def tensor_audit(path):
    from gguf import GGUFReader
    import numpy as np
    reader = GGUFReader(str(path))
    rows = {}
    for tensor in reader.tensors:
        data = np.ascontiguousarray(tensor.data)
        rows[tensor.name] = {"type": tensor.tensor_type.name, "shape": [int(x) for x in tensor.shape],
                             "sha256": hashlib.sha256(data.tobytes()).hexdigest()}
    total = hashlib.sha256()
    for name in sorted(rows):
        row = rows[name]
        total.update(name.encode())
        total.update(row["type"].encode())
        total.update(json.dumps(row["shape"]).encode())
        total.update(row["sha256"].encode())
    return {"file_bytes": Path(path).stat().st_size, "file_sha256": sha256(path),
            "tensor_count": len(rows), "tensor_data_sha256": total.hexdigest()}, rows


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
    source_manifest = json.loads(Path("models/oxr-source.json").read_text())
    REPORT["source_identity"] = {"model_id": source_manifest["model_id"],
                                 "revision": source_manifest["revision"],
                                 "safetensors_sha256": source_manifest["files"]["model.safetensors"]["sha256"]}
    save("setup")

    f16_path = SCRATCH / "oxr-1.0-f16.gguf"
    rc, _, err, secs = run(["curl", "-sfL", "-o", f16_path, F16_URL], timeout=3600)
    ok = rc == 0 and sha256(f16_path) == F16_SHA
    REPORT["models"]["f16"] = {"source": F16_URL, "sha256": F16_SHA, "sha256_ok": ok,
                               "seconds": round(secs, 1), "error": err[-500:]}
    save("download f16")
    if not ok:
        return 2

    checkpoint = SCRATCH / "checkpoint"
    rc, out, err, secs = run([sys.executable, "-c", (
        "import json,sys\nfrom huggingface_hub import snapshot_download\n"
        "m=json.load(open('models/oxr-source.json'))\n"
        "snapshot_download(m['model_id'],revision=m['revision'],allow_patterns=list(m['files']),"
        "local_dir=sys.argv[1])"), checkpoint], timeout=3600)
    REPORT["models"]["checkpoint"] = {"returncode": rc, "seconds": round(secs, 1),
                                      "log_tail": (out + err)[-800:]}
    save("download checkpoint")
    if rc != 0:
        return 2

    f32_path = SCRATCH / "oxr-1.0-f32.gguf"
    rc, out, err, secs = run([sys.executable, "models/convert-oxr-to-gguf.py", "--model", checkpoint,
                              "--dtype", "f32", "--output", f32_path], timeout=3600)
    f32_info = {"returncode": rc, "seconds": round(secs, 1), "log_tail": (out + err)[-1200:]}
    receipt_path = Path(str(f32_path) + ".json")
    if rc == 0 and receipt_path.exists():
        conversion = json.loads(receipt_path.read_text())
        (OUT / "f32-conversion-receipt.json").write_text(receipt_path.read_text())
        f32_info["receipt_sha256"] = sha256(receipt_path)
        f32_info["receipt_summary"] = {
            k: conversion.get(k) for k in ("schema", "model", "model_revision", "blueprint_revision",
                                           "recipe", "tensor_count", "tokenizer_entries", "merges",
                                           "tied_matrices_byte_identical", "output_bytes", "output_sha256",
                                           "qualification", "license")}
    if rc == 0 and f32_path.exists():
        f32_info.update(file_bytes=f32_path.stat().st_size, file_sha256=sha256(f32_path))
    REPORT["models"]["f32"] = f32_info
    save("convert f32")
    if rc != 0:
        return 2
    import shutil
    shutil.rmtree(checkpoint, ignore_errors=True)

    sources = {"f16": f16_path, "f32": f32_path}
    rows_by_label = {}
    for label, source in sources.items():
        target = SCRATCH / f"oxr-{RECIPE}-{label}.gguf"
        env = dict(ENV, **QENV)
        rc, out, err, secs = run([quant, source, target, "q8_0", *QARGS], timeout=3600, env=env)
        info = {"source": label, "returncode": rc, "seconds": round(secs, 1),
                "log_tail": (out + err)[-1200:]}
        if rc == 0 and target.exists():
            info.update(file_bytes=target.stat().st_size, file_sha256=sha256(target))
            audit, rows = tensor_audit(target)
            info["tensor_audit"] = audit
            rows_by_label[label] = rows
        REPORT["quantized"][label] = info
        save(f"quantize {label}")
        if rc != 0:
            return 2
    a, b = rows_by_label["f16"], rows_by_label["f32"]
    (SCRATCH / f"oxr-{RECIPE}-f16.gguf").unlink(missing_ok=True)
    names = sorted(set(a) | set(b))
    mismatches = [n for n in names if a.get(n) != b.get(n)]
    REPORT["tensor_comparison"] = {
        "tensor_count_f16": len(a), "tensor_count_f32": len(b),
        "tensor_data_equal": not mismatches,
        "mismatch_count": len(mismatches), "mismatch_names": mismatches[:40]}
    save("compare tensors")
    f32_finalist = SCRATCH / f"oxr-{RECIPE}-f32.gguf"
    (SCRATCH / f"oxr-{RECIPE}-f16.gguf").unlink(missing_ok=True)
    f32_path.unlink(missing_ok=True)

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
        Image.open(source).convert("RGB").save(image)
        entry = REPORT["cases"].setdefault(cid, {"reference_tokens": len(case["reference_ids"]), "arms": {}})
        rc, out, err, secs = run([runner, "--model", f32_finalist, "--image", image, "--prompt", ref["prompt"],
                                  "--max-tokens", ref["max_tokens"], "--threads", THREADS, "--repeat", "1",
                                  "--repetition-penalty", ref["repetition_penalty"], "--hf-generation", "1",
                                  "--min-pixels", ref["min_pixels"], "--max-pixels", ref["max_pixels"]],
                                 timeout=7200, env=ENV)
        arm = {"returncode": rc, "seconds": round(secs, 2)}
        try:
            native = json.loads(out)
            ids = native.get("token_ids", [])
            arm.update(ids_exact_reference=ids == case["reference_ids"],
                       first_divergence_reference=first_diff(ids, case["reference_ids"]),
                       text_exact_reference=native.get("text") == ref["text"], tokens=len(ids),
                       eos=native.get("eos"), inference_ms=native.get("inference_ms"),
                       device=native.get("device"), token_ids=ids)
        except Exception as exc:
            arm.update(error=f"{type(exc).__name__}: {exc}", stderr_tail=err[-1500:])
        entry["arms"][RECIPE] = arm
        save(f"run {cid}")
        dumps = {}
        for label, model in (("f16", f16_path), ("f32", f32_finalist)):
            dump = SCRATCH / f"dump-{cid}-{label}"
            rc2, _, err2, _ = run([dumper, "--dump-dir", dump, "--only", STAGES, "--model", model, "--image",
                                   image, "--prompt", ref["prompt"], "--threads", THREADS, "--repeat", "1",
                                   "--hf-generation", "1", "--min-pixels", ref["min_pixels"],
                                   "--max-pixels", ref["max_pixels"]], timeout=3600, env=ENV)
            dumps[label] = {"dump_dir": dump, "returncode": rc2, "stderr_tail": err2[-500:]}
        cos = {}
        if dumps["f16"]["returncode"] == 0 and dumps["f32"]["returncode"] == 0:
            for st in STAGES.split(","):
                a_ = dumps["f32"]["dump_dir"] / f"{st}.f32"
                b_ = dumps["f16"]["dump_dir"] / f"{st}.f32"
                if a_.exists() and b_.exists():
                    x = np.fromfile(a_, np.float32).astype(np.float64)
                    y = np.fromfile(b_, np.float32).astype(np.float64)
                    if x.shape == y.shape:
                        cos[st] = {"cosine": float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-300)),
                                   "max_abs": float(np.abs(x - y).max())}
        entry["dumps"] = {k: {"returncode": v["returncode"], "stderr_tail": v["stderr_tail"]}
                          for k, v in dumps.items()}
        entry["prefill_stages_f32_vs_f16"] = cos
        save(f"dump {cid}")
    save("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
