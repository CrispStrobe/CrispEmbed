#!/usr/bin/env python3
"""Fresh hosted InternVL2-1B F16 / Q8_0 parity comparison.

For each declared page this pins OpenGVLab/InternVL2-1B (upstream Python
remote-code reference, F32 CPU) and the two published CrispEmbed GGUF files.
It freezes the exact upstream normalized tiles, prompt token IDs and
teacher-forced completion prefix, then runs the native engine on those same
inputs and retains:

  * every vision/projector/LLM stage cosine, global cosine, max absolute
    error and both tensor norms from crispembed_diff,
  * the earliest strict stage divergence and worst stages,
  * final generated-position logit metrics (the last C rows of llm_logits),
  * upstream and native decoded token IDs / text / EOS / cap state for each
    precision.

The native build/run backend is selectable (`--native-backend cpu|cuda|vulkan`;
default CPU); the portable CPU route remains the default.

Heavy execution runs only on GitHub Actions/Kaggle. Large tensors and the
reference GGUF stay in scratch; HEAVY_OUT receives compact JSON evidence and
logs for review. No runtime default, alias or publication is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DUMPER = ROOT / "tools" / "dump_internvl2_upstream_reference.py"
MODEL = "OpenGVLab/InternVL2-1B"
MODEL_REVISION = "0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187"
WEIGHTS_SHA256 = "9420916a7fab7d2009f7907cdffa341c9cb6be7c5e0cf4ee193de16fde647dea"
GGUF_REPO = "cstr/internvl2-1b-crispembed-GGUF"
GGUF_REVISION = "3c5ec35f4d92b2a9f26c65139b31ea08dfd62dc1"
CONVERTER = ROOT / "models" / "convert-internvl2-to-gguf.py"
F32_FILE = "internvl2-1b-f32-converted.gguf"
VARIANTS = {
    "q4_k": {"file": "internvl2-1b-q4_k.gguf",
             "sha256": "7641ab64d307fcdc983b9d4c91d2c73700f95997a25f2b5bf7484f0129a441ba"},
    "f16": {"file": "internvl2-1b-f16.gguf",
            "sha256": "aef222c9d28fbe03a37c816cbeab716403363e05024d2dc7bd6c77824c9c8779"},
    "q8_0": {"file": "internvl2-1b-q8_0.gguf",
             "sha256": "48984136b50afa689b725f5f895b08e7b8bf9cb165772462da2598b459148f6c"},
    "f32": {"file": F32_FILE, "sha256": None},
}
ARMS = {
    "tanh": {"CRISPEMBED_INTERNVL2_GELU_ERF": "0"},
    "erf": {"CRISPEMBED_INTERNVL2_GELU_ERF": "1"},
}
# Precision scopes selectable without rebuilding. `f32` is the legacy full
# strict path; the component modes isolate the smallest backend change that
# preserves decoded quality.
PRECISION_MODES = {
    "legacy": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0"},
    "default": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0"},
    "f32": {"CRISPEMBED_INTERNVL2_F32_EXACT": "1"},
    "attn": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "attn"},
    "vision": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "vision"},
    "vision_attn": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "vision_attn"},
    "llm": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "llm"},
    "matmul": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "matmul"},
    "full": {"CRISPEMBED_INTERNVL2_F32_EXACT": "0", "CRISPEMBED_INTERNVL2_PRECISION_MODE": "full"},
}
# Research candidates quantized from the pinned F16 GGUF on the runner. The
# existing published VARIANTS stay untouched; these are diagnostic recipes for
# the InternVL2-1B quantized accuracy lane (no publication/default change).
CANDIDATE_RECIPES = {
    "q8_fresh": {
        "type": "q8_0",
        "tensor_types": [],
        "env": {},
        "note": "current quantizer Q8_0 policy (vision/projector F16)",
    },
    "q4k_default": {
        "type": "q4_k",
        "tensor_types": [],
        "env": {},
        "note": "current quantizer Q4_K policy (vision Q8_0, 896-wide ffn_gate/up Q4_0 fallback)",
    },
    "q4k_vision_f16": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16")],
        "env": {},
        "note": "vision+projector F16, decoder current Q4_K policy",
    },
    "q4k_vision_f16_ffn_iq4nl": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_gate.weight", "iq4_nl"),
                         ("l.blk.*.ffn_up.weight", "iq4_nl")],
        "env": {},
        "note": "vision F16; 896-wide ffn_gate/up IQ4_NL (32-wide blocks) instead of Q4_0 fallback",
    },
    "q4k_vision_f16_ffn_q5_0": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision F16; 896-wide ffn_gate/up Q5_0 instead of Q4_0 fallback",
    },
    "q4k_vision_f16_ffn_q8_0": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_gate.weight", "q8_0"),
                         ("l.blk.*.ffn_up.weight", "q8_0")],
        "env": {},
        "note": "vision F16; 896-wide ffn_gate/up Q8_0 upper bound for geometry attribution",
    },
    "q4k_vision_q6k_ffn_iq4nl": {
        "type": "q4_k",
        "tensor_types": [("v.*", "q6_k"),
                         ("l.blk.*.ffn_gate.weight", "iq4_nl"),
                         ("l.blk.*.ffn_up.weight", "iq4_nl")],
        "env": {},
        "note": "vision Q6_K (proj fc2 896-wide falls back Q8_0); compact 4-bit-class candidate",
    },
    "q8_f32src": {
        "type": "q8_0",
        "source": "f32",
        "tensor_types": [],
        "env": {},
        "note": "current quantizer Q8_0 policy quantized from the F32 conversion (no F16 intermediate)",
    },
    "q8_fresh_lmhead_f16": {
        "type": "q8_0",
        "tensor_types": [("l.lm_head.weight", "f16")],
        "env": {},
        "note": "vision/projector F16 decoder Q8_0 except F16 lm_head",
    },
    "q4k_vf16_down_q5k_gu_q5": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_down.weight", "q5_k"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision F16; FFN down Q5_K, gate/up Q5_0",
    },
    "q4k_vf16_down_q6k_gu_q5": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_down.weight", "q6_k"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision F16; FFN down Q6_K, gate/up Q5_0",
    },
    "q4k_vf16_down_q8_gu_q5": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_down.weight", "q8_0"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision F16; FFN down Q8_0, gate/up Q5_0",
    },
    "q4k_vf16_down_q6k_gu_q8": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_down.weight", "q6_k"),
                         ("l.blk.*.ffn_gate.weight", "q8_0"),
                         ("l.blk.*.ffn_up.weight", "q8_0")],
        "env": {},
        "note": "vision F16; FFN down Q6_K, gate/up Q8_0",
    },
    "q4k_vf16_down_q5k_gu_q8": {
        "type": "q4_k",
        "tensor_types": [("v.*", "f16"),
                         ("l.blk.*.ffn_down.weight", "q5_k"),
                         ("l.blk.*.ffn_gate.weight", "q8_0"),
                         ("l.blk.*.ffn_up.weight", "q8_0")],
        "env": {},
        "note": "vision F16; FFN down Q5_K, gate/up Q8_0",
    },
    "q4k_vq8_down_q6k_gu_q5": {
        "type": "q4_k",
        "tensor_types": [("v.*", "q8_0"),
                         ("l.blk.*.ffn_down.weight", "q6_k"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision Q8_0; FFN down Q6_K, gate/up Q5_0",
    },
    "q4k_vq8_down_q8_gu_q5": {
        "type": "q4_k",
        "tensor_types": [("v.*", "q8_0"),
                         ("l.blk.*.ffn_down.weight", "q8_0"),
                         ("l.blk.*.ffn_gate.weight", "q5_0"),
                         ("l.blk.*.ffn_up.weight", "q5_0")],
        "env": {},
        "note": "vision Q8_0; FFN down Q8_0, gate/up Q5_0",
    },
    "q8_f32src_lmhead_f16": {
        "type": "q8_0",
        "source": "f32",
        "tensor_types": [("l.lm_head.weight", "f16")],
        "env": {},
        "note": "F32-source Q8 decoder with vision F16 and F16 lm_head",
    },
    "q8_f32src_lmhead_embed_f16": {
        "type": "q8_0",
        "source": "f32",
        "tensor_types": [("l.lm_head.weight", "f16"), ("l.embed_tokens.weight", "f16")],
        "env": {},
        "note": "F32-source Q8 decoder with vision F16 and F16 lm_head/embedding",
    },
    "q8_lmhead_policy_v1": {
        "type": "q8_0",
        "source": "f32",
        "tensor_types": [],
        "env": {"CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": "internvl2_q8_lmhead_v1"},
        "note": "selected internvl2_q8_lmhead_v1 policy from the F32 conversion",
    },
    "q8_policy_v1": {
        "type": "q8_0",
        "source": "f32",
        "tensor_types": [],
        "env": {"CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": "internvl2_q8_v1"},
        "note": "earlier internvl2_q8_v1 Q8-head policy from the F32 conversion",
    },
    "compact_policy_v1": {
        "type": "q4_k",
        "source": "f16",
        "tensor_types": [],
        "env": {"CRISPEMBED_QUANTIZE_INTERNVL2_POLICY": "internvl2_compact_v1"},
        "note": "named internvl2_compact_v1 policy from pinned F16",
    },
}
BACKENDS = ("cpu", "cuda", "vulkan")
DEFAULT_PAGES = [
    ("simple_form", "tests/regression/images/cc0/simple_form.png"),
    ("simple_table", "tests/regression/images/cc0/simple_table.jpg"),
]
STAGE_RE = re.compile(
    r"^\s*(\S+): cos_min=([-\d.eE+]+) cos_glob=([-\d.eE+]+) max_abs=([-\d.eE+]+) "
    r"\|mine\|=([-\d.eE+]+) \|ref\|=([-\d.eE+]+) (PASS|FAIL)\s*$"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edit_distance(a, b):
    if len(a) > len(b):
        a, b = b, a
    row = list(range(len(a) + 1))
    for i, ca in enumerate(b, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(a, 1):
            old = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
            prev = old
    return row[-1]


def text_metrics(expected, actual):
    def norm(s):
        return " ".join(s.split())
    e, a = norm(expected), norm(actual)
    ce, wa = edit_distance(e, a), edit_distance(e.split(), a.split())
    return {
        "normalized_reference": e,
        "normalized_native": a,
        "exact": e == a,
        "character_errors": ce,
        "word_errors": wa,
        "cer": ce / max(1, len(e)),
        "wer": wa / max(1, len(e.split())),
    }


def parse_stage_lines(stdout):
    stages = []
    for line in stdout.splitlines():
        m = STAGE_RE.match(line)
        if not m:
            continue
        name, cos_min, cos_glob, max_abs, mine, ref, verdict = m.groups()
        stages.append({
            "name": name,
            "cos_min": float(cos_min),
            "cos_glob": float(cos_glob),
            "max_abs": float(max_abs),
            "mine_norm": float(mine),
            "ref_norm": float(ref),
            "pass_cos_0999": verdict == "PASS",
        })
    return stages


def summarize_stages(stages, max_abs_budget=0.002, min_cos=0.999):
    if not stages:
        return {"count": 0, "complete": False}
    first_fail = next((s for s in stages if s["cos_min"] < min_cos), None)
    first_abs = next((s for s in stages if s["max_abs"] > max_abs_budget), None)
    worst_cos = min(stages, key=lambda s: s["cos_min"])
    worst_abs = max(stages, key=lambda s: s["max_abs"])
    return {
        "count": len(stages),
        "complete": True,
        "strict_min_cos": min_cos,
        "strict_max_abs": max_abs_budget,
        "earliest_stage_below_min_cos": None if first_fail is None else first_fail["name"],
        "earliest_stage_above_max_abs": None if first_abs is None else first_abs["name"],
        "all_stages_min_cos": all(s["cos_min"] >= min_cos for s in stages),
        "all_stages_max_abs": all(s["max_abs"] <= max_abs_budget for s in stages),
        "worst_cos_min": {"stage": worst_cos["name"], **{k: worst_cos[k] for k in
                          ("cos_min", "cos_glob", "max_abs", "mine_norm", "ref_norm")}},
        "worst_max_abs": {"stage": worst_abs["name"], **{k: worst_abs[k] for k in
                          ("cos_min", "cos_glob", "max_abs", "mine_norm", "ref_norm")}},
    }


def _read_proc_rss(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    values = {}
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            values["rss"] = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            values["hwm"] = int(line.split()[1])
    return values or None


def _nvidia_smi_used_mib():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    values = [float(x.strip()) for x in proc.stdout.splitlines() if x.strip()]
    return sum(values) if values else None


def _resource_sampler(pid, stop, out, gpu_available):
    while not stop.is_set():
        rss = _read_proc_rss(pid)
        if rss:
            if "rss" in rss:
                out["host_rss_peak_kib"] = max(out.get("host_rss_peak_kib", 0), rss["rss"])
            if "hwm" in rss:
                out["host_rss_hwm_kib"] = max(out.get("host_rss_hwm_kib", 0), rss["hwm"])
        if gpu_available and not stop.is_set():
            used = _nvidia_smi_used_mib()
            if used is not None:
                out["gpu_mem_peak_mib"] = max(out.get("gpu_mem_peak_mib", 0.0), used)
        stop.wait(0.1)


def run_command(label, command, log_path, env=None, timeout=10000, sample_resources=False):
    started = time.monotonic()
    resources = {}
    gpu_baseline = _nvidia_smi_used_mib() if sample_resources else None
    if sample_resources and gpu_baseline is not None:
        resources["gpu_mem_baseline_mib"] = round(gpu_baseline, 1)
    proc = subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    stop = threading.Event()
    sampler = None
    if sample_resources:
        sampler = threading.Thread(target=_resource_sampler,
                                   args=(proc.pid, stop, resources, gpu_baseline is not None), daemon=True)
        sampler.start()
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout_b, stderr_b = proc.communicate()
        stop.set()
        if sampler:
            sampler.join(timeout=1)
        raise
    stop.set()
    if sampler:
        sampler.join(timeout=1)
    if sample_resources:
        if gpu_baseline is not None and "gpu_mem_peak_mib" in resources:
            resources["gpu_mem_peak_delta_mib"] = round(
                max(0.0, resources["gpu_mem_peak_mib"] - gpu_baseline), 1)
            resources["gpu_mem_peak_mib"] = round(resources["gpu_mem_peak_mib"], 1)
        else:
            resources["gpu_mem_peak_delta_mib"] = None
    stdout = stdout_b.decode("utf-8", "replace")
    stderr = stderr_b.decode("utf-8", "replace")
    Path(log_path).write_bytes(b"--- stdout ---\n" + stdout_b + b"\n--- stderr ---\n" + stderr_b)
    result = {"label": label, "command": [str(x) for x in command], "returncode": proc.returncode,
              "elapsed_s": round(time.monotonic() - started, 2), "stdout": stdout, "stderr": stderr,
              "log": str(log_path)}
    if sample_resources:
        result["resources"] = resources
    return result


def parse_bench(stderr):
    result = {}
    for line in stderr.splitlines():
        m = re.search(r"\[internvl2-bench\] vision_encoder:\s+(\d+)ms", line)
        if m:
            result["vision_encoder_ms"] = int(m.group(1))
        m = re.search(r"\[internvl2-bench\] prefill:\s+(\d+)ms", line)
        if m:
            result["prefill_ms"] = int(m.group(1))
        m = re.search(r"\[internvl2-bench\] decode_total:\s+(\d+)ms \((\d+) steps\)", line)
        if m:
            result["decode_total_ms"] = int(m.group(1))
            result["decode_steps"] = int(m.group(2))
        m = re.search(r"\[internvl2-bench\] total:\s+(\d+)ms", line)
        if m:
            result["generate_total_ms"] = int(m.group(1))
    if result.get("decode_total_ms") is not None and result.get("decode_steps"):
        result["decode_ms_per_step"] = round(result["decode_total_ms"] / result["decode_steps"], 3)
    return result


def candidate_quantize_command(quantizer, source_path, output_path, name):
    if name not in CANDIDATE_RECIPES:
        raise KeyError(name)
    spec = CANDIDATE_RECIPES[name]
    cmd = [str(quantizer), str(source_path), str(output_path), spec["type"]]
    for pattern, kind in spec["tensor_types"]:
        cmd += ["--tensor-type", f"{pattern}={kind}"]
    return cmd


def tensor_type_census(path):
    from gguf import GGUFReader
    reader = GGUFReader(str(path), "r")
    counts = {}
    for tensor in reader.tensors:
        name = tensor.name
        if name.startswith("l.blk."):
            group = "l.blk." + next((k for k in ("attn_q", "attn_k", "attn_v", "attn_o",
                                                  "ffn_gate", "ffn_up", "ffn_down")
                                      if ("." + k + ".") in name), "other")
        elif name in ("l.embed_tokens.weight", "l.lm_head.weight"):
            group = name
        elif name.startswith("v.blk."):
            group = "v.blk"
        elif name.startswith("v."):
            group = ".".join(name.split(".")[:2])
        else:
            group = "other"
        kind = tensor.tensor_type.name
        group_counts = counts.setdefault(group, {})
        group_counts[kind] = group_counts.get(kind, 0) + 1
    return counts


def quantize_candidate(scratch, out, quantizer, sources, name):
    spec = CANDIDATE_RECIPES[name]
    source_kind = spec.get("source", "f16")
    if source_kind not in sources or not sources[source_kind]:
        raise SystemExit(f"candidate {name} needs source {source_kind}")
    source_info = sources[source_kind]
    source_path = source_info["path"]
    dest = scratch / "gguf" / f"internvl2-1b-{name}.gguf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    log_path = out / f"quantize-{name}.log"
    cmd = candidate_quantize_command(quantizer, source_path, dest, name)
    print(f"[quantize] {name}: {' '.join(cmd)}", flush=True)
    proc = run_command(f"quantize-{name}", cmd, log_path, env={**os.environ, **spec.get("env", {})},
                       timeout=3600)
    if proc["returncode"] != 0 or not dest.is_file():
        raise SystemExit(f"candidate quantization {name} failed; see {log_path.name}")
    sha = sha256_file(dest)
    info = {
        "path": str(dest),
        "file": dest.name,
        "sha256": sha,
        "bytes": dest.stat().st_size,
        "revision": f"quantized-from-f16-{source_info['sha256'][:12]}",
        "repository": "local-quantized-from-pinned-f16",
        "source_f16": {k: v for k, v in source_info.items() if k != "path"},
        "source_kind": source_kind,
        "quantizer": os.path.basename(str(quantizer)),
        "quantizer_sha256": sha256_file(quantizer),
        "recipe": {"name": name, **spec,
                   "command": [str(x).replace(str(source_path), "$SOURCE").replace(str(dest), "$OUT")
                               for x in cmd]},
        "quantize_elapsed_s": proc["elapsed_s"],
        "quantize_log": log_path.name,
        "tensor_type_census": tensor_type_census(dest),
    }
    return info


def ensure_sources(scratch, variants):
    from huggingface_hub import hf_hub_download, snapshot_download
    scratch.mkdir(parents=True, exist_ok=True)
    model_dir = scratch / "model"
    if not (model_dir / "model.safetensors").is_file():
        snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=str(model_dir))
    ws = model_dir / "model.safetensors"
    wsha = sha256_file(ws)
    if wsha != WEIGHTS_SHA256:
        raise SystemExit(f"upstream model.safetensors {wsha} != pinned {WEIGHTS_SHA256}")
    ggufs = {}
    for name in variants:
        if name not in VARIANTS or name == "f32":
            continue
        spec = VARIANTS[name]
        path = scratch / "gguf" / spec["file"]
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download(GGUF_REPO, spec["file"], revision=GGUF_REVISION,
                            local_dir=str(scratch / "gguf"))
        sha = sha256_file(path)
        if sha != spec["sha256"]:
            raise SystemExit(f"{name} GGUF {sha} != pinned {spec['sha256']}")
        ggufs[name] = {"path": str(path), "file": spec["file"], "sha256": sha, "revision": GGUF_REVISION,
                       "repository": GGUF_REPO, "bytes": path.stat().st_size}
    return str(model_dir), ggufs


def convert_f32(scratch, model_dir, out):
    dest = scratch / "gguf" / F32_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TMPDIR": str(scratch / "tmp")}
    (scratch / "tmp").mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(CONVERTER), "--model", str(model_dir), "--output", str(dest), "--dtype", "f32"]
    print("[f32] converting pinned snapshot", flush=True)
    p = run_command("convert-f32", cmd, out / "convert-f32.log", env=env, timeout=1800)
    if p["returncode"] != 0 or not dest.is_file():
        raise SystemExit("F32 conversion failed; see convert-f32.log")
    return {"path": str(dest), "file": dest.name, "sha256": sha256_file(dest), "bytes": dest.stat().st_size,
            "revision": f"converted-from-{MODEL_REVISION}", "repository": MODEL,
            "converter": str(CONVERTER.relative_to(ROOT)),
            "converter_sha256": sha256_file(CONVERTER), "elapsed_s": p["elapsed_s"]}


def detect_cuda_arch():
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    caps = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return sorted(caps)[0].replace(".", "") if caps and proc.returncode == 0 else ""


def backend_env(backend):
    return {"INTERNVL2_OCR_FORCE_CPU": "1" if backend == "cpu" else "0"}


def configure_flags(backend, cuda_arch=""):
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"]
    if backend == "cpu":
        flags += ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF"]
    elif backend == "cuda":
        flags += ["-DGGML_CUDA=ON", "-DGGML_CUDA_NO_VMM=ON",
                  f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}", "-DGGML_VULKAN=OFF"]
    else:
        flags += ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON"]
    return flags


def build_native(scratch, out, backend="cpu", cuda_arch="", jobs=2, build_quantizer=False):
    build = scratch / f"build-internvl2-fresh-{backend}"
    log = out / "native-build.log"
    env = None
    if backend == "cuda":
        stubs = "/usr/local/cuda/lib64/stubs"
        if os.path.isdir(stubs):
            env = {**os.environ, "LIBRARY_PATH": f"{stubs}:{os.environ.get('LIBRARY_PATH', '')}"}
    if not (build / "CMakeCache.txt").is_file():
        cmd = ["cmake", "-S", str(ROOT), "-B", str(build)] + configure_flags(backend, cuda_arch)
        if backend == "cuda" and os.path.isfile("/usr/local/cuda/bin/nvcc"):
            cmd.append("-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc")
        p = run_command("configure", cmd, out / "native-configure.log", env=env)
        if p["returncode"]:
            raise SystemExit("native configure failed; see native-configure.log")
    targets = ["test-internvl2-fresh-compare"]
    if build_quantizer:
        targets.append("crispembed-quantize")
    p = run_command("build", ["cmake", "--build", str(build), "--target", *targets,
                              "--parallel", str(jobs)], log, env=env)
    if p["returncode"]:
        raise SystemExit("native build failed; see native-build.log")
    exe = build / "test-internvl2-fresh-compare"
    if not exe.is_file():
        raise SystemExit("built executable missing")
    quantizer = build / "crispembed-quantize"
    if build_quantizer and not quantizer.is_file():
        raise SystemExit("built quantizer missing")
    build_info = {"build_dir": str(build), "binary_sha256": sha256_file(exe),
                  "backend": backend, "cuda_arch": cuda_arch or None,
                  "command": p["command"], "elapsed_s": p["elapsed_s"]}
    if build_quantizer:
        build_info["quantizer_sha256"] = sha256_file(quantizer)
        build_info["targets"] = targets
    return str(exe), (str(quantizer) if build_quantizer else None), build_info


def page_specs(args):
    if args.image:
        pages = []
        for item in args.image:
            if ":" in item and Path(item.split(":", 1)[1]).is_file():
                pid, path = item.split(":", 1)
            else:
                path = item
                pid = Path(path).stem
            pages.append((pid, path))
        return pages
    return [(pid, str(ROOT / rel)) for pid, rel in DEFAULT_PAGES]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", action="append", help="id:path or path (repeatable; default bounded repo pages)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit-pages", type=int, default=0)
    ap.add_argument("--variants", default="f16,q8_0,f32",
                    help="comma list from f16,q8_0,q4_k,f32 (default all)")
    ap.add_argument("--extra-variants", default="",
                    help="comma list of research candidates quantized from the pinned F16 "
                         "(choices: " + ",".join(CANDIDATE_RECIPES) + ")")
    ap.add_argument("--gelu-arms", default="tanh,erf",
                    help="comma list from tanh,erf (default both)")
    ap.add_argument("--native-backend", choices=BACKENDS, default="cpu",
                    help="native test build/run backend (default cpu)")
    ap.add_argument("--cuda-arch", default="",
                    help="CUDA compute capability digits (e.g. 75); auto-detected when omitted")
    ap.add_argument("--f32-exact", action="store_true",
                    help="enable CRISPEMBED_INTERNVL2_F32_EXACT=1 for the native runs")
    ap.add_argument("--precision-modes", default="",
                    help="comma list of precision scopes from " + ",".join(PRECISION_MODES) +
                         " (default: f32 with --f32-exact else legacy)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep per-page reference.gguf/tiles/prompt scratch files for follow-up probes")
    args = ap.parse_args(argv)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    extra_variants = [v.strip() for v in args.extra_variants.split(",") if v.strip()]
    arms = [a.strip() for a in args.gelu_arms.split(",") if a.strip()]
    if not variants or any(v not in VARIANTS for v in variants) or len(set(variants)) != len(variants):
        ap.error(f"invalid --variants {args.variants!r}")
    if (any(v not in CANDIDATE_RECIPES for v in extra_variants) or
            len(set(extra_variants)) != len(extra_variants) or
            set(extra_variants) & set(variants)):
        ap.error(f"invalid --extra-variants {args.extra_variants!r}")
    if not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        ap.error(f"invalid --gelu-arms {args.gelu_arms!r}")
    precision_mode_arg = args.precision_modes.strip()
    if precision_mode_arg:
        precision_modes = [m.strip() for m in precision_mode_arg.split(",") if m.strip()]
        if (not precision_modes or any(m not in PRECISION_MODES for m in precision_modes) or
                len(set(precision_modes)) != len(precision_modes)):
            ap.error(f"invalid --precision-modes {args.precision_modes!r}")
    else:
        precision_modes = ["f32" if args.f32_exact else "legacy"]
    append_mode_suffix = bool(precision_mode_arg)
    cuda_arch = ""
    if args.native_backend == "cuda":
        cuda_arch = args.cuda_arch.strip() or detect_cuda_arch()
        if not cuda_arch:
            raise SystemExit("CUDA backend requested but no CUDA device was detected; pass --cuda-arch")

    out = Path(os.environ.get("HEAVY_OUT", "out"))
    scratch = Path(os.environ.get("HEAVY_SCRATCH", "scratch"))
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    source_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD", ],
                                   capture_output=True, text=True).stdout.strip()
    source_variants = list(variants)
    needs_f32_source = any(CANDIDATE_RECIPES[n].get("source", "f16") == "f32" for n in extra_variants)
    if extra_variants and "f16" not in source_variants:
        source_variants.append("f16")
    model_dir, ggufs = ensure_sources(scratch, source_variants)
    f16_source = dict(ggufs["f16"]) if "f16" in ggufs else None
    f32_source = None
    if "f32" in variants or needs_f32_source:
        f32_conv = convert_f32(scratch, model_dir, out)
        f32_source = f32_conv
        if "f32" in variants:
            ggufs["f32"] = f32_conv
    if extra_variants and "f16" not in variants:
        ggufs.pop("f16", None)
    exe, quantizer, build_info = build_native(scratch, out, args.native_backend, cuda_arch, args.jobs,
                                              build_quantizer=bool(extra_variants))
    for name in extra_variants:
        ggufs[name] = quantize_candidate(scratch, out, quantizer,
                                         {"f16": f16_source, "f32": f32_source}, name)
    pages = page_specs(args)
    if args.limit_pages > 0:
        pages = pages[:args.limit_pages]

    def public_gguf(v):
        return {k: val for k, val in v.items() if k != "path"}

    report = {
        "schema": "crispembed.internvl2.fresh-comparison.v2",
        "source_commit": source_commit,
        "upstream": {"repository": MODEL, "revision": MODEL_REVISION, "weights_sha256": WEIGHTS_SHA256},
        "gguf_repository": GGUF_REPO,
        "gguf_revision": GGUF_REVISION,
        "variants": {k: public_gguf(v) for k, v in ggufs.items()},
        "arms": {a: ARMS[a] for a in arms},
        "precision_modes": precision_modes,
        "native_backend": args.native_backend,
        "native_cuda_arch": cuda_arch or None,
        "f32_exact": bool(args.f32_exact),
        "extra_variants": extra_variants,
        "build_mode": os.environ.get("CRISPEMBED_BUILD_MODE", "portable"),
        "threads": args.threads,
        "max_new_tokens": args.max_new_tokens,
        "qualification": {"quality_qualified": False, "port_qualified": False,
                          "model_publication": False, "default_changed": False,
                          "note": "Diagnostic comparison only; no precision or default is promoted."},
        "native_build": build_info,
        "cases": {},
    }
    report_path = out / "internvl2-fresh-compare.json"

    def save_report():
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(report_path)

    save_report()

    env_common = {
        **os.environ,
        "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    failures = []
    for pid, image_path in pages:
        cdir = out / pid
        cdir.mkdir(parents=True, exist_ok=True)
        wdir = scratch / "work" / pid
        wdir.mkdir(parents=True, exist_ok=True)
        ref_gguf = wdir / "reference.gguf"
        tiles_path = wdir / "tiles.f32"
        prompt_path = wdir / "prompt.ids"
        completion_path = wdir / "completion.ids"
        upstream_json = wdir / "upstream.json"
        upstream_log = cdir / "upstream.log"
        # Upstream is its own process so torch memory is released before native.
        cmd = [
            sys.executable, str(DUMPER), "--model", model_dir, "--image", image_path,
            "--output", str(ref_gguf), "--result-json", str(upstream_json),
            "--tiles-out", str(tiles_path), "--prompt-ids-out", str(prompt_path),
            "--completion-ids-out", str(completion_path),
            "--max-new-tokens", str(args.max_new_tokens), "--threads", str(args.threads),
        ]
        print(f"[{pid}] upstream reference", flush=True)
        up = run_command("upstream", cmd, upstream_log, env=env_common)
        if up["returncode"] != 0 or not upstream_json.is_file():
            report["cases"][pid] = {"status": "upstream_failed",
                                    "upstream": {k: v for k, v in up.items() if k not in ("stdout", "stderr")}}
            failures.append(f"{pid}:upstream")
            save_report()
            continue
        upstream_result = json.loads(upstream_json.read_text(encoding="utf-8"))
        # Do not duplicate gigantic model arrays in the small report; retain IDs,
        # text and the stage shapes/hashes.
        case = {
            "status": "started",
            "image": image_path,
            "image_sha256": sha256_file(image_path),
            "upstream": {
                "n_tiles": upstream_result["n_tiles"],
                "n_image_tokens": upstream_result["n_image_tokens"],
                "image_size": upstream_result["image_size"],
                "prompt_ids": upstream_result["prompt_ids"],
                "completion_ids": upstream_result["completion_ids"],
                "completion_text": upstream_result["completion_text"],
                "completion_raw_text": upstream_result["completion_raw_text"],
                "packages": upstream_result["packages"],
                "platform": upstream_result["platform"],
                "elapsed_s": upstream_result["elapsed_s"],
                "prompt_sha256": upstream_result["prompt_sha256"],
                "completion_sha256": upstream_result["completion_sha256"],
                "stage_shapes": upstream_result.get("stages", {}),
                "reference_gguf_sha256": upstream_result.get("reference_gguf_sha256"),
            },
            "variants": {},
        }
        for vname, vinfo in ggufs.items():
            for arm in arms:
                for pmode in precision_modes:
                    label = f"{vname}/{arm}" + (f"/{pmode}" if append_mode_suffix else "")
                    tag = f"{vname}-{arm}" + (f"-{pmode}" if append_mode_suffix else "")
                    nout = cdir / f"{tag}-native.json"
                    nlog = cdir / f"{tag}-native.log"
                    ncmd = [exe, vinfo["path"], str(tiles_path), str(prompt_path), str(completion_path),
                            str(ref_gguf), str(nout), str(args.max_new_tokens), str(args.threads)]
                    print(f"[{pid}] native {label}", flush=True)
                    env = {**env_common, **backend_env(args.native_backend), **ARMS[arm],
                           "CRISPEMBED_INTERNVL2_BENCH": "1", **PRECISION_MODES[pmode]}
                    if pmode in ("legacy", "default", "f32"):
                        env.pop("CRISPEMBED_INTERNVL2_PRECISION_MODE", None)
                    nr = run_command(f"native-{tag}", ncmd, nlog, env=env, sample_resources=True)
                    if nr["returncode"] != 0 or not nout.is_file():
                        case["variants"][label] = {
                            "status": "native_failed", "precision": vname, "arm": arm,
                            "precision_mode": pmode,
                            "run": {k: v for k, v in nr.items() if k not in ("stdout", "stderr")}}
                        failures.append(f"{pid}:{label}")
                        report["cases"][pid] = case
                        save_report()
                        continue
                    native = json.loads(nout.read_text(encoding="utf-8"))
                    stages = parse_stage_lines(nr["stdout"])
                    out_log = cdir / f"{tag}-native-stage-lines.log"
                    out_log.write_text("\n".join(line for line in nr["stdout"].splitlines()
                                                 if STAGE_RE.match(line)) + "\n", encoding="utf-8")
                    ids_equal = native["generate_ids"] == upstream_result["completion_ids"]
                    first_diff = next((i for i, (a, b) in enumerate(zip(native["generate_ids"],
                                                                        upstream_result["completion_ids"]))
                                       if a != b),
                                      None if len(native["generate_ids"]) == len(upstream_result["completion_ids"])
                                      else min(len(native["generate_ids"]),
                                               len(upstream_result["completion_ids"])))
                    case["variants"][label] = {
                        "status": "ok",
                        "precision": vname,
                        "arm": arm,
                        "precision_mode": pmode,
                        "env": {**ARMS[arm], **PRECISION_MODES[pmode]},
                        "gguf": public_gguf(vinfo),
                        "run": {k: v for k, v in nr.items() if k not in ("stdout", "stderr")},
                        "resources": nr.get("resources", {}),
                        "bench": parse_bench(nr["stderr"]),
                        "native": {
                            "n_tiles": native["n_tiles"],
                            "n_image_tokens": native["n_image_tokens"],
                            "embed_dim": native["embed_dim"],
                            "generate_ok": native["generate_ok"],
                            "generate_eos": native["generate_eos"],
                            "generate_capped": native["generate_capped"],
                            "generate_ids": native["generate_ids"],
                            "generate_text": native["generate_text"],
                            "timings": native.get("timings"),
                            "peak_rss_kib": native.get("peak_rss_kib"),
                        },
                        "decoded_comparison": {
                            "ids_equal": ids_equal,
                            "first_differing_index": first_diff,
                            "lengths": {"upstream": len(upstream_result["completion_ids"]),
                                        "native": len(native["generate_ids"])},
                            "text": text_metrics(upstream_result["completion_text"], native["generate_text"]),
                        },
                        "stages": stages,
                        "stage_summary": summarize_stages(stages),
                        "stage_log_sha256": sha256_file(out_log),
                    }
                    if not stages:
                        failures.append(f"{pid}:{label}:no-stages")
                    report["cases"][pid] = case
                    save_report()
        case["status"] = ("complete" if len(case["variants"]) ==
                          len(ggufs) * len(arms) * len(precision_modes) else "incomplete")
        report["cases"][pid] = case
        save_report()
        # Drop large scratch intermediates only after all variants consumed them.
        if not args.keep_work:
            for p in (ref_gguf, tiles_path):
                try:
                    p.unlink()
                except OSError:
                    pass

    report["status"] = "complete" if not failures else "failed_or_incomplete"
    report["failures"] = failures
    save_report()

    lines = ["### InternVL2-1B fresh hosted comparison (F32 upstream vs native variants)", "",
             f"Source `{source_commit}`, upstream `{MODEL}@{MODEL_REVISION[:12]}`, GGUF "
             f"`{GGUF_REPO}@{GGUF_REVISION[:12]}`, build `{report['build_mode']}`, threads {args.threads}", ""]
    for pid, case in report["cases"].items():
        if "upstream" not in case or "n_tiles" not in case["upstream"]:
            lines.append(f"- **{pid}**: {case.get('status')}")
            continue
        up = case["upstream"]
        lines.append(f"#### {pid} ({up['n_tiles']} tiles, {up['n_image_tokens']} image tokens, "
                     f"prompt {len(up['prompt_ids'])}, completion {len(up['completion_ids'])})")
        for vname, vr in case.get("variants", {}).items():
            if vr.get("status") != "ok":
                lines.append(f"- **{vname}**: {vr.get('status')}")
                continue
            ss = vr["stage_summary"]
            dc = vr["decoded_comparison"]
            bench = vr.get("bench", {})
            resources = vr.get("resources", {})
            lines.append(
                f"- **{vname}** ({vr['gguf']['sha256'][:12]}): stages {ss['count']}, earliest <{ss['strict_min_cos']} "
                f"`{ss['earliest_stage_below_min_cos']}`, earliest >{ss['strict_max_abs']} abs "
                f"`{ss['earliest_stage_above_max_abs']}`; worst cos `{ss['worst_cos_min']['stage']}` "
                f"{ss['worst_cos_min']['cos_min']:.6f}, worst abs `{ss['worst_max_abs']['stage']}` "
                f"{ss['worst_max_abs']['max_abs']:.3g}; decoded IDs equal={dc['ids_equal']} "
                f"first_diff={dc['first_differing_index']} CER={dc['text']['cer']:.4f}; "
                f"prefill={bench.get('prefill_ms')}ms decode={bench.get('decode_ms_per_step')}ms/step "
                f"rss_hwm={resources.get('host_rss_hwm_kib')}KiB "
                f"gpu_peak_delta={resources.get('gpu_mem_peak_delta_mib')}MiB")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
