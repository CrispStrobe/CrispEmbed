#!/usr/bin/env python3
"""Hosted LightOnOCR-2 real-HF hooked reference + non-profile3 native trace.

Pins the LightOnOCR-2-1B checkpoint/revision/GGUF bytes, captures the real
Transformers README arm (pinned processor chat template + forward hooks) on the
degraded panel page, runs the separate observer build of the native LightOnOCR-2
engine (F16 and Q4_K), and writes compact per-stage comparison receipts.

Raw original arrays stay in $HEAVY_OUT/raw/reference-*; the F16 observer dump
stays in $HEAVY_OUT/raw/native-f16-observed; other native dumps remain in
hosted scratch but their per-file SHA-256 manifests are retained in $HEAVY_OUT.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", "out")).resolve()
SCR = Path(os.environ.get("HEAVY_SCRATCH", "scratch")).resolve()
MODEL_ID = "lightonai/LightOnOCR-2-1B"
MODEL_REV = "be7c41313c30e940fe5571de59e5fabc779e00c8"
CONFIG_SHA = "43b62f9ec0a7207f67fd032f7ef9719fa8b6b44d7b3cf20fbc2346329493ff3a"
CKPT_SHA = "cbe12d0831cca119facce91268fc7c5fb72babdf919a6e352e3131bda85c8fbb"
CKPT_BYTES = 2011367489
PAGE_NAME = "real_de-degraded-freiligrath-46.jpg"
PAGE_SHA = "1673be87eec8e4dac9d5d2f7a0341e88e6e0498b8044e10dd282220773603bfd"
GGUF = {
    "f16": {"repo": "cstr/lightonocr-GGUF", "filename": "lightonocr-1b-f16.gguf",
            "revision": "f7c097777d5e971df3813e6b28a4ab5647553ffd",
            "sha256": "3b3ee7fa3545ef5c5053dfb16f5a99f878c024edffdf66cba0470c76396cd7a9",
            "bytes": 2326522944},
    "q4_k": {"repo": "cstr/lightonocr-GGUF", "filename": "lightonocr-1b-q4_k.gguf",
             "revision": "f7c097777d5e971df3813e6b28a4ab5647553ffd",
             "sha256": "c162d1af62d24db1228fcbc3344e8aa3b572361240a5be741c738014e994536f",
             "bytes": 654593120},
}
PANEL_DATASET = "crispembed-vlm-parity-pages"  # of the account in KAGGLE_ACCOUNT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def manifest(directory: Path) -> dict:
    files = []
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            files.append({"path": str(p.relative_to(directory)), "bytes": p.stat().st_size,
                          "sha256": sha256(p)})
    return {"directory_name": directory.name, "files": files,
            "total_bytes": sum(f["bytes"] for f in files)}


def run(argv, log_path: Path, env=None, timeout=7200) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(v) for v in argv]
    log("+ " + " ".join(argv[:8]) + (" ..." if len(argv) > 8 else ""))
    with log_path.open("w") as stream:
        stream.write("ARGV " + json.dumps(argv) + "\n")
        stream.flush()
        proc = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=timeout)
        stream.write(f"\nEXIT {proc.returncode}\n")
    return proc.returncode


def find_page(search_roots, scratch: Path) -> Path:
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob(PAGE_NAME):
            if p.is_file() and sha256(p) == PAGE_SHA:
                return p
    pages = scratch / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    account = env.get("KAGGLE_ACCOUNT", "").strip()
    if not account:
        raise RuntimeError("panel page not found; set KAGGLE_ACCOUNT to download it")
    rc = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", f"{account}/{PANEL_DATASET}",
                         "-p", str(pages), "--unzip"], env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, timeout=300)
    if rc.returncode != 0:
        raise RuntimeError("panel page download failed (auth or Kaggle CLI unavailable)")
    for p in pages.rglob(PAGE_NAME):
        if p.is_file() and sha256(p) == PAGE_SHA:
            return p
    raise RuntimeError("panel page hash not found after dataset download")


def main() -> int:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pages-dir", type=Path, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--only-page", default=PAGE_NAME)
    args = ap.parse_args()
    if args.only_page != PAGE_NAME:
        ap.error("this bounded lane pins the degraded panel page only")
    if not args.max_new_tokens <= 2048:
        ap.error("max-new-tokens must be <=2048")
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise RuntimeError("HEAVY_OUT must be empty on a fresh lane")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {
        "schema": "crispembed.lightonocr2.stage-diff.v1",
        "status": "running",
        "git_commit": commit,
        "model": {"repo": MODEL_ID, "revision": MODEL_REV,
                  "config_sha256": CONFIG_SHA, "checkpoint_sha256": CKPT_SHA,
                  "checkpoint_bytes": CKPT_BYTES},
        "page": {"name": PAGE_NAME, "sha256": PAGE_SHA},
        "max_new_tokens": args.max_new_tokens,
        "reference": None,
        "native_models": {},
        "comparisons": {},
        "raw_manifests": {},
        "errors": [],
    }
    write_json(OUT / "result.json", report)

    try:
        from huggingface_hub import snapshot_download, hf_hub_download
    except Exception as exc:
        report["errors"].append("huggingface_hub unavailable: " + repr(exc))
        write_json(OUT / "result.json", report)
        return 1

    # 1. Verify pinned HF snapshot and GGUFs.
    model_dir = SCR / "hf-lightonocr2"
    if not (model_dir / "model.safetensors").exists():
        log("downloading pinned LightOnOCR-2-1B snapshot")
        snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=str(model_dir), allow_patterns=[
            "config.json", "generation_config.json", "processor_config.json",
            "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "model.safetensors"])
    config_path = model_dir / "config.json"
    ckpt_path = model_dir / "model.safetensors"
    if sha256(config_path) != CONFIG_SHA:
        raise RuntimeError("pinned config.json hash differs")
    if ckpt_path.stat().st_size != CKPT_BYTES or sha256(ckpt_path) != CKPT_SHA:
        raise RuntimeError("pinned checkpoint bytes/hash differ")
    report["model"]["local_files"] = {
        "config_sha256": CONFIG_SHA, "checkpoint_sha256": CKPT_SHA,
        "checkpoint_bytes": CKPT_BYTES,
    }
    write_json(OUT / "result.json", report)

    gguf_paths = {}
    for precision, spec in GGUF.items():
        target = SCR / "gguf" / spec["filename"]
        if not target.exists():
            log(f"downloading {precision} GGUF")
            fetched = hf_hub_download(spec["repo"], spec["filename"], revision=spec["revision"],
                                      local_dir=str(SCR / "gguf"))
            target = Path(fetched)
        if target.stat().st_size != spec["bytes"] or sha256(target) != spec["sha256"]:
            raise RuntimeError(f"pinned {precision} GGUF bytes/hash differ")
        gguf_paths[precision] = target
        report["native_models"][precision] = dict(spec, local_path_name=target.name)
    write_json(OUT / "result.json", report)

    # 2. Locate the frozen degraded panel page.
    search = []
    if args.pages_dir:
        search.append(args.pages_dir)
    search.append(Path("/kaggle/input"))
    page = find_page(search, SCR)
    report["page"]["resolved"] = str(page)
    write_json(OUT / "result.json", report)

    # 3. Build the separate observer binary (portable CPU; never in release lib).
    build = SCR / "build"
    build_log = OUT / "logs"
    build_log.mkdir(exist_ok=True)
    env_clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("CRISPEMBED_LIGHTON", "LOCR_")) and k != "CRISPEMBED_MAX_PIXELS"}
    env_clean.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                     TOKENIZERS_PARALLELISM="false")
    rc = run(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
              "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF", "-DGGML_CUDA=OFF",
              "-DGGML_VULKAN=OFF"], build_log / "cmake-configure.log", env=env_clean)
    if rc:
        raise RuntimeError("CMake configure failed")
    rc = run(["cmake", "--build", build, "--target", "lightonocr3-trace", "--parallel", "2"],
             build_log / "cmake-build.log", env=env_clean)
    if rc:
        raise RuntimeError("observer build failed")
    binary = build / "lightonocr3-trace"
    report["binary"] = {"path_name": binary.name, "sha256": sha256(binary)}
    write_json(OUT / "result.json", report)

    # 4. Capture the real Transformers reference on the degraded page.
    ref_dir = OUT / "raw" / "reference-degraded"
    rc = run([sys.executable, "tools/dump_lightonocr2_reference.py",
              "--model-dir", model_dir, "--image", page, "--output", ref_dir,
              "--max-new-tokens", args.max_new_tokens, "--dtype", "float32",
              "--device", "cpu", "--attn", "eager", "--model-revision", MODEL_REV],
             OUT / "logs" / "reference.log", env=env_clean, timeout=7200)
    if rc:
        raise RuntimeError("original Transformers reference failed")
    ref_meta = json.loads((ref_dir / "reference.json").read_text())
    ref_meta.pop("arrays", None)
    report["reference"] = ref_meta
    ref_ids = json.loads((ref_dir / "reference.json").read_text())["token_ids"]
    report["reference_manifest"] = manifest(ref_dir)
    write_json(OUT / "result.json", report)

    # 5. Native observer traces. Keep F16 observed raw in the uploaded artifact;
    #    Q4_K / forced raw dumps are hashed then left in hosted scratch.
    native_root = SCR / "native"
    native_root.mkdir(exist_ok=True)
    arms = [("f16-observed", "f16", "observe", "observe", args.max_new_tokens),
            ("q4_k-observed", "q4_k", "observe", "observe", args.max_new_tokens)]
    if 0 < len(ref_ids) <= 2048:
        arms.append(("f16-forced", "f16", "forced", "observe", len(ref_ids)))
    raw_keep = {"f16-observed"}
    for arm, precision, forcing, observer, cap in arms:
        target = native_root / arm
        if target.exists():
            raise RuntimeError(f"native output dir already exists: {arm}")
        forced_arg = "-"
        if forcing == "forced":
            forced_file = SCR / "native" / f"{arm}-forced-ids.txt"
            forced_file.write_text(" ".join(map(str, ref_ids)) + "\n")
            forced_arg = str(forced_file)
        rc = run([binary, gguf_paths[precision], page, target, str(cap), forced_arg, observer],
                 OUT / "logs" / f"native-{arm}.log", env=env_clean, timeout=7200)
        if rc:
            raise RuntimeError(f"native trace failed: {arm}")
        trace = json.loads((target / "trace.json").read_text())
        cmp_path = OUT / "comparisons" / f"{arm}.json"
        rc = run([sys.executable, "tools/compare_lightonocr2.py",
                  "--reference", ref_dir, "--native", target, "--output", cmp_path],
                 OUT / "logs" / f"compare-{arm}.log", env=env_clean, timeout=1800)
        if rc:
            raise RuntimeError(f"comparison failed: {arm}")
        cmp = json.loads(cmp_path.read_text())
        report["comparisons"][arm] = {
            k: cmp.get(k) for k in ("pass_0_97", "first_failed_stage", "decoded", "errors")
        } | {"failed_stages_count": len(cmp.get("failed_stages", [])),
             "reported_stages": len(cmp.get("stages", {}))}
        report["raw_manifests"][arm] = {
            "directory_name": arm,
            "total_bytes": manifest(target)["total_bytes"],
            "files": manifest(target)["files"],
            "retained_in_artifact": arm in raw_keep,
        }
        if arm in raw_keep:
            dest = OUT / "raw" / f"native-{arm}"
            subprocess.run(["cp", "-a", str(target), str(dest)], check=True)
        # copy compact trace metadata
        write_json(OUT / "traces" / f"{arm}.json", trace)
        write_json(OUT / "result.json", report)
        log(f"{arm}: pass={cmp['pass_0_97']} first_failed={cmp['first_failed_stage']} "
            f"ids_exact={cmp['decoded']['ids_exact']} text_exact={cmp['decoded']['text_exact']}")

    report["status"] = "completed"
    report["stage_gate_pass"] = all(v["pass_0_97"] for v in report["comparisons"].values())
    write_json(OUT / "result.json", report)
    lines = ["# LightOnOCR-2 hooked stage diff (degraded panel page)", "",
             f"- commit: `{commit}`",
             f"- model: `{MODEL_ID}@{MODEL_REV}`",
             f"- page: `{PAGE_NAME}` `{PAGE_SHA}`",
             f"- reference: real Transformers {ref_meta['dtype']}/{ref_meta['device']}/{ref_meta['attention']}, "
             f"prompt {ref_meta['prompt_tokens']} tokens, {ref_meta['image_tokens']} image tokens, "
             f"greedy {len(ref_ids)} output IDs",
             f"- native FF16/Q4_K GGUFs: `{GGUF['f16']['sha256']}` / `{GGUF['q4_k']['sha256']}`",
             f"- stage gate (cosine >=0.97): **{'PASS' if report['stage_gate_pass'] else 'FAIL'}**", "",
             "| arm | pass | first failed stage | IDs exact | text exact | failed stages |",
             "|---|---|---|---|---|---|"]
    for arm, row in report["comparisons"].items():
        lines.append(f"| {arm} | {'yes' if row['pass_0_97'] else 'no'} | {row['first_failed_stage']} | "
                     f"{row['decoded']['ids_exact']} | {row['decoded']['text_exact']} | {row['failed_stages_count']} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    write_json(OUT / "raw-manifests.json", report["raw_manifests"] | {"reference": report["reference_manifest"]})
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        # best-effort failure receipt without credentials or scratch paths
        try:
            out = Path(os.environ.get("HEAVY_OUT", "out")).resolve()
            out.mkdir(parents=True, exist_ok=True)
            path = out / "result.json"
            data = json.loads(path.read_text()) if path.exists() else {}
            data.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:1500])
            write_json(path, data)
        except Exception:
            pass
        print(f"lightonocr2_stage_diff: {exc}", file=sys.stderr, flush=True)
        rc = 1
    sys.exit(rc)
