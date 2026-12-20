#!/usr/bin/env python3
"""Validate the selected Unlimited-OCR-2 Q8_0 policy on real/hold-out pages.

Clones are built by kernel.py; this runner downloads the pinned published F16
GGUF, quantizes the named policy `unlimited_ocr2_q8_shared16_vision16_v1` from
it, verifies the policy file extent/type census, and runs free-decoding CLI
comparisons on:
  * five pinned real scans from docs/ocr-real-scans-v2.json with original
    reference IDs/text in tests/results/ocr-real-scans/ref-uocr2.json;
  * three held-out synthetic pages (`two-column`, `a4-dense`, `scan-sim`) from
    the frozen trial renderer, compared against native F16 (the four original-
    reference trial pages were the tuning panel, so these are unseen).
Both F16 and the Q8 policy run on the same host/device with the current default
runtime (no VISION_F32 override), tiled + fast decoder. Nothing is published or
made default. A separate bounded current-runtime Q4_K search was already
negative in the v5 sweep; this run only records that negative/caveat.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import shutil

ROOT = Path(__file__).resolve().parents[3]
DEVICE = os.environ.get("UOCR2_VAL_DEVICE", "cpu")
COMMIT = os.environ.get("UOCR2_VAL_COMMIT", "unknown")
BUILD = Path(os.environ.get("UOCR2_VAL_BUILD", "/kaggle/temp/b"))
SCRATCH = Path(os.environ.get("UOCR2_VAL_SCRATCH", "/kaggle/temp/uocr2-val"))
OUT = Path(os.environ.get("UOCR2_VAL_OUT", f"/kaggle/working/uocr2-q8-validation-{DEVICE}"))
POLICY = "unlimited_ocr2_q8_shared16_vision16_v1"
F16_URL = ("https://huggingface.co/cstr/Unlimited-OCR-2-GGUF/resolve/"
           "e3af0c0c4bfa241c161db64ca36f3c63d3ca8378/unlimited-ocr-2-f16.gguf")
F16_SHA = "487b887eddaf73e070cd98c3e10d112d21749036ca06b5e7fc103c3fb4def517"
F16_BYTES = 6692677696
Q8_BYTES = 4002527360
REAL_IDS = [
    "en-prose-constitution-13",
    "de-fraktur-grimm-319",
    "en-table-climatic-26",
    "de-degraded-freiligrath-46",
    "receipt-cord-test-16",
]
HELDOUT_IDS = ["two-column", "a4-dense", "scan-sim"]
HELDOUT_MAX = {"two-column": 1024, "a4-dense": 2048, "scan-sim": 1024}
BOX = re.compile(r'\[(-?\d+,\s*-?\d+,\s*-?\d+,\s*-?\d+)\]')
REPORT = {
    "schema": "crispembed.uocr2-q8-validation-v1",
    "commit": COMMIT, "device": DEVICE, "policy": POLICY,
    "scope": {"real_pages": REAL_IDS, "heldout_pages": HELDOUT_IDS,
              "runtime": "current default; F32 vision (no VISION_F32 override); fast decoder; tiled",
              "publication": False, "default_or_alias_change": False},
    "models": {}, "pages": [], "runs": [],
}


def save(phase):
    REPORT["phase"] = phase
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(REPORT, indent=2, ensure_ascii=False) + "\n")
    print("==", phase, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def run_measured(cmd, env, log_path, timeout=7200):
    t0 = time.monotonic()
    with open(str(log_path) + ".out", "w") as fo, open(str(log_path) + ".err", "w") as fe:
        p = subprocess.Popen(cmd, env=env, stdout=fo, stderr=fe)
        deadline = t0 + timeout
        rc, ru = -9, type("R", (), {"ru_maxrss": 0})()
        while True:
            pid, status, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                rc, ru = os.waitstatus_to_exitcode(status), usage
                break
            if time.monotonic() > deadline:
                p.kill()
                _, status, usage = os.wait4(p.pid, 0)
                rc, ru = -9, usage
                break
            time.sleep(0.5)
        p.returncode = rc
    wall = time.monotonic() - t0
    out = Path(str(log_path) + ".out").read_text(errors="replace")
    err = Path(str(log_path) + ".err").read_text(errors="replace")
    return rc, out, err, round(wall, 2), round(ru.ru_maxrss / 1024.0, 1)


def fetch(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "CrispEmbed-OCR-eval/1.0"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def admit_image(page):
    image = page["image"]
    data = b""
    if "hf_parquet" in image:
        import pyarrow.parquet as pq
        hp = image["hf_parquet"]
        parquet = SCRATCH / "cord.parquet"
        if not parquet.exists():
            parquet.write_bytes(fetch(hp["url"], timeout=600))
        ph = sha256_file(parquet)
        if ph != hp["sha256"]:
            raise RuntimeError(f"parquet sha mismatch {ph} != {hp['sha256']}")
        table = pq.read_table(parquet, columns=["image"]).slice(int(hp["row"]), 1)
        data = table.to_pylist()[0]["image"]["bytes"]
    else:
        last = None
        for attempt in range(4):
            for url in [image["url"]] + image.get("fallback_urls", []):
                try:
                    candidate = fetch(url)
                except Exception as exc:
                    last = repr(exc)[:200]
                    continue
                if hashlib.sha256(candidate).hexdigest() == image["sha256"]:
                    data = candidate
                    break
            if data:
                break
            time.sleep(5 * (attempt + 1))
        if not data:
            raise RuntimeError(f"image fetch failed/mismatched: {last}")
    actual = hashlib.sha256(data).hexdigest()
    if actual != image["sha256"] or len(data) != image["bytes"]:
        raise RuntimeError(f"admitted image differs: sha={actual} bytes={len(data)} expected={image['sha256']}/{image['bytes']}")
    path = OUT / "input-images" / f"{page['id']}.img"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path, {"sha256": actual, "bytes": len(data)}


def load_score():
    sys.path.insert(0, str(ROOT / "tools/kaggle/ocr-real-scans"))
    import score
    return score


def strip_boxes(text):
    return BOX.sub("[]", text or "")


def box_numbers(text):
    return [[int(x.strip()) for x in m.split(",")] for m in BOX.findall(text or "")]


def max_box_delta(a, b):
    ba, bb = box_numbers(a), box_numbers(b)
    if len(ba) != len(bb) or any(len(x) != len(y) for x, y in zip(ba, bb)):
        return None
    return max((abs(x - y) for p, q in zip(ba, bb) for x, y in zip(p, q)), default=0)


def first_diff(a, b):
    if a is None or b is None:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def agreement(a, b):
    fd = first_diff(a, b)
    return {"ids_exact": a == b, "first_difference": fd,
            "prefix_agreement": round((fd if fd is not None else len(a)) / max(1, len(b)), 4),
            "left_n": len(a), "right_n": len(b)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    REPORT["resources_start"] = {
        "cpu_count": os.cpu_count(),
        "mem_total_kib": int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                                  if l.startswith("MemTotal:"))),
        "disk_free_bytes": shutil.disk_usage(SCRATCH).free,
    }
    try:
        REPORT["cpu_model"] = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                   if l.startswith("model name"))
    except Exception:
        REPORT["cpu_model"] = None
    score_mod = load_score()
    cli = next(p for p in BUILD.rglob("crispembed") if p.is_file() and os.access(p, os.X_OK))
    quant = next(p for p in BUILD.rglob("crispembed-quantize") if p.is_file() and os.access(p, os.X_OK))
    REPORT["models"]["cli"] = {"path": str(cli), "sha256": sha256_file(cli)}
    REPORT["models"]["quantizer"] = {"path": str(quant), "sha256": sha256_file(quant)}
    save("setup")

    # Published F16 source.
    f16 = SCRATCH / "unlimited-ocr-2-f16.gguf"
    if not f16.exists() or f16.stat().st_size != F16_BYTES or sha256_file(f16) != F16_SHA:
        f16.unlink(missing_ok=True)
        with f16.open("wb") as stream:
            req = urllib.request.Request(F16_URL, headers={"User-Agent": "CrispEmbed-OCR-eval/1.0"})
            with urllib.request.urlopen(req, timeout=1800) as response:
                while True:
                    part = response.read(16 << 20)
                    if not part:
                        break
                    stream.write(part)
    f16_hash = sha256_file(f16)
    REPORT["models"]["f16"] = {"url": F16_URL, "bytes": f16.stat().st_size, "sha256": f16_hash,
                               "sha256_ok": f16_hash == F16_SHA and f16.stat().st_size == F16_BYTES}
    save("download f16")
    if not REPORT["models"]["f16"]["sha256_ok"]:
        return 2

    # Quantize selected Q8 policy from the published F16 source.
    q8 = SCRATCH / f"uocr2-{POLICY}.gguf"
    env_q = dict(os.environ, CRISPEMBED_QUANTIZE_UNLIMITED_OCR2_POLICY=POLICY)
    t0 = time.monotonic()
    rc, qout, qerr, qwall, qrss = run_measured([str(quant), str(f16), str(q8), "q8_0"], env_q,
                                               SCRATCH / "quantize-policy", timeout=3600)
    REPORT["quantize"] = {"returncode": rc, "wall_seconds": qwall, "peak_rss_mb": qrss,
                          "stderr_tail": qerr[-1200:], "stdout_tail": qout[-500:]}
    if rc == 0 and q8.exists():
        census_path = SCRATCH / "policy-census.json"
        subprocess.run([sys.executable, "tools/unlimited_ocr2_q4k.py", "census", str(q8), str(census_path), str(f16)],
                       check=True, capture_output=True, text=True)
        census = json.loads(census_path.read_text())
        REPORT["models"]["q8_policy"] = {
            "policy": POLICY, "bytes": q8.stat().st_size, "sha256": sha256_file(q8),
            "census": census, "expected_bytes": Q8_BYTES,
            "bytes_match_v5": q8.stat().st_size == Q8_BYTES,
            "type_counts_match_v5": census.get("type_counts") == {"Q8_0": 146, "F16": 593},
            "protected_ok": census.get("protected_ok"),
        }
    else:
        REPORT["models"]["q8_policy"] = {"policy": POLICY, "returncode": rc}
    save("quantize q8 policy")
    if rc != 0 or not q8.exists():
        return 2
    models = {"f16": f16, "q8_policy": q8}

    # Prepare pinned real pages.
    manifest = json.loads((ROOT / "docs/ocr-real-scans-v2.json").read_text())
    real_by_id = {p["id"]: p for p in manifest["pages"]}
    ref = json.loads((ROOT / "tests/results/ocr-real-scans/ref-uocr2.json").read_text())
    ref_runs = {r["page"]: r for r in ref["runs"]}
    native_default = json.loads((ROOT / "tests/results/ocr-real-scans/native-uocr2-default.json").read_text())
    default_runs = {r["page"]: r for r in native_default["runs"]}
    cases = []
    for pid in REAL_IDS:
        page = real_by_id[pid]
        try:
            path, pin = admit_image(page)
            cases.append({"id": pid, "kind": "real", "path": path, "max_tokens": page["max_tokens"],
                          "ground_truth": page["ground_truth"], "admission": pin,
                          "reference_ids": ref_runs[pid]["ids"], "reference_text": ref_runs[pid]["text"],
                          "reference_sha256": None,
                          "native_default_ids": default_runs.get(pid, {}).get("ids")})
            REPORT.setdefault("image_admission", []).append({"id": pid, "ok": True, **pin})
        except Exception as exc:
            REPORT.setdefault("image_admission", []).append({"id": pid, "ok": False, "error": repr(exc)[:300]})
            print("PAGE ADMISSION FAILED", pid, exc, flush=True)
    save("admit real pages")

    # Render frozen held-out synthetic pages (license-clean fixture).
    pages_dir = SCRATCH / "trial-pages"
    subprocess.run([sys.executable, "tools/unlimited_ocr2_q4k.py", "render", str(pages_dir)],
                   check=True, capture_output=True, text=True)
    trial = json.loads((ROOT / "tests/results/unlimited-ocr2/trial.json").read_text())
    pages_meta = {p["id"]: p for p in trial["pages"]}
    for pid in HELDOUT_IDS:
        meta = pages_meta[pid]
        path = pages_dir / f"{pid}.png"
        h = sha256_file(path)
        if h != meta["sha256"]:
            raise RuntimeError(f"held-out rendered page hash differs: {pid} {h} != {meta['sha256']}")
        cases.append({"id": pid, "kind": "heldout", "path": path, "max_tokens": HELDOUT_MAX[pid],
                      "ground_truth": meta["ground_truth"], "admission": {"sha256": h, "bytes": path.stat().st_size},
                      "reference_ids": None, "reference_text": None, "pin_matches_trial": True})
    save("render heldout pages")
    REPORT["pages"] = [{k: v for k, v in c.items() if k not in ("path",)} for c in cases]

    # Run both models on all pages on the same host/device with the current default runtime.
    backend = {"cpu": "cpu", "cuda": "cuda", "vulkan": "vulkan"}.get(DEVICE, DEVICE)
    env_base = {k: v for k, v in os.environ.items()
                if k not in ("CRISPEMBED_UNLIMITED_OCR2_VISION_F32", "CUDA_VISIBLE_DEVICES",
                             "CRISPEMBED_GPU_BACKEND")}
    env_base.update(CRISPEMBED_UNLIMITED_OCR2="1", CRISPEMBED_UNLIMITED_OCR2_FAST="1",
                    CRISPEMBED_UNLIMITED_OCR2_TILES="1", UOCR_DBG="1",
                    OMP_NUM_THREADS=str(os.cpu_count() or 4))
    run_dir = OUT / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for case in cases:
        for arm, model_path in models.items():
            label = f"{arm}__{case['id']}"
            cmd = [str(cli), "-m", str(model_path), "--ocr", str(case["path"]),
                   "--ocr-max-tokens", str(case["max_tokens"]), "-t", str(os.cpu_count() or 4),
                   "--gpu-backend", backend]
            rc, out, err, wall, rss = run_measured(cmd, env_base, run_dir / label, timeout=7200)
            m = re.search(r"gen_ids \(\d+\):([^\n]*)", err)
            ids = [int(x) for x in m.group(1).split()] if m else None
            text = out.strip()
            row = {
                "page": case["id"], "kind": case["kind"], "arm": arm, "device": DEVICE,
                "exit": rc, "wall_seconds": wall, "peak_rss_mb": rss,
                "max_tokens": case["max_tokens"], "n_ids": len(ids) if ids is not None else None,
                "cap_hit": bool(ids) and len(ids) >= case["max_tokens"],
                "ids": ids, "text": text,
                "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest() if ids is not None else None,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "stderr_tail": err[-1200:] if rc != 0 or ids is None else err[-300:],
                "runtime": {"vision_f32": "default", "fast": True, "tiled": True},
            }
            if rc == 0 and text:
                row["score"] = score_mod.score(text, case["ground_truth"])
            if case["kind"] == "real" and case["reference_ids"] is not None and ids is not None:
                row["vs_original"] = agreement(ids, case["reference_ids"])
                if case["reference_text"] is not None:
                    row["vs_original"]["raw_text_exact"] = text == case["reference_text"]
                    row["vs_original"]["normalized_text_equal"] = (
                        score_mod.norm(text) == score_mod.norm(case["reference_text"]))
            if case.get("native_default_ids") is not None and ids is not None:
                row["vs_committed_native_default"] = agreement(ids, case["native_default_ids"])
            rows[(case["id"], arm)] = row
            REPORT["runs"].append(row)
            save(f"run {label}")

    # Pair summaries.
    for case in cases:
        pid = case["id"]
        f = rows.get((pid, "f16"))
        q = rows.get((pid, "q8_policy"))
        if not f or not q or f.get("ids") is None or q.get("ids") is None:
            continue
        q["vs_f16"] = agreement(q["ids"], f["ids"])
        q["vs_f16"]["raw_text_exact"] = q["text"] == f["text"]
        q["vs_f16"]["normalized_text_equal"] = score_mod.norm(q["text"]) == score_mod.norm(f["text"])
        q["vs_f16"]["box_stripped_equal"] = strip_boxes(q["text"]) == strip_boxes(f["text"])
        q["vs_f16"]["max_box_delta"] = max_box_delta(q["text"], f["text"])
    save("paired")

    real = [r for r in REPORT["runs"] if r["kind"] == "real" and r["exit"] == 0 and r.get("score")]
    held = [r for r in REPORT["runs"] if r["kind"] == "heldout" and r["exit"] == 0 and r.get("score")]
    Q8 = [r for r in REPORT["runs"] if r["arm"] == "q8_policy"]
    F = [r for r in REPORT["runs"] if r["arm"] == "f16"]

    def mean(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return round(sum(values) / len(values), 4) if values else None

    REPORT["summary"] = {
        "cases": len(cases), "runs_completed": sum(1 for r in REPORT["runs"] if r["exit"] == 0),
        "real_pages_admitted": sum(1 for c in cases if c["kind"] == "real"),
        "heldout_pages": sum(1 for c in cases if c["kind"] == "heldout"),
        "q8_real_cer_mean": mean([r["score"]["cer"] for r in real if r["arm"] == "q8_policy"]),
        "f16_real_cer_mean": mean([r["score"]["cer"] for r in real if r["arm"] == "f16"]),
        "q8_real_wer_mean": mean([r["score"]["wer"] for r in real if r["arm"] == "q8_policy"]),
        "f16_real_wer_mean": mean([r["score"]["wer"] for r in real if r["arm"] == "f16"]),
        "q8_heldout_cer_mean": mean([r["score"]["cer"] for r in held if r["arm"] == "q8_policy"]),
        "f16_heldout_cer_mean": mean([r["score"]["cer"] for r in held if r["arm"] == "f16"]),
        "q8_heldout_wer_mean": mean([r["score"]["wer"] for r in held if r["arm"] == "q8_policy"]),
        "f16_heldout_wer_mean": mean([r["score"]["wer"] for r in held if r["arm"] == "f16"]),
        "q8_vs_f16_ids_exact": sum(1 for r in Q8 if r.get("vs_f16", {}).get("ids_exact")),
        "q8_vs_f16_normalized_text_equal": sum(1 for r in Q8 if r.get("vs_f16", {}).get("normalized_text_equal")),
        "q8_vs_f16_box_stripped_equal": sum(1 for r in Q8 if r.get("vs_f16", {}).get("box_stripped_equal")),
        "q8_vs_original_ids_exact_real": sum(1 for r in Q8 if r["kind"] == "real" and r.get("vs_original", {}).get("ids_exact")),
        "f16_vs_original_ids_exact_real": sum(1 for r in F if r["kind"] == "real" and r.get("vs_original", {}).get("ids_exact")),
        "q8_real_wall_seconds_sum": round(sum(r["wall_seconds"] for r in real if r["arm"] == "q8_policy"), 1),
        "f16_real_wall_seconds_sum": round(sum(r["wall_seconds"] for r in real if r["arm"] == "f16"), 1),
        "q8_peak_rss_mb_max": max([r["peak_rss_mb"] for r in Q8] or [None]),
        "f16_peak_rss_mb_max": max([r["peak_rss_mb"] for r in F] or [None]),
        "q4_current_runtime_negative": {
            "source_receipts": ["tests/results/unlimited-ocr2/q4k-sweep/kaggle-cpu-v5",
                                "tests/results/unlimited-ocr2/q4k-sweep/kaggle-cuda-v5"],
            "q4kns_cpu": 0.9320, "q4kns_cuda": 0.9291,
            "q4kns_vall16_cpu": 0.9223, "q4kns_vall16_cuda": 0.9467,
            "note": "no current-runtime Q4_K candidate cleared 0.94 on both CPU and CUDA; published Q4_K_MIX is below the current-runtime bar"
        },
    }
    save("done")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        REPORT["error"] = f"{type(error).__name__}: {error}"
        try:
            save("failed")
        finally:
            raise
