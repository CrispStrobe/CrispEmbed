"""One CUDA worker, one page, three KV types on the same Q4_K model."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from huggingface_hub import HfApi, hf_hub_download


# The launcher replaces this value with the candidate commit before submission.
SOURCE = "__CRISPEMBED_SOURCE__"
ROOT = Path("/kaggle/temp/vlm-kv-audit")
OUT = Path("/kaggle/working/kv")


def phase(name, command, timeout):
    with (OUT / f"{name}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)


def main():
    if not re.fullmatch(r"[a-f0-9]{40}", SOURCE):
        raise ValueError("Set the exact CrispEmbed source commit before submitting")
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    repo, build = ROOT / "repo", ROOT / "build"
    device = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        text=True, timeout=15,
    ).strip()
    arch = device.split(",")[1].strip().replace(".", "")
    phase("clone", ["git", "clone", "--filter=blob:none", "--no-checkout",
                    "https://github.com/CrispStrobe/CrispEmbed.git", str(repo)], 180)
    phase("checkout", ["git", "-C", str(repo), "checkout", "--detach", SOURCE], 120)
    phase("ggml", ["git", "-C", str(repo), "submodule", "update", "--init", "--depth", "1", "ggml"], 180)
    phase("configure", ["cmake", "-S", str(repo), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                        "-DGGML_NATIVE=OFF", "-DGGML_CUDA=ON", "-DGGML_VULKAN=OFF",
                        f"-DCMAKE_CUDA_ARCHITECTURES={arch}"], 180)
    phase("build", ["cmake", "--build", str(build), "--parallel", "2", "--target", "crispembed-cli"], 3000)
    pages = list(Path("/kaggle/input").rglob("table.png"))
    if len(pages) != 1:
        raise RuntimeError(f"Expected a single table.png, found {len(pages)}")
    page = pages[0]
    model_repo = "cstr/qwen3-vl-2b-crispembed-gguf"
    revision = HfApi().model_info(model_repo).sha
    model = hf_hub_download(model_repo, "qwen3-vl-2b-q4_k.gguf", revision=revision, local_dir=ROOT / "model")
    report = dict(source=SOURCE, device=device, model_revision=revision,
                  page_sha256=hashlib.sha256(page.read_bytes()).hexdigest(), arms=[])

    for dtype in ("f16", "q8_0", "q4_0"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CRISPEMBED_QWEN2VL_BENCH="1", CRISPEMBED_VLM_MEM_REPORT="1",
                   CRISPEMBED_KV_QUANT_QWEN2VL=dtype, CRISPEMBED_QWEN2VL_MAX_PIXELS="400000")
        started = time.monotonic()
        with (OUT / f"{dtype}-memory.csv").open("w") as samples:
            monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits", "-lms", "250"], stdout=samples)
            try:
                result = subprocess.run([str(build / "crispembed"), "-m", model, "--gpu-backend", "cuda", "--ocr",
                                         str(page), "--ocr-max-tokens", "1024", "-t", "4"],
                                        env=env, capture_output=True, text=True, timeout=600)
                (OUT / f"{dtype}.txt").write_text(result.stdout)
                (OUT / f"{dtype}.stderr").write_text(result.stderr)
                decode = re.search(r"decode_total: (\d+)ms \((\d+) steps\)", result.stderr)
                prefill = re.search(r"\[qwen2vl-bench\] prefill: (\d+)ms", result.stderr)
                case = dict(dtype=dtype, rc=result.returncode, elapsed_s=round(time.monotonic() - started, 2),
                            prefill_ms=int(prefill[1]) if prefill else None,
                            decode_ms=int(decode[1]) if decode else None, steps=int(decode[2]) if decode else None,
                            cuda_cache=bool(re.search(r"backend KV cache:.* on CUDA", result.stderr, re.I)))
            except subprocess.TimeoutExpired:
                case = dict(dtype=dtype, timeout=True)
            finally:
                monitor.terminate()
                try:
                    monitor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
        usage = (OUT / f"{dtype}-memory.csv").read_text().splitlines()
        case["peak_mib"] = max((int(value) for value in usage if value.strip().isdigit()), default=None)
        report["arms"].append(case)
        (OUT / "result.json").write_text(json.dumps(report, indent=2))
        print(case, flush=True)

    if not all(case.get("rc") == 0 and case.get("steps") and case.get("cuda_cache") for case in report["arms"]):
        raise SystemExit("One or more CUDA comparisons failed")


if __name__ == "__main__":
    main()
