"""Kaggle kernel: OXR-1.0 exact candidate final-logit scoring on @DEVICE@.

Clones CrispEmbed at @COMMIT@, builds the native OXR targets for @DEVICE@,
creates a pinned Python 3.12 reference venv with uv, and runs
tools/kaggle/oxr-final-logits/run.py. The original F32 Python model is captured
on CPU; native candidate logits are compared position by position.
"""
import os
import subprocess
import sys

COMMIT = "@COMMIT@"
DEVICE = "@DEVICE@"
REPO_DIR = "/kaggle/temp/ce"
BUILD = "/kaggle/temp/build"
VENV = "/kaggle/temp/oxr-ref-venv"


def sh(*command, **kwargs):
    print("+", *command, flush=True)
    subprocess.run(list(command), check=True, **kwargs)


def main():
    gpu = ""
    arch = None
    if DEVICE == "cuda":
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        print("GPU:", gpu or "none", flush=True)
        if not gpu:
            raise SystemExit("NO_GPU: this lane measures the CUDA backend")
        arch = gpu.splitlines()[0].split(",")[1].strip().replace(".", "")
    sh("git", "clone", "-q", "--filter=blob:none", "https://github.com/CrispStrobe/CrispEmbed.git", REPO_DIR)
    os.chdir(REPO_DIR)
    sh("git", "checkout", "-q", COMMIT)
    sh("git", "submodule", "update", "-q", "--init", "--depth", "1", "ggml")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"checked out {head}, expected {COMMIT}")

    try:  # ce-ccache-bootstrap: CrispEmbed harness from the pinned clone warms + auto-refreshes the seed
        import glob as _ccg, importlib.util as _ccu, os as _cco
        for _cch in ["kaggle_harness.py"] + [_p for _g in ("/kaggle/working/*/", "/kaggle/temp/*/", "/tmp/*/", "/kaggle/working/*/*/", "/kaggle/temp/*/*/", "/tmp/*/*/") for _p in sorted(_ccg.glob(_g + "kaggle_harness.py"))]:
            if _cco.path.isfile(_cco.path.join(_cco.path.dirname(_cco.path.abspath(_cch)), "CMakeLists.txt")) and _cco.path.isfile(_cch):
                _ccs = _ccu.spec_from_file_location("ce_kaggle_harness", _cch)
                _ccm = _ccu.module_from_spec(_ccs)
                _ccs.loader.exec_module(_ccm)
                _ccm.ensure_build_cache()
                break
    except Exception as _cce:
        print("ce-ccache: bootstrap skipped:", _cce, flush=True)

    os.environ["UV_CACHE_DIR"] = "/kaggle/temp/uv-cache"
    sh("uv", "venv", "--python", "/usr/bin/python3.12", VENV)
    py = os.path.join(VENV, "bin", "python")
    sh("uv", "pip", "install", "--python", py, "torch==2.11.0", "torchvision==0.26.0",
       "--index-url", "https://download.pytorch.org/whl/cpu")
    sh("uv", "pip", "install", "--python", py, "-r", "tools/oxr-conversion-requirements.txt")
    sh("uv", "pip", "install", "--python", py, "transformers==5.13.1", "tokenizers==0.22.2",
       "safetensors==0.8.0", "Pillow==12.3.0", "Jinja2==3.1.6")

    if DEVICE == "cuda":
        cmake = ["cmake", "-S", ".", "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release", "-DCRISPEMBED_NATIVE=OFF",
                 "-DGGML_NATIVE=OFF", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
    else:
        cmake = ["cmake", "-S", ".", "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release", "-DCRISPEMBED_NATIVE=OFF",
                 "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF"]
    sh(*cmake)
    sh("cmake", "--build", BUILD, "--parallel", "4", "--target", "test-oxr-logits-dump", "test-oxr-run",
       "crispembed-quantize")
    env = dict(os.environ, OXR_COMMIT=COMMIT, OXR_FINAL_DEVICE=DEVICE, OXR_GPU=gpu,
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", CRISPEMBED_BUILD_MODE="portable")
    finished = subprocess.run([py, "tools/kaggle/oxr-final-logits/run.py", BUILD], env=env)
    return finished.returncode


if __name__ == "__main__":
    sys.exit(main())
