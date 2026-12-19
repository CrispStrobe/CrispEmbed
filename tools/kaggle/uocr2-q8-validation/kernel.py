"""Kaggle kernel: validate selected Unlimited-OCR-2 Q8 policy on real/held-out pages.

Clones CrispEmbed at @COMMIT@, builds crispembed-cli/crispembed-quantize for
@DEVICE@, installs the light evaluation packages, and runs
tools/kaggle/uocr2-q8-validation/run.py. No model publication or default change.
"""
import os
import subprocess
import sys

COMMIT = "@COMMIT@"
DEVICE = "@DEVICE@"
REPO_DIR = "/kaggle/temp/ce"
BUILD = "/kaggle/temp/b"
OUT = f"/kaggle/working/uocr2-q8-validation-{DEVICE}"


def sh(*command, **kwargs):
    print("+", *command, flush=True)
    return subprocess.run(list(command), check=True, **kwargs)


def main():
    gpu = ""
    arch = None
    if DEVICE in ("cuda", "vulkan"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        if not gpu:
            raise SystemExit("NO_GPU: requested GPU device path is unavailable")
        arch = gpu.splitlines()[0].split(",")[1].strip().replace(".", "")
    sh("git", "clone", "-q", "--filter=blob:none", "https://github.com/CrispStrobe/CrispEmbed.git", REPO_DIR)
    os.chdir(REPO_DIR)
    sh("git", "checkout", "-q", COMMIT)
    sh("git", "submodule", "update", "-q", "--init", "--depth", "1", "ggml")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"checked out {head}, expected {COMMIT}")
    sh(sys.executable, "-m", "pip", "install", "-q", "numpy==2.2.6", "gguf==0.17.1", "pillow==11.3.0",
       "matplotlib==3.10.7", "pyarrow==18.1.0", "rapidfuzz==3.9.7")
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
    if DEVICE == "cuda":
        cmake = ["cmake", "-S", ".", "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release", "-DCRISPEMBED_NATIVE=OFF",
                 "-DGGML_NATIVE=OFF", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
    elif DEVICE == "vulkan":
        cmake = ["cmake", "-S", ".", "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release", "-DCRISPEMBED_NATIVE=OFF",
                 "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON"]
    else:
        cmake = ["cmake", "-S", ".", "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release", "-DCRISPEMBED_NATIVE=OFF",
                 "-DGGML_NATIVE=OFF", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF"]
    sh(*cmake)
    sh("cmake", "--build", BUILD, "--parallel", "4", "--target", "crispembed-cli", "crispembed-quantize")
    env = dict(os.environ, UOCR2_VAL_DEVICE=DEVICE, UOCR2_VAL_COMMIT=COMMIT, UOCR2_VAL_BUILD=BUILD,
               UOCR2_VAL_OUT=OUT, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", CRISPEMBED_BUILD_MODE="portable")
    if gpu:
        env["UOCR2_VAL_GPU"] = gpu
    finished = subprocess.run([sys.executable, "tools/kaggle/uocr2-q8-validation/run.py"], env=env)
    return finished.returncode


if __name__ == "__main__":
    sys.exit(main())
