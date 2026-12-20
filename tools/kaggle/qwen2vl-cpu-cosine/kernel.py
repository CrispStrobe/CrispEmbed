"""Kaggle portable-CPU kernel: MinerU2.5-Pro-2604 Q4_K recipe screen.

Clones CrispEmbed at @COMMIT@ (rendered by stage.py), installs the converter
dependencies, and runs tools/ci-heavy/qwen2vl_cpu_cosine.sh on DEVICE=cpu for
the candidate recipes in tools/qwen2vl_quant_recipes.json, comparing each free
decoded output and teacher-forced final logits against the committed reference.
Outputs: /kaggle/working/mineru-q4/.
"""
import os
import subprocess
import sys

COMMIT = "@COMMIT@"
REPO_DIR = "/kaggle/temp/ce"
RUNS = [("mineru", "r4,v8_r4,v6_r4,v8_dec4e4,v6_dec4e4")]


def sh(*command, **kwargs):
    print("+", *command, flush=True)
    return subprocess.run(list(command), **kwargs)


def main():
    sh("git", "clone", "-q", "--filter=blob:none", "https://github.com/CrispStrobe/CrispEmbed.git", REPO_DIR,
       check=True)
    os.chdir(REPO_DIR)
    sh("git", "checkout", "-q", COMMIT, check=True)
    sh("git", "submodule", "update", "-q", "--init", "--depth", "1", "ggml", check=True)
    sh(sys.executable, "-m", "pip", "install", "-q", "numpy==2.2.6", "safetensors==0.6.2",
       "huggingface_hub==0.36.0", "gguf==0.17.1", "pillow==11.3.0", check=True)
    status = 0
    for model, variants in RUNS:
        out = f"/kaggle/working/{model}-q4"
        scratch = f"/kaggle/temp/{model}-q4"
        os.makedirs(out, exist_ok=True)
        os.makedirs(scratch, exist_ok=True)
        env = dict(os.environ, DEVICE="cpu", HEAVY_OUT=out, HEAVY_SCRATCH=scratch,
                   CRISPEMBED_BUILD_MODE="portable", HF_HOME=f"{scratch}/hf",
                   CMAKE_EXTRA="-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF",
                   HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        done = sh("bash", "tools/ci-heavy/qwen2vl_cpu_cosine.sh", model, variants, env=env)
        status = status or done.returncode
        sh("rm", "-rf", scratch)
    return status


if __name__ == "__main__":
    sys.exit(main())
