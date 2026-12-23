"""Private CPU preparation fallback for the same allowlisted precision workflow. No upload credentials."""
import os
from pathlib import Path
import subprocess as sp
import sys
import shutil
import tempfile

REV = "617f168734f229b87c47a760e1e23086d5d0d96e"
MODEL = "granite"


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="180", GITHUB_SHA=REV)
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        sp.check_call(["git", "init", "-q"])
        sp.check_call(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
        sp.check_call(["git", "checkout", "-q", "FETCH_HEAD"])
        sys.path[:0] = [work, str(Path(work) / "tools/ci-heavy")]
        import kaggle_harness as h
        h.init_progress()
        with h.build_heartbeat("prepare"):
            sp.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==0.36.0",
                           "gguf==0.17.1", "numpy==2.2.6"])
            if MODEL == "granite":
                sp.check_call(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
                h.install_build_toolchain()
                sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                               "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
                sp.check_call(["cmake", "--build", "build", "--parallel", "3", "--target", "crispembed-quantize"])
        with h.build_heartbeat("convert"):
            import ocr_precision_publish as publisher
            publisher.WORK = Path(work)
            publisher.prepare(MODEL)
            for path in (Path(work) / "files").iterdir():
                shutil.move(path, Path("/kaggle/working") / path.name)


if __name__ == "__main__":
    main()
