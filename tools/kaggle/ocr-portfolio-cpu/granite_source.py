"""Private CPU worker for the two Granite pages with the largest profile gaps."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys

REV = "64eab396dea8adc2ea8646619aec363fedb0e10a"
PAGE = "real_en-form-economic-journal-67.jpg"
PIXELS = False
TORCH_RESIZE = False
FALLBACK = PAGE == "fox.png"
if TORCH_RESIZE:
    assert not PIXELS and PAGE == "real_de-degraded-freiligrath-46.jpg"
    REV = "cd1e91b089d7486d1e84b7319d46a8fbc4ab0c99"
if PIXELS:
    assert PAGE == "real_de-degraded-freiligrath-46.jpg"
    REV = "dc673752d1bde7064c96598c631ec2ec7dc8972b"
if FALLBACK:
    REV = "52d4a9c057a527bcf5b3d7d8767fa819b4e8162a"
ROOT = Path("/tmp/granite")
OUT = Path("/kaggle/working")
WORK = Path("/tmp/bake")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="180", USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="1", HEAVY_OUT=str(WORK), HF_HOME="/tmp/hf")
    os.environ["CRISPEMBED_GRANITE_TORCH_RESIZE"] = "1" if TORCH_RESIZE else "0"
    WORK.mkdir(exist_ok=True)
    sp.check_call(["git", "init", "-q", ROOT])
    os.chdir(ROOT)
    sp.check_call(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    sp.check_call(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    page = Path("tests/regression/images/fox.png") if FALLBACK else next(Path("/kaggle/input").rglob(PAGE))
    sha = hashlib.sha256(page.read_bytes()).hexdigest()
    if FALLBACK:
        assert sha == "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"
    else:
        assert sha == json.loads(Path("tests/results/vlm-runtime-panel-20261220.json").read_bytes())["pages"][PAGE]
    with h.build_heartbeat("source"):
        sp.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf==0.17.1",
                       "huggingface_hub==0.36.0", "transformers==4.57.6"])
        sp.check_call([sys.executable, "-c", """
import sys, json, torch, torchvision, transformers
from pathlib import Path
sys.path.insert(0, "tools/ci-heavy")
import granite_anyres_replay as g
print(torch.__version__, torchvision.__version__, transformers.__version__, flush=True)
assert transformers.__version__ == "4.57.6"
g.bake(sys.argv[1], 48 if Path(sys.argv[1]).name == "fox.png" else 1024)
data=json.loads((g.OUT / "python.json").read_bytes())
data.update(page=Path(sys.argv[1]).name, image_sha256=sys.argv[2], torch=torch.__version__,
            torchvision=torchvision.__version__, transformers=transformers.__version__, commit=sys.argv[3])
Path("/kaggle/working/source.json").write_text(json.dumps(data))
print("source completion",len(data["generated"]), data["taps"],flush=True)
""", str(page), sha, REV])
    with h.build_heartbeat("build"):
        sp.check_call(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        h.install_build_toolchain()
        sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                       "-DCMAKE_CXX_FLAGS=-DGRANITE_REFERENCE_TEST", "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF",
                       "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", *h.cache_and_link_flags()])
        sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-granite-vision-diff"])
    with h.build_heartbeat("native"):
        from huggingface_hub import hf_hub_download
        info = json.loads(Path("tests/results/ocr-portfolio/granite-published.json").read_bytes())
        model = hf_hub_download(info["repository"], "granite-vision-3.3-2b-f16.gguf",
                                revision=info["revision"], token=False)
        with open(model, "rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == info["source_sha256"]
        mode = "--pixels" if PIXELS else "--fallback" if FALLBACK else "--page"
        result = sp.run(["build/test-granite-vision-diff", model, WORK / "granite-anyres.gguf",
                         WORK / "fox.rgb", mode], capture_output=True, text=True, timeout=2200)
        (OUT / "native.txt").write_text(result.stdout + "\n" + result.stderr)
        print(result.returncode, result.stdout[-200:], flush=True)
        assert result.returncode in (0, 1) and "generated " in result.stdout
        (OUT / "status.json").write_text(json.dumps(dict(rc=result.returncode, f16=info["source_sha256"])))
        if FALLBACK:
            assert "cached positions at decode step 4" in result.stderr
            assert result.returncode == 0 and "generated_ids exact=1 " in result.stdout


if __name__ == "__main__":
    main()
