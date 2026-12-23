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
JPEG_PANEL = False
FALLBACK = PAGE == "fox.png"
if TORCH_RESIZE:
    assert not PIXELS and PAGE == "real_de-degraded-freiligrath-46.jpg"
    REV = "cd1e91b089d7486d1e84b7319d46a8fbc4ab0c99"
if PIXELS:
    assert PAGE == "real_de-degraded-freiligrath-46.jpg"
    REV = "dc673752d1bde7064c96598c631ec2ec7dc8972b"
if FALLBACK:
    REV = "52d4a9c057a527bcf5b3d7d8767fa819b4e8162a"
if JPEG_PANEL:
    assert not (PIXELS or TORCH_RESIZE) and PAGE == "real_de-degraded-freiligrath-46.jpg"
    REV = "90052fda6364876948d74849947f3a2119ffc7ad"
ROOT = Path("/tmp/granite")
OUT = Path("/kaggle/working")
WORK = Path("/tmp/bake")


def jpeg_panel(page, model, f16):
    import ctypes as c
    import struct
    sys.path.insert(0, str(ROOT / "tools/kaggle/ocr-portfolio-cpu"))
    from granite_decode import decode, digest
    receipt = json.loads(Path("tests/results/ocr-portfolio/granite-decode.json").read_bytes())
    header = Path("ggml/examples/stb_image.h")
    assert digest(header.read_bytes()) == receipt["stb_sha256"]
    sp.check_call(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-DSTB_IMAGE_IMPLEMENTATION",
                   "-x", "c++", header, "-o", WORK / "stb.so"])
    lib = c.CDLL(str(WORK / "stb.so"))
    lib.stbi_load.restype = c.c_void_p
    lib.stbi_load.argtypes = [c.c_char_p] + [c.POINTER(c.c_int)] * 3 + [c.c_int]
    lib.stbi_image_free.argtypes = [c.c_void_p]
    lib.stbi_image_free.restype = None
    data = (WORK / "fox.rgb").read_bytes()
    native = decode(lib, page, struct.unpack("<ii", data[:8]))
    for decoder, rgb in (("stb", native), ("pil", data[8:])):
        assert digest(rgb) == receipt["pages"][PAGE][decoder + "_sha256"]
        (WORK / "page.rgb").write_bytes(data[:8] + rgb)
        for resize in ("torch", "pillow"):
            folder = OUT / (decoder + "-" + resize)
            folder.mkdir()
            env = dict(os.environ, CRISPEMBED_GRANITE_TORCH_RESIZE=str(int(resize == "torch")))
            result = sp.run(["build/test-granite-vision-diff", model, WORK / "granite-anyres.gguf",
                             WORK / "page.rgb", "--page"], capture_output=True, text=True, timeout=2200, env=env)
            (folder / "native.txt").write_text(result.stdout + "\n" + result.stderr)
            print(folder.name, result.returncode, result.stdout[-200:], flush=True)
            assert result.returncode in (0, 1) and "generated " in result.stdout
            (folder / "source.json").write_bytes((OUT / "source.json").read_bytes())
            (folder / "status.json").write_text(json.dumps(dict(rc=result.returncode, f16=f16, decoder=decoder,
                                                                resize=resize, rgb_sha256=digest(rgb))))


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
        if JPEG_PANEL:
            return jpeg_panel(page, model, info["source_sha256"])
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
