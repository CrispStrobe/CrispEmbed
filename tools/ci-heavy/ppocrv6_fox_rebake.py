"""Bake fox from pinned PaddleX detectors and the Torch recognizer mirror."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import traceback
from huggingface_hub import hf_hub_download

OUT = Path(os.environ["HEAVY_OUT"])
WORK = Path(os.environ["HEAVY_SCRATCH"])
FOX = "tests/regression/images/fox.png"
PADDLEX = "3ea596013bb90ae001ee4aa706814559a3432e3e"
PINS = {
    "tiny": ("07595f982703daf0d4e120a12a01da8073542f3a", "6f2d2d51b4b4226d7a2329a02f416f4994106f3a"),
    "small": ("eae2ee920a39fb3087637d3dbb58df1896ec1f24", "fe049fb103f57443fe8840c54ed06b702f3c1de5"),
    "medium": ("4236c2b61741a259c091fd879dcc4edc339e916c", "024cad6a831de75c2c3c26e711ba8c4a82ccd24b"),
}
TREE = WORK / "PaddleX"


def replay(size, role, pin):
    stem = f"PP-OCRv6_{size}_{role}"
    model = WORK / stem
    for file in ("config.json", "model.safetensors"):
        hf_hub_download("PaddlePaddle/" + stem + "_safetensors", file, revision=pin, local_dir=model)
    ref = OUT / f"{stem}.gguf"
    det = role == "det"
    cmd = ["tools/dump_ppocrv6_detector_reference.py", "--paddlex-root", TREE] if det else [
        "tools/dump_ppocrv6_reference.py"]
    clean = dict(PATH=os.environ["PATH"], HOME=str(WORK), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                 PPOCRV6_TRACE="1")
    sp.check_call([sys.executable, *cmd, "--model-dir", model, "--image", FOX, "--output", ref], env=clean)
    registry = json.loads(Path("tests/results/ocr-portfolio/registry.json").read_bytes())["registry"]
    entry = registry[f"ppocrv6-{size}-{role}"]
    for variant in (["f16"] if det else ["f32", "f16", "q8-head"]):
        weights = hf_hub_download(entry["repo"], f"{stem}-{variant}.gguf", revision=entry["revision"])
        if det:
            cli = ["build/test-ppocrv6-det-diff", weights, ref, FOX]
            env = dict(CRISPEMBED_PPOCRV6_DET_GRAPH_COMPARE="1")
        else:
            cli = ["build/test-ppocrv6-rec", weights, FOX]
            env = dict(PPOCRV6_REF=str(ref))
        proc = sp.run(cli, stdout=sp.PIPE, stderr=sp.STDOUT, env={**clean, **env}, timeout=600)
        (OUT / f"{stem}-{variant}.log").write_bytes(proc.stdout)
        yield variant, proc.returncode, b"FAIL" in proc.stdout


if __name__ == "__main__":
    sp.check_call(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                   "-DGGML_NATIVE=OFF", "-DCRISPEMBED_NATIVE=OFF"])
    sp.check_call(["cmake", "--build", "build", "-j4", "--target", "test-ppocrv6-rec", "test-ppocrv6-det-diff"])
    sp.check_call(["git", "init", "-q", TREE])
    sp.check_call(["git", "-C", TREE, "fetch", "--depth=1", "--filter=blob:none",
                   "https://github.com/PaddlePaddle/PaddleX.git", PADDLEX])
    sp.check_call(["git", "-C", TREE, "remote", "add", "origin", "https://github.com/PaddlePaddle/PaddleX.git"])
    sp.check_call(["git", "-C", TREE, "config", "remote.origin.promisor", "true"])
    sp.check_call(["git", "-C", TREE, "checkout", "FETCH_HEAD", "--", "paddlex/inference/models"])
    failed = False
    for tier, pins in PINS.items():
        for kind, pin in zip(("det", "rec"), pins):
            try:
                for q, rc, mismatch in replay(tier, kind, pin):
                    print(tier, kind, q, rc, mismatch, flush=True)
                    failed |= bool(rc or mismatch)
            except Exception:
                traceback.print_exc()
                failed = True
    sys.exit(int(failed))
