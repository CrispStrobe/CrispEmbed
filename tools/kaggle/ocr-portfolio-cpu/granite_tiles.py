"""CPU-only processor comparison. No model weights required."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys

REV = "d10d930ffe1f450f53a231050d1af0ca4e38e883"
ROOT = Path("/tmp/grid")
OUT = Path("/kaggle/working/tiles.json")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      USE_TF="0", USE_FLAX="0", OMP_NUM_THREADS="4", HF_HOME="/tmp/hf")
    sp.check_call(["git", "init", "-q", ROOT])
    os.chdir(ROOT)
    sp.check_call(["git", "fetch", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", REV])
    sp.check_call(["git", "checkout", "-q", "FETCH_HEAD"])
    sys.path.insert(0, str(ROOT))
    import kaggle_harness as h
    h.init_progress()
    with h.build_heartbeat("prepare"):
        sp.check_call(["git", "submodule", "update", "--init", "--depth=1", "ggml"])
        sp.check_call(["g++", "-std=c++17", "-O2", "-Isrc", "-Iggml/include", "-ffunction-sections",
                       "-fdata-sections", "-Wl,--gc-sections", "tests/test_granite_anyres.cpp",
                       "src/image_preprocess.cpp", "-o", "tiles"])
        sp.check_call(["./tiles"])
        sp.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub==0.36.0",
                       "transformers==4.57.6"])
    with h.build_heartbeat("tiles"):
        from PIL import Image
        import numpy as np
        import torch
        import torchvision
        import transformers
        revision = "bf66a8244401a8e26d2ff429aa82df8550a289e5"
        processor = transformers.AutoProcessor.from_pretrained(
            "ibm-granite/granite-vision-3.3-2b", revision=revision, use_fast=True)
        assert transformers.__version__ == "4.57.6"
        prompt = processor.apply_chat_template([{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": "Convert this image to text."}]}], tokenize=False, add_generation_prompt=True)
        report = dict(commit=REV, source=revision, processor=type(processor.image_processor).__name__,
                      torch=torch.__version__, torchvision=torchvision.__version__,
                      transformers=transformers.__version__, pages={})
        pages = json.loads(Path("tests/results/vlm-runtime-panel-20261220.json").read_bytes())["pages"]
        pages["fox.png"] = "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"
        for page, sha in pages.items():
            path = Path("tests/regression/images/fox.png") if page == "fox.png" else next(Path("/kaggle/input").rglob(page))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            image = Image.open(path).convert("RGB")
            Path("input.rgb").write_bytes(struct.pack("<ii", *image.size) + image.tobytes())
            gold = processor(images=[image], text=prompt, return_tensors="pt").pixel_values[0].numpy()
            row = report["pages"][page] = dict(sha256=sha, tiles=len(gold), elements=gold.size,
                                              tensor_sha256=hashlib.sha256(gold.tobytes()).hexdigest())
            for mode in ("pillow", "torch"):
                sp.check_call(["./tiles", "--" + mode, "input.rgb", "tiles.bin"])
                raw = Path("tiles.bin").read_bytes()
                diff = np.abs(np.frombuffer(raw, dtype=np.float32).reshape(gold.shape) - gold)
                row[mode] = dict(different=int(np.count_nonzero(diff)), max_abs=float(diff.max()),
                                 tensor_sha256=hashlib.sha256(raw).hexdigest())
            print(page, row["torch"], flush=True)
            OUT.write_text(json.dumps(report, indent=1) + "\n")
    assert all(r["torch"]["tensor_sha256"] == r["tensor_sha256"] for r in report["pages"].values())


if __name__ == "__main__":
    main()
