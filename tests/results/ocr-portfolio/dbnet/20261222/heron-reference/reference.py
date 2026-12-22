"""Run with colab run --gpu T4. Emits compact tagged JSON, never uploads weights."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import urllib.request
import zlib

BASE = "ef5d5f86dd8ed7e3008a97a950e105697b8633cd"
MODEL = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
GGML = "78f79429f4ed1a4051ca880b0c01a543f1e7ebff"
ROOT = f"https://raw.githubusercontent.com/CrispStrobe/CrispEmbed/{BASE}/"


def fetch(url, digest):
    req = urllib.request.Request(url, headers={"User-Agent": "CrispEmbed-OCR-research/1.0 (https://github.com/CrispStrobe/CrispEmbed)"})
    with urllib.request.urlopen(req, timeout=18) as stream:
        data = stream.read(20_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("input hash")
    return data


def native_helper():
    header = fetch(f"https://raw.githubusercontent.com/CrispStrobe/ggml/{GGML}/examples/stb_image.h",
                   "38e08c1c5ab8869ae8d605ddaefa85ad3fea24a2964fd63a099c0c0f79c70bcc")
    src = fetch(ROOT + "src/layout_detect.cpp", "2a5b6a96ad2026091a643a5c610a5c4786a25dbb9d65d70eedec0fb7a76b71c3").decode()
    resize = src.split("static std::vector<region> heron_detect_rgb(", 1)[1].split("    // Resize to", 1)[1]
    resize = resize.split("\n", 1)[1].split("    return detect(ctx, pixels.data(),", 1)[0]
    Path("stb_image.h").write_bytes(header)
    Path("resize.cpp").write_text("""
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <vector>
#include <algorithm>
int main() {
    struct Size {int input_w=640, input_h=640;} size;
    auto ctx = &size;
    int img_w, img_h, channels;
    auto raw = stbi_load("page.jpg", &img_w, &img_h, &channels, 3);
    if (!raw) return 1;
""" + resize + """
    return fwrite(pixels.data(), sizeof(float), pixels.size(), stdout) != pixels.size();
}
""")
    sp.run(["g++", "-O2", "resize.cpp", "-o", "resize"], check=True)


def emit(obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    print("HERON1 " + base64.b64encode(zlib.compress(raw)).decode(), flush=True)


def main():
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DOWNLOAD_TIMEOUT="90")
    pages = json.loads(fetch(ROOT + "tests/results/ocr-portfolio/dbnet/20261222/layout/pages.json",
                             "9eeb2d2072b9e6b6df1b3d7ac58a73ed2b55fafef8f68d0502899039f04a5517"))["pages"]
    native_helper()
    print("resize built", flush=True)
    sp.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"], check=True, timeout=200)
    import numpy as np
    from PIL import Image
    import torch
    import transformers
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    repo = "docling-project/docling-layout-heron"
    processor = RTDetrImageProcessor.from_pretrained(repo, revision=MODEL)
    model = RTDetrV2ForObjectDetection.from_pretrained(repo, revision=MODEL, use_safetensors=True).eval().cuda()
    emit(dict(base=BASE, revision=MODEL, ggml=GGML, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
              transformers=transformers.__version__, processor=type(processor).__name__))
    for page in pages:
        if page["set"] != "wikisource":
            continue
        name = page["name"]
        print("page", name, flush=True)
        for url in page["urls"]:
            time.sleep(1)
            try:
                data = fetch(url, page["sha256"])
                break
            except (OSError, ValueError):
                continue
        else:
            emit(dict(name=name, missing=True))
            continue
        Path("page.jpg").write_bytes(data)
        image = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = image.size
        assert [w, h] == page["size"]
        pil = processor(images=image, return_tensors="pt").pixel_values
        raw = sp.check_output(["./resize"])
        native = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(1, 3, 640, 640)
        result = dict(name=name, sha256=page["sha256"], pixel_mae=float((native - pil).abs().mean()))
        for mode, x in (("original", pil), ("native", native)):
            with torch.inference_mode():
                out = model(pixel_values=x.cuda())
                boxes = processor.post_process_object_detection(out, threshold=0.3, target_sizes=[(h, w)])[0]
                result[mode] = [[model.config.id2label[label], round(score, 7), *[round(v, 4) for v in box]]
                                for label, score, box in zip(boxes["labels"].tolist(), boxes["scores"].tolist(),
                                                             boxes["boxes"].tolist())]
        emit(result)
    emit(dict(finished=True))


if __name__ == "__main__":
    main()
