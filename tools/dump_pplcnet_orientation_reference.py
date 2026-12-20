#!/usr/bin/env python3
"""Reference for the PP-LCNet text-line orientation classifier.

Runs the original Paddle inference program (PaddlePaddle/PP-LCNet_x1_0_textline_ori,
``inference.json`` + ``inference.pdiparams``) on a fixed set of synthetic text
lines, upright and turned by 180 degrees, and writes a GGUF for
tests/test_pplcnet_orientation_diff.cpp. Per sample ``i``:

  image_<i>   (H, W, 3) F32  the RGB pixels (0..255) both sides start from
  input_<i>   (3, 80, 160) F32  the blueprint's preprocessed network input
  probs_<i>   (2,) F32  Paddle's softmax output [0_degree, 180_degree]
  expect_<i>  (1,) F32  the rendered orientation (0 or 180)

Preprocessing follows PaddleX's image classification predictor
(paddlex/inference/models/image_classification/predictor.py and
paddlex/inference/models/common/vision/processors.py) as configured by the
model's own inference.yml: ReadImage(format="RGB"), then
cv2.resize(img, (160, 80), interpolation=cv2.INTER_LINEAR) on the uint8 image,
then Normalize(scale=1/255, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
computed as x * (scale / std) - mean / std in float32, then HWC -> CHW.

Usage (CPU only; Paddle, OpenCV, Pillow, numpy, gguf):
    python tools/dump_pplcnet_orientation_reference.py \
        --model-dir <dir with inference.json/.pdiparams/.yml> --output pplcnet-ori-ref.gguf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

H, W = 80, 160
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SCALE = 0.00392156862745098

# (text, canvas width, canvas height, font size): long and short lines, both
# smaller and larger than the 160x80 network input.
SAMPLES = [
    ("The quick brown fox jumps over the lazy dog", 900, 56, 36),
    ("Invoice 2026-12-15  Total: 1,234.56 EUR", 640, 48, 30),
    ("Hello", 120, 40, 28),
    ("Bahnhofstraße 12, 70173 Stuttgart", 520, 64, 32),
]


def render_line(text, width, height, size):
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    x = max(2, (width - (right - left)) // 2 - left)
    y = (height - (bottom - top)) // 2 - top
    draw.text((x, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(img, dtype=np.uint8).copy()


def preprocess(rgb_u8):
    import cv2

    resized = cv2.resize(rgb_u8, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.empty((3, H, W), dtype=np.float32)
    for c in range(3):
        alpha = np.float32(SCALE / STD[c])
        beta = np.float32(-MEAN[c] / STD[c])
        out[c] = resized[:, :, c].astype(np.float32) * alpha + beta
    return out


def make_predictor(model_dir: Path):
    from paddle import inference

    config = inference.Config(str(model_dir / "inference.json"), str(model_dir / "inference.pdiparams"))
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(1)
    config.switch_ir_optim(False)
    return inference.create_predictor(config)


def run(predictor, chw):
    inp = predictor.get_input_handle(predictor.get_input_names()[0])
    inp.reshape([1, 3, H, W])
    inp.copy_from_cpu(chw[None].copy())
    predictor.run()
    out = predictor.get_output_handle(predictor.get_output_names()[0])
    return np.asarray(out.copy_to_cpu(), dtype=np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--images-dir", type=Path, help="also write the rendered samples as PNG here")
    args = ap.parse_args()

    import gguf

    predictor = make_predictor(args.model_dir)
    writer = gguf.GGUFWriter(str(args.output), arch="pplcnet_orientation_ref")
    writer.add_string("general.source", "PaddlePaddle/PP-LCNet_x1_0_textline_ori")
    writer.add_string("pplcnet_ref.preprocess", "RGB, cv2 INTER_LINEAR 160x80, ImageNet mean/std, CHW")

    i = 0
    for text, width, height, size in SAMPLES:
        upright = render_line(text, width, height, size)
        for angle, img in ((0, upright), (180, np.ascontiguousarray(upright[::-1, ::-1]))):
            chw = preprocess(img)
            probs = run(predictor, chw)
            predicted = 0 if probs[0] >= probs[1] else 180
            print(f"sample {i}: {width}x{height} rendered={angle} paddle={predicted} probs={probs[0]:.6f}/{probs[1]:.6f}"
                  f" |input|={np.linalg.norm(chw):.3f}")
            writer.add_tensor(f"image_{i}", img.astype(np.float32))
            writer.add_tensor(f"input_{i}", chw)
            writer.add_tensor(f"probs_{i}", probs)
            writer.add_tensor(f"expect_{i}", np.array([angle], dtype=np.float32))
            if args.images_dir:
                from PIL import Image

                args.images_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(args.images_dir / f"pplcnet-line-{i}.png")
            i += 1
    writer.add_uint32("pplcnet_ref.samples", i)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output} ({i} samples)")


if __name__ == "__main__":
    main()
