# Compact Greek OCR v0.11 x1

The standalone GGML CPU runner implements the compact SVTRv2 line
recognizer. Inference uses only GGUF weights, the local Unicode tables
and GGML. The conversion and parity tests require PyTorch, safetensors,
gguf, NumPy, Pillow and the DejaVu Serif font.

## Replay

From a recursive CrispEmbed checkout on a Linux CPU worker, build the
stock quantizer and run the pinned upstream code in a scratch directory.

```bash
set -eu
repo=$PWD
cmake -B build -DCRISPEMBED_BUILD_SHARED=OFF -DCRISPEMBED_ARABIC_NLP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target crispembed-quantize -j2
cd "$(mktemp -d)"
mkdir -p assets greekocr/train
source_url=https://raw.githubusercontent.com/fffoivos/greek-ocr-toolkit/4716dd244c7f05deb22b220beab3cb15ee079ec2
for f in model.py cer.py; do
    curl -fsSL "$source_url/greekocr/train/$f" -o "greekocr/train/$f"
done
weights=https://huggingface.co/fffoivos/greek-ocr/resolve/a5cc9f56388d19d460a5004c9febcb0009b98937/x1
for f in model.safetensors codec.json; do
    curl -fsSL "$weights/$f" -o "assets/$f"
done
bash "$repo/models/greek_compact_replay.sh"
```

Set FONT to the DejaVuSerif.ttf file if Pillow cannot locate it.
The script generates four upstream tensor archives, then tests native
F32, runs crispembed-quantize, and repeats against the Q8_0 artifact.
The default 0.999 minimum cosine gate applies at each checkpoint.
Spatial activations compare the full channel vector per pixel. Each
line is decoded twice, first from the reference input and then from
the unpadded grayscale image. Both must match the PyTorch NFC text.

## Run one line

```bash
export LD_LIBRARY_PATH="$repo/build/ggml/src"
out/greek-compact out/q8.gguf --gray out/line0.gray
```

Supply one unpadded 48-pixel-high line, 1 to 2048 pixels wide, in
row-major 8-bit grayscale with white background. The runner appends
128 white pixels per row, uses ceil(width / 4) valid frames to mask
attention keys and limits greedy CTC decoding to the same frames.
Trust only weights produced by the pinned converter. Keep the 3×3
and 7×7 kernels and CTC head at F32. The graph accepts the flattened
convolution layout produced by crispembed-quantize. Only the attention
and feed-forward matrices use Q8_0. Page segmentation and production
language selection are outside this runner.

## Shared library

With the shared library enabled, include `greek_compact.h` and open one
`greek_compact_ocr_context` per concurrent worker. Feed one segmented
8-bit grayscale, RGB or RGBA crop to
`greek_compact_ocr_recognize_raw_with_confidence`. The library resizes
to 48 pixels high while preserving the aspect ratio. The 2048-pixel
limit applies after resizing. A null result means failure. Copy the
returned UTF-8 bytes before reusing or freeing the context. A confidence
of −1 means the recognizer has no calibrated confidence score.

After running the replay, test the exported ABI with both generated files.

```bash
python "$repo/models/greek_compact_abi.py" "$repo/build/libcrispembed.so" out
```
