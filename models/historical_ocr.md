# Historical line OCR replay

The three multilingual Paddle exports use CrispEmbed's existing PP-OCRv6
small recognizer. The converter folds batch normalization and the parallel
depthwise branches into the same backbone, maps both SVTR blocks and
preserves the source CTC dictionary including space. Each model and label
file is SHA-256 pinned because the lowering uses export-specific node indices.

PG-OCR uses a separate six-block GGML graph. Its CPU runner accepts one
raw grayscale line, height 80 and width 16 to 2048 divisible by four.
Resize with bicubic filtering before calling it. It returns greedy CTC text.
The runner expects the converter's trusted tensor layout and does not
implement page segmentation, layout, or the upstream postprocessor.

## Replay on a Linux CPU worker

Use a recursive checkout, Python with gguf, onnx, onnxruntime, numpy and
Pillow, and the DejaVu Serif font. The examples below run from the repo
root and keep artifacts outside the source directory.

```bash
set -eu
repo=$PWD
cmake -B build -DCRISPEMBED_BUILD_SHARED=OFF -DCRISPEMBED_ARABIC_NLP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target crispembed-quantize -j2
cd "$(mktemp -d)"
pp=https://huggingface.co/cruziii/ppocr-historical-ocr-onnx/resolve/96698c7c463b92e00fb7de287235fea21d4af1ba
pg=https://huggingface.co/loay/pg-ocr-greek-v1/resolve/607f4869ad21188b0fec446c1575efc9214195c7
for m in greek fraktur antiqua; do
    curl -fsSL "$pp/$m/ppocrv6_${m}_fp32.onnx" -o "$m.onnx"
    curl -fsSL "$pp/$m/${m}_dict.txt" -o "${m}_dict.txt"
done
curl -fsSL "$pg/model_fp16.onnx" -o pg.onnx
curl -fsSL "$pg/vocab.json" -o vocab.json
bash "$repo/models/historical_ocr_replay.sh"
```

Set FONT to the DejaVuSerif.ttf file if Pillow cannot locate it.
The script dumps upstream ONNX tensors and greedy text before conversion.
It checks both stage parity via crispembed_diff and decoded bytes before
running crispembed-quantize. To replay a different PG line after the test,
set LD_LIBRARY_PATH to the build's ggml/src and invoke
`./pg-run pg-q8.gguf your-line.gray` from the scratch directory.

The PP quantization policy changes two projection matrices only.
F32 protects the stem and the compact depthwise backbone. PG keeps the
CNN, positional and depthwise kernels at F16 and the classifier at F32.
The 36 encoder matrices are Q8_0. Retain the default 0.999 minimum row
cosine gate. Single synthetic lines establish conversion parity on those
inputs only. Evaluate independent scans, punctuation, ligatures and
diacritics before deploying these models or changing language routing.
