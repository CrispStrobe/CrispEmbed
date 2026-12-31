# Waraqa v1 Arabic line OCR

[Waraqa](https://huggingface.co/ieasybooks-org/waraqa) (`ieasybooks-org/waraqa`,
Apache-2.0, derived from Ketab OCR) is an 11.78M-parameter CTC recognizer for
printed Arabic lines (classical turath and modern print, with diacritics and
Quranic marks kept as printed). This page records the native ggml port: the
converter, the runtime, the wiring and the evidence gathered so far.

## Model

| Property | Value |
|---|---|
| Parameters | 11,777,408 (104 tensors) |
| Line height | 64 px (grayscale, `1 - gray/255`) |
| Max width | 2048 px, padded right by 16 blank columns, canvas width rounded up to a multiple of 4 |
| Classes | 224 (class 0 = CTC blank; alphabet JSON from ONNX metadata, 223 entries) |
| GGUF sizes | F32 47.1 MB, F16 23.6 MB (before quantizing) |
| Licence | Apache-2.0 |

Graph mirror of `models/v1.onnx`: a 3x3 convolution stem (stride 2x2, 2x1, then
1; one eval-mode BatchNorm folded into `stem.10`), a 1024->384 projection, a
depthwise 9-tap positional convolution, six 384-wide / 6-head transformer
encoder layers with exact GELU, a final LayerNorm and a 224-class head. The ONNX
`LogSoftmax` is applied analytically during greedy CTC decoding.

Preprocessing matches upstream `waraqa.ocr.scale_to_height` / `Waraqa.read`:
grayscale conversion, aspect-preserving resize to height 64 (OpenCV-compatible
`INTER_CUBIC` when the source is shorter, `INTER_AREA` when taller, width clamped
to 2048), `1 - gray/255`, plus 16 blank columns; decoding is greedy CTC (skip blank
and repeats, alphabet[k-1], strip). The returned text is converted from visual
to logical reading order like upstream `waraqa.bidi.logical_from_visual`
(Arabic RTL with LTR/digit islands); the raw visual order stays available.

## Convert

```sh
python3 models/convert-waraqa-to-gguf.py --onnx v1.onnx --output waraqa-v1-f16.gguf --fp16
# optional ONNX <-> native parity check:
python3 models/convert-waraqa-to-gguf.py --onnx v1.onnx --output waraqa-v1-f16.gguf --fp16 \
  --parity-image line.png --crispembed build/crispembed --parity-json parity.json
```

The converter dequantizes the F16 cast weights, folds the BatchNorm, transposes
MatMul weights to ggml layout and stores `waraqa.alphabet`, `waraqa.line_height`,
`waraqa.max_width`, `waraqa.num_classes` in GGUF metadata. The INT8 ONNX variant
(`v1-int8.onnx`) is not supported by the converter.

## Use

Engine id 28 (`--ocr-engine waraqa`, server route, `CRISPEMBED_OCR_ENGINE_WARAQA`),
requires `CRISPEMBED_WARAQA_OCR=1` and a line GGUF in `--ocr-rec`; detection is
the DBNet stage as for other line recognizers. The line recognizer is also
reached through the unified OCR model path (`-m waraqa-v1-f16.gguf`) and the C
API (`crispembed_ocr_model_*`) by its GGUF architecture `waraqa`.

```sh
CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline page.png \
  --ocr-engine waraqa --ocr-rec waraqa-v1-f16.gguf
build/crispembed -m waraqa-v1-f16.gguf --ocr line.png
build/test-waraqa waraqa-v1-f16.gguf line.png --bench
```

`CRISPEMBED_WARAQA_BENCH=1` prints preprocess/graph/decode timings to stderr
(`--bench` on `test-waraqa` prints the same). Registry alias `waraqa-v1` names
the local conversion; no hosted GGUF and hash are published yet.

## Evidence (31 December 2026, local CPU)

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_waraqa`): metadata, CTC single-character decode, UTF-8 byte length,
  confidence, RGB path, logits shape `ceil(W/4) x classes`, bidi conversion and
  LTR passthrough. `build/test-paddle-sequence` passes.
- ONNX parity, real Arabic line fixture
  `tests/data/waraqa_arabic_line_crop.png` (source: the Qari comparison line in
  `tests/results/qwen35-ocr/`), F16 GGUF: ONNX text `أبجدية عربية`, native text
  `أبجدية عربية`, confidence 0.9989728 on both, 61 steps, input width 260.
  On 80 px and 128 px rescaled copies of the same line: max logit difference
  3.8e-5, 0/61 argmax mismatches (INTER_AREA boundary pixels were checked
  against OpenCV: half-up rounding matches cv2 exactly).
- `build/test-waraqa` on the F32 GGUF: `أبجدية عربية`, conf 0.9989728, visual
  `ةيبرع ةيدجبأ`; timing on this machine (4 threads) preprocess 0.33 ms, graph
  33.2 ms, decode 0.09 ms.
- `tests/test_waraqa.py`: offline wiring checks (stage selector, registry,
  converter/runtime contracts, env docs).

## Open gates

- No hosted CI run, no WASM/browser build and no published GFUFs with hashes yet.
- Arabic printing CER on real scans against Tesseract-LSTM `ara` and Qari 2B is
  not measured; the single fixture above and rendered lines are not a quality
  claim. Inter-word spacing, diacritics and Quranic marks need an independent
  panel.
- The upstream page helper (line cropping, gentle contrast normalization) is not
  part of this recognizer; callers supply the line crop (DBNet or BLLA).
- v1-int8 ONNX conversion, Q8/Q4 quantization and multi-line batching are open.
