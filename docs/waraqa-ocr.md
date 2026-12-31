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

### Step-by-step parity with crispembed-diff

`tools/dump_waraqa_reference.py` runs the original `models/v1.onnx` through
ONNX Runtime with the intermediate tensors promoted to graph outputs (53 stages:
input canvas, six stem stages, projection, positional add, per-layer norm1/qkv/
attn-residual/norm2/ffn-gelu/ffn-linear/out, final norm and pre-LogSoftmax
logits) and writes them as a reference GGUF archive. `tests/test_waraqa_diff.cpp`
(`build/test-waraqa-diff model.gguf ref.gguf line.png`) compares every named
native stage through `crispembed_diff::Ref` and checks decoded text and logits
argmax; any stage below cos_min 0.999, text difference or argmax mismatch makes
it exit nonzero.

F32 GGUF, real fixture `tests/data/waraqa_arabic_line_crop.png`
(`tests/results/waraqa/20261231/stage-parity-f32.txt`): all 53 stages PASS at
cos_min = cos_global = 1.0000000, norms identical. Max absolute error grows from
2.1e-6 at stem0 to 3.1e-5 at the logits (rms 6.3e-6); decoded text equals the
ONNX reference; 0/65 argmax mismatches. F16 GGUF
(`stage-parity-f16.txt`): all stages PASS (stem0 cos_min 0.9999956,
max_abs 6.4e-3; logits cos_min 1.0000000, max_abs 4.4e-3); text identical;
0/65 argmax mismatches.

### Quantization with crispembed-quantize

Built from the F16 GGUF, evaluated on nine lines (the real fixture plus eight
synthetic Geeza Pro lines from `tools/render_waraqa_lines.py`; rendered text is
a quantization stress input, not a CER panel). `tests/results/waraqa/20261231/quant-sweep.json`:

| Recipe | Size | Lines equal to ref | Logits argmax mismatches | logits cos_global min / mean | Stage rows below 0.999 |
|---|---:|---:|---:|---|---:|
| F32 | 47.1 MB | 9/9 | 0/844 | 1.000000 / 1.000000 | 0 |
| F16 | 23.6 MB | 9/9 | 0/844 | 1.000000 / 1.000000 | 0 |
| `q8_0` | 13.2 MB | 9/9 | 1/844 | 0.999992 / 0.999994 | 1 |
| `q6_k` | 12.3 MB | 9/9 | 0/844 | 0.999985 / 0.999987 | 0 |
| `q5_k` | 9.1 MB | 9/9 | 8/844 | 0.999828 / 0.999858 | 12 |
| `q4_k` | 7.9 MB | 9/9 | 11/844 | 0.999376 / 0.999492 | 15 |
| `q4_0` | 7.9 MB | 9/9 | 9/844 | 0.999392 / 0.999483 | 14 |
| `iq4_nl` | 7.9 MB | 9/9 | 9/844 | 0.999573 / 0.999612 | 15 |
| `q4_k` + `head.weight=q8_0` | 7.9 MB | 9/9 | 10/844 | 0.999653 / 0.999738 | 10 |
| `q4_k` + `head.weight=q8_0` + `enc.blk.*.attn.qkv.weight=q8_0` | 9.3 MB | 9/9 | 7/844 | 0.999748 / 0.999778 | 11 |
| `q5_k` + `head.weight=q8_0` | 9.1 MB | 9/9 | 6/844 | 0.999882 / 0.999913 | 8 |

Tensor precision notes: `crispembed-quantize` guards already keep the 8 stem
convolutions at F16, `proj.weight` at Q8_0, and all norms, biases and
`pos.weight.*` at F32. The 384/224-wide matrices are not multiples of the
k-quant block size, so `q6_k`/`q5_k`/`q4_k` fall back to Q8_0/Q5_0/Q4_0 for
`attn.qkv`, `attn.out`, `ffn.up`, `proj` and `head`, and only `ffn.down`
(ne0 1536) takes the requested k-quant. Which tensors need high precision:
the output head is the most sensitive single tensor (boosting it to Q8_0/F16
on a Q4_K base raises logits cos_global from 0.99949 to 0.99974 and cuts
below-threshold rows from 15 to 10), then `attn.qkv`; the 4-bit recipes still
change 7-11 argmax decisions in 844 steps even with those boosts, so 4-bit is
not recommended as a default. Use `q6_k` (12.3 MB, zero argmax mismatches, all
stage rows pass on these nine lines) or `q8_0` (13.2 MB) and treat any 4-bit
publication as requiring a real-scan CER panel first.

### Other checks

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_waraqa`): metadata, CTC single-character decode, UTF-8 byte length,
  confidence, RGB path, logits shape `ceil(W/4) x classes`, bidi conversion and
  LTR passthrough. `build/test-paddle-sequence` passes.
- `build/test-waraqa` on the F32 GGUF: `أبجدية عربية`, conf 0.9989728, visual
  `ةيبرع ةيدجبأ`; timing (4 threads) preprocess 0.33 ms, graph 33.2 ms,
  decode 0.09 ms.
- `tests/test_waraqa.py`: offline wiring checks (stage selector, registry,
  converter/runtime/diff contracts, env docs).

## Open gates

- No hosted CI run, no WASM/browser build and no published GFUFs with hashes yet.
- Arabic printing CER on real scans against Tesseract-LSTM `ara` and Qari 2B is
  not measured; the single fixture and rendered lines are not a quality claim.
  Inter-word spacing, diacritics and Quranic marks need an independent panel,
  and a 4-bit quantized publication needs its own CER gate.
- The upstream page helper (line cropping, gentle contrast normalization) is not
  part of this recognizer; callers supply the line crop (DBNet or BLLA).
- v1-int8 ONNX conversion, Q8/Q4 quantization of published weights and
  multi-line batching are open.
