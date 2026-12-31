# HeOCR Hebrew line OCR (handwriting v1.4)

[HeOCR](https://huggingface.co/HeOCR/heocr-reader-handwriting) (`HeOCR/heocr`,
Apache-2.0) publishes compact Hebrew line readers as dynamic-int8 ONNX graphs.
This page records the native ggml port of the first one,
`heocr-reader-handwriting` v1.4: the converter, the runtime, the wiring and the
evidence gathered so far.

## Model

| Property | Value |
|---|---|
| Parameters | 31,167,319 (129 tensors) |
| Line height | 64 px (grayscale, `1 - gray/255`) |
| Width | `clamp(round(ceil(w*64/h) * scale)` rounded up to a multiple of 4, 4, 2048); scales 1.0, 0.9, 1.1 |
| Classes | 55 (class 0 = CTC blank; 54 alphabet characters from `heocr_lines_handwriting.alphabet.json`) |
| GGUF sizes | F32 125.6 MB, F16 63.3 MB |
| ONNX | `heocr-reader-handwriting-v1.4.onnx`, 47,218,690 bytes, SHA-256 `8cc46e527735330b49ecd077235fa64080e9d6f4cd039c26c8a466969f3e9d9f` |
| Licence | Apache-2.0 |

Graph mirror of the ONNX file: a 3x3 conv stem (80 channels, ReLU), five
residual conv blocks (80/160/160/320/320 channels, 3x3 convolutions with 1x1
skip convs on blocks 1 and 3, ReLU, MaxPool 2x2, 2x2, 2x1, 2x1), a transpose
and flatten to `[T, 320*4]` frames (T = width/4), a 1280->512 projection, a
learned positional table (2048 x 512), eight 512-wide / 8-head transformer
encoder layers (2048 FFN, exact GELU, LayerNorm eps 1e-5, q scaled by the ONNX
constant 1/sqrt(64)), a final LayerNorm and a 55-class head. The ONNX
`LogSoftmax` is applied analytically on the raw logits for decoding.

Every matrix weight in the ONNX file is int8 with one float scale and an int8
zero point (ONNX Runtime `DynamicQuantizeLinear` + `MatMulInteger` blocks);
convolutions, biases and norms are float32. The converter reconstructs the
float weight `(q - zp) * scale`; the native graph computes the float model with
those exact weights.

### Upstream preprocessing, decoding and reading order

The runtime reproduces `heocr.ocr.handwriting_reader` + `heocr.ocr.bidi`
bit-faithfully where it matters:

- **Preprocessing**: PIL `Image.convert("L")` luma
  `(r*19595 + g*38470 + b*7471 + 0x8000) >> 16` for RGB/RGBA input, Pillow's
  uint8 BILINEAR resize (`precompute_coeffs`, horizontal then vertical pass,
  22-bit fixed-point coefficients, `clip8`) to `(line_width, 64)`, then
  `1 - gray/255` in float32. The prepared canvas is bit-identical to Pillow on
  the committed fixture (`max_abs = 0`).
- **Width window**: `line_width(w, h, scale) = clamp(((round(ceil(w*64/h)*scale)
  + 3) // 4) * 4, 4, 2048)` evaluated in float64; the three scales are read
  from GGUF metadata as permille integers so the float64 values match the
  Python literals exactly.
- **Decode**: CTC top-k prefix beam search (beam 12, top-k 8, stable descending
  argsort) fused with the six-gram character LM (weight 0.25, length bonus 0.6,
  stupid backoff 0.4) and the soft word unigram prior (weight 0.10, logical
  order lookup, single-letter prefix discount). Both priors live in the GGUF
  metadata (`heocr.priors`, parsed from `heocr_lines_handwriting.priors.json.gz`),
  so the GGUF alone reproduces the upstream decoder.
- **Scale selection**: upstream `greedy_confidence` (SLEEF `expf_u10`
  float32 emulation with correctly rounded FMAs, torch cascade mean) chooses
  the width scale with the strictly highest score; ties keep the earlier scale.
  On the fixture the native confidence `0.959533095` matches the float
  reference `0.9595330`.
- **Reading order**: `logical_with_order` (UAX #9-style types/levels/reordering
  with the bracket-pair fallback) returns the logical Hebrew line;
  `heocr_ocr_logical_left_to_right` mirrors `logical_left_to_right`. No strip is
  applied, matching upstream.

### Dynamic-int8 reference parity

The published v1.4 ONNX graph quantizes every activation feeding an int8 matrix
per tensor to uint8 (`DynamicQuantizeLinear`: 34 nodes) before `MatMulInteger`.
That rounding is part of the deployed ONNX file, not of the float model. Two
reference archives are therefore dumped from ONNX Runtime
(`tools/dump_heocr_reference.py`):

- **dequantized-weight float MatMul** (`--float-matmul`): the same ONNX graph
  with each `DynamicQuantizeLinear` + `MatMulInteger` + scale block replaced by
  a float `MatMul` on the exactly dequantized weight (graph rewrite, ONNX
  Runtime runs it). This is the port-correctness reference.
- **dynamic-int8** (default): the unmodified published graph, used to measure
  deployment parity.

Measured on the fixture: the native F32 model differs from the dynamic-int8
graph by logits cos_global 0.9999692, max_abs 0.939, rms 0.048, 0/223 argmax
mismatches and identical decoded text (8/9 lines of the stress set below decode
identically through the dynamic-int8 pipeline; the ninth renders line1 and the
int8 pipeline misreads two tokens that the float model reads correctly). A
per-row 0.999 cosine gate against the dynamic-int8 graph is not attainable by
construction: the reference's own uint8 activation rounding turns a 1e-6 float
difference upstream into ~50 flipped quantisation steps (measured: emulating the
rounding in ggml made the late-stage worst rows worse, cos_min 0.958 vs 0.986,
2/223 argmax mismatches), so the runtime does not emulate it and the port gate
uses the float-MatMul reference. `tests/results/heocr/20261231/stage-parity-int8-reference-f32.txt`
records the dynamic-int8 comparison.

## Convert

```sh
python3 models/convert-heocr-to-gguf.py \
  --onnx heocr-reader-handwriting-v1.4.onnx \
  --alphabet heocr_lines_handwriting.alphabet.json \
  --priors heocr_lines_handwriting.priors.json.gz \
  --output heocr-handwriting-v1.4-f16.gguf --fp16
# optional ONNX + upstream-decoder parity check:
python3 models/convert-heocr-to-gguf.py ... \
  --parity-image line.png --crispembed build/crispembed \
  --heocr-src <heocr/ocr> --parity-json parity.json
```

The converter dequantizes the int8 matrix weights, transposes MatMul weights to
ggml layout, keeps `position_embedding` and `head.weight` F32 under `--fp16`
(the head is the decision boundary: one near-tie frame at margin 7.4e-4 flips
its argmax when the head is F16), and writes all metadata the runtime needs:
`heocr.alphabet`, `heocr.line_height`, `heocr.max_width`, `heocr.min_width`,
`heocr.width_stride`, `heocr.height_stride`, `heocr.num_classes`,
`heocr.hidden_size`, `heocr.proj_in`, `heocr.ffn_size`, `heocr.num_layers`,
`heocr.num_heads`, `heocr.head_dim`, `heocr.width_scales_permille`,
`heocr.beam_width`, `heocr.top_k`, `heocr.lm_weight_x1000`,
`heocr.length_bonus_x10`, `heocr.word_weight_x100`, `heocr.lm_order`,
`heocr.activation_quant` and `heocr.priors` (plus its source SHA-256).

## Use

Engine id 29 (`--ocr-engine heocr`, server route, `CRISPEMBED_OCR_ENGINE_HEOCR`),
requires `CRISPEMBED_HEOCR_OCR=1` and a line GGUF in `--ocr-rec`; detection is
the DBNet stage as for other line recognizers. The line recognizer is also
reached through the unified OCR model path (`-m heocr-handwriting-v1.4-f16.gguf`
or its registry alias) and the C API (`crispembed_ocr_model_*`) by its GGUF
architecture `heocr`.

```sh
CRISPEMBED_HEOCR_OCR=1 build/crispembed --ocr-pipeline page.png \
  --ocr-engine heocr --ocr-rec heocr-handwriting-v1.4-f16.gguf
build/crispembed -m heocr-handwriting-v1.4-f16.gguf --ocr line.png
build/test-heocr heocr-handwriting-v1.4-f16.gguf line.png --bench
```

`CRISPEMBED_HEOCR_BENCH=1` prints preprocess/graph/decode timings to stderr
(`--bench` on `test-heocr` prints the same). Registry aliases
`heocr-handwriting-v1.4` (default, F16) and `heocr-handwriting-v1.4-f16`
/`heocr-handwriting-v1.4-q8_0` name local conversion artifacts: the GGUF is not
published to the Hub yet (no Hugging Face credentials in this lane), so the rows
carry an empty URL and resolve only a file that is already present. Provenance,
hashes, commands and the upload handoff are in
`tests/results/heocr/20261231/publish-handoff.json`.

## Evidence (31 December 2026, local CPU)

### Step-by-step parity with crispembed-diff

`tools/dump_heocr_reference.py` runs ONNX Runtime on the original graph with the
intermediate tensors promoted to graph outputs (86 captures: input canvas, stem,
per-block conv1/conv2/residual-add/out/pool, projection, positional add,
per-layer norm1/qkv/attn-residual/norm2/ffn-gelu/ffn-linear/out, final norm and
pre-LogSoftmax logits). `tests/test_heocr_diff.cpp`
(`build/test-heocr-diff model.gguf ref.gguf line.png`) compares every named
native stage through `crispembed_diff::Ref` and checks decoded text and logits
argmax; any stage below cos_min 0.999 (dead-ReLU rows whose whole-row norm is
below 2e-3 are checked by `max_abs <= 2e-3` instead of a noise cosine), a text
difference or an argmax mismatch makes it exit nonzero.

F32 GGUF against the float-MatMul reference, real fixture
`tests/data/heocr/handwriting_line.png` (HeOCR/hebrew-handwriting-lines-v1 row
480, CC0, `tests/data/heocr/fixture.json`;
`tests/results/heocr/20261231/stage-parity-f32.txt`): all 86 stages PASS at
cos_min = cos_global = 1.0000000, norms identical; `input_image` max_abs 0
(bit-exact Pillow resize), stem 2.98e-6, proj 2.38e-6, l7_out 2.39e-5, logits
4.39e-5 (rms 3.0e-6); decoded text equals the reference; 0/223 argmax
mismatches. F16 GGUF (`stage-parity-f16.txt`): all stages PASS (stem cos_min
0.9999986, logits cos_min 0.9999974, cos_global 0.9999999, max_abs 4.1e-2); text
identical; 0/223 argmax mismatches. Across the nine-line stress set F32 scores
9/9 decoded text, 0/2274 argmax mismatches, every stage row passes; F16 scores
9/9, 0/2274, every stage row passes (logits cos_min 0.9999568, cos_global
0.9999999).

### Quantization with crispembed-quantize

Built from the F16 GGUF, evaluated on nine lines: the real fixture plus eight
synthetic Arial Hebrew lines from `tools/render_heocr_lines.py` (rendered text
is a quantization stress input, never a CER/quality panel). Reference = the
float-MatMul archive per line; `tests/results/heocr/20261231/quant-sweep.json`:

| Recipe | Size | Lines equal to ref | Logits argmax mismatches | logits cos_global min / mean | Stage rows below 0.999 |
|---|---:|---:|---:|---|---:|
| F32 | 125.6 MB | 9/9 | 0/2274 | 1.000000 / 1.000000 | 0 |
| F16 | 63.3 MB | 9/9 | 0/2274 | 0.9999998 / 0.9999999 | 0 |
| `q8_0` | 41.2 MB | 8/9 | 2/2274 | 0.9999866 / 0.9999944 | 5 |
| `q6_k` | 34.9 MB | 7/9 | 5/2274 | 0.9999495 / 0.9999770 | 61 |
| `q5_k` | 31.5 MB | 8/9 | 10/2274 | 0.9997728 / 0.9999164 | 180 |
| `q4_k` | 28.6 MB | 6/9 | 14/2274 | 0.9997336 / 0.9997981 | 373 |
| `q4_0` | 28.6 MB | 7/9 | 9/2274 | 0.9996131 / 0.9997278 | 414 |
| `iq4_nl` | 28.6 MB | 8/9 | 8/2274 | 0.9996601 / 0.9997716 | 380 |
| `q5_0` | 31.8 MB | 9/9 | 5/2274 | 0.9998919 / 0.9999277 | 148 |
| `q8_0` + `head.weight=f32` | 41.3 MB | 8/9 | 2/2274 | 0.9999872 / 0.9999953 | 11 |
| `q6_k` + `head.weight=f32` | 35.0 MB | 8/9 | 6/2274 | 0.9999564 / 0.9999824 | 63 |
| `q5_k` + `head.weight=f32` | 31.6 MB | 9/9 | 9/2274 | 0.9997966 / 0.9999397 | 180 |
| `q4_k` + `head.weight=f32` | 28.7 MB | 6/9 | 13/2274 | 0.9998215 / 0.9998721 | 373 |
| `q4_k` + `head=f32` + `qkv=q8_0` + `out=q8_0` | 32.9 MB | 8/9 | 6/2274 | 0.9999376 / 0.9999567 | 180 |
| `q4_k` + `head=f32` + `qkv=q8_0` + `out=q8_0` + `ffn.up=q8_0` | 37.1 MB | 9/9 | 3/2274 | 0.9999251 / 0.9999737 | 105 |

Tensor precision notes: `crispembed-quantize` guards keep the 13 conv weights
F16, `position_embedding` F32 (add-operand guard; the runtime adds it to F32
hidden states), and all norms and biases F32 (83 F32 tensors). Every matrix row
width (512, 1280, 2048) is 256-aligned, so `q8_0`, `q6_k`, `q5_k`, `q4_k`,
`q4_0`, `iq4_nl` and `q5_0` actually land as requested on all 34 matrices
(`q4_k`/`q4_0`/`iq4_nl`/`q5_0`: 33 requested + `proj.weight` Q8_0 through the
generic `proj.` projector guard, which is the only k-quant fallback observed).

Precision findings: this 8-layer model is more quantisation-sensitive than the
Waraqa line model — per-row cos_min on quantized artifacts is dominated by
fragile rows (expected; judge quant with cos_global, argmax and decoded text).
`head.weight` is not the dominant tensor here: keeping it F32 barely moves the
numbers (`q8_0` 8/9 and 2/2274 either way; `q5_k` 8/9→9/9). The trunk matrices
dominate: restoring attention qkv/out and `ffn.up` to Q8_0 on a Q4_K base
lifts 6/9 lines and 13/2274 argmax to 9/9 and 3/2274 at 37.1 MB, which is
larger than Q6_K and only 4 MB smaller than pure Q8_0 — so the simple recipes
win. The Q8_0 miss is the borderline stress line 1, where Q8_0 reads exactly
what the published dynamic-int8 ONNX pipeline reads (`הסענו ... שכודה` rather
than the float model's correct sentence). Recommendation: keep F16 (63.3 MB) as
the reference and Q8_0 (41.2 MB) as the conservative quant; do not publish a
4-bit recipe (Q4_K/Q4_0/IQ4_NL 6–8/9 lines, 8–14/2274 argmax) or Q6_K (7/9)
without a real Hebrew handwriting CER panel.

### Other checks

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_heocr`): metadata, beam decode at two widths, UTF-8 length,
  greedy confidence, scale-1.0 logits shape `W/4 x 3`, RGB path and six
  upstream bidi vectors (`logical_with_order` with digits/colons/brackets,
  `logical_left_to_right`). `build/test-paddle-sequence` passes.
- `build/test-heocr` on the F32 GGUF, fixture: decoded
  `כמדומה לי, שרואה אני מרחוק בהרת לבנה וגדולה ורועדת בצל הליל..`, conf
  0.959533095; timing (4 threads, 3 scales) preprocess 2.5 ms, graph 903.9 ms,
  decode 28.0 ms, total 934.5 ms.
- `tests/test_heocr.py`: offline wiring checks (stage selector, registry
  entries, converter/runtime/diff contracts, handoff record, fixture
  provenance, env docs).
- `tools/list_env_vars.py --write/--check/--presence` pass for
  `CRISPEMBED_HEOCR_OCR` and `CRISPEMBED_HEOCR_BENCH`.

## Open gates

- GGUF publication: `cstr/heocr-handwriting-v1.4-GGUF` is not created; there
  are no Hugging Face credentials on this machine. The F16 and Q8_0 artifacts,
  hashes, commands and card outline are in
  `tests/results/heocr/20261231/publish-handoff.json`; registry rows carry an
  empty URL until then and `model_hashes.h` has no pin yet.
- No hosted CI run, no WASM/browser build and no online auto-download test.
- Hebrew handwriting CER on real lines is not measured: the copy-sheet fixture
  is a parity fixture (the model misreads parts of its adult handwriting) and
  the rendered lines are a quant stress set. An independent panel (e.g. the
  ivrit.ai benchmark, which is gated) is needed before a quality claim; any
  4-bit publication needs its own CER gate.
- Only `heocr-reader-handwriting` v1.4 is ported. The sibling HeOCR readers
  (`-mobile` v1.0, `print` v1.1, `modern` v1.1, `pointed` v2.0,
  `literature` v1.0, `heocr-tess-*`, `heocr-flatten-uvdoc`, scan table
  detector/reader, order model) have not been graph-checked; if they share
  this HTR-VT topology and metadata contract they load through the same
  converter/runtime (the runtime rejects any `head_dim != 64` and requires
  `heocr.priors`), otherwise each needs its own check. Verify before claiming.
- The upstream page helper (line segmentation, contrast handling,
  `heocr-flatten-uvdoc`) is not part of this recognizer; callers supply the
  line crop (DBNet or another detector).
- Multi-line batching and a GPU/Metal path are not implemented; the runtime is
  CPU-only like the other line recognizers.
