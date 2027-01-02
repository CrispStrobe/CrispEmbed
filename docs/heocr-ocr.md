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
`heocr-handwriting-v1.4` (default, F16), `heocr-handwriting-v1.4-f16` and
`heocr-handwriting-v1.4-q8_0` resolve pinned Hugging Face URLs
(`cstr/heocr-handwriting-v1.4-GGUF` revision
`b247c2fe613b877c5be8bbd4a3c5eb5983c85cb9`) with SHA-256 pins in
`examples/cli/model_hashes.h`; provenance, hashes and publication record are in
`tests/results/heocr/20261231/publish-handoff.json` and `publish.json`.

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

## Hebrew handwriting CER panel (31 December 2026)

Real handwritten Hebrew lines from `HeOCR/hebrew-handwriting-lines-v1`
(CC0-1.0, revision `031ab4274547ff3c1bb16f10b5e4ac3742f16523`), decoded with the
native F16 GGUF (`heocr-handwriting-v1.4-f16.gguf`, sha256 `29309a8e…`) via
`test-heocr <gguf> <line.png>`. **100 lines**, all decoded (no failures):
the DEV rows with `text_past_edge != true` (17 past-edge rows excluded as the
dataset card suggests), stratified as the first 50 `kids` and the first 50
`staff_family` rows in dataset order, sorted by row index (indices 0–596; the
exact list, texts and HF URLs are in
`tests/results/heocr/20261231/cer-panel-manifest.json`). 50 rows have
`text_doubtful=true`, 19 carry marks, 3 writers (one child 50 lines; staff
family 43 + 7 lines), 93 phone photos and 7 300-dpi scanner lines. Rows were
fed directly as line crops (no page flattening/contrast handling). Per-line
records and metrics: `tests/results/heocr/20261231/cer-panel.json`; driver:
`tools/bench_heocr_handwriting_panel.py`. The decoder inside the runtime
already carries the CTC prefix beam search with the six-gram character LM and
word unigram prior, so this is not a greedy-CTC baseline.

| Variant | CER micro | CER macro | WER micro | WER macro | Exact lines |
|---|---:|---:|---:|---:|---:|
| `raw` (no normalization) | 0.2687 (1442/5366) | 0.2630 | 0.7330 (733/1000) | 0.7245 | 0/100 |
| `norm` (NFKC, niqqud/Mn removed, spaces kept, final forms + punctuation kept) | 0.2694 (1449/5378) | 0.2634 | 0.7330 (733/1000) | 0.7245 | 0/100 |
| `norm_ns` (`norm`, all whitespace removed) | 0.3126 (1400/4478) | 0.3072 | — | — | 0/100 |
| `norm_np` (`norm`, punctuation removed, final forms folded to medial) | 0.2622 (1349/5144) | 0.2590 | 0.7166 (713/995) | 0.7106 | 0/100 |

`norm` subset breakdown (CER micro / macro, WER micro): `text_clear`
(`text_doubtful=false`, 50 lines) 0.1789 / 0.1941, WER 0.5766;
`text_doubtful=true` (50) 0.3320 / 0.3328, WER 0.8421; `kids` (50) 0.2271 /
0.2266, WER 0.6585; `staff_family` (50) 0.2931 / 0.3003, WER 0.7760;
`phone_photo` (93) 0.2909 / 0.2772; `scanner` (7) 0.0803 / 0.0804.

Honest limits: the public dataset has no held-out TEST split (837 rows =
HeOCR's internal TRAIN 577 / DEV 260). The dataset card states the v1.4 reader
did not train on these DEV images, but 61 of the 90 `kids` DEV lines copy a
sentence that is in v1.4's training data, and DEV texts were revised on
24 December 2026 (not comparable with results on older texts). Half the panel
is one child's handwriting and half carries `text_doubtful`; only 7 lines are
scanner crops (the reader does far better on those, 0.0803, than on phone
photos, 0.2909). The published dynamic-int8 ONNX pipeline was not run for this
panel, and no adaptive contrast/background handling is applied to the raw
crops. Timing: 760 s wall for 100 lines (3 workers on a heavily loaded host,
~22 s per line at load average ~90), not a throughput measurement.

## Sibling HeOCR readers (graph check, 31 December 2026)

The other HeOCR line models were downloaded from the public Hugging Face
repos (all Apache-2.0 according to their cards), inspected with `onnx`
(inputs, outputs, metadata, node/op counts, initializer shapes) and fed to
`models/convert-heocr-to-gguf.py` in a scratch directory. **None was
converted or run through `build/test-heocr`** — the check shows they do not
match the v1.4 HTR-VT contract, so no runtime claim is made for any sibling
and v1.4 stays the only engine-29 model. Full per-file facts (revisions,
SHA-256, tensors) are in `tests/results/heocr/20261231/siblings-graph-check.json`.

| Repo (Apache-2.0) | ONNX bytes / sha256 | Topology | Input → output | Height / classes | v1.4 converter |
|---|---:|---|---|---:|---|
| `heocr-reader-handwriting-mobile` v1.0 | 7,933,178 / `522e1cba…` | **HTR-VT**, smaller: stem 80 + 5 conv blocks (80/160/160/320/320), pool 2x2,2x2,2x1,2x1, proj 1280→256, pos 512×256, **4 layers** 256d/4h (head_dim 64), FFN 768, 55-class head + LogSoftmax | `pixels [1,1,64,W]` → `logprobs [1,T,55]` | 64 / 55 | fails: `KeyError 'onnx::Conv_460_DequantizeLinear_Output'` |
| `heocr-reader-print` v1.1 | 16,630,109 / `5575f751…` | **CRNN** (`heocr.crnn.line.v1`): 6 convs 32/64/128/128/192/192, pool 2x2,2x2,2x1,2x1, collapse conv →384, **1-D conv positional encoder** (384×1×7), 8 blocks 384d/FFN 1536, raw logits | `image [1,1,48,W]` → `logits [1,T,162]` | 48 / 162 | fails: `KeyError 'node /cnn/stem/stem.0/Conv not found'` |
| `heocr-reader-modern` v1.1 | 16,933,302 / `e046c16f…` | CRNN: same conv front end, collapse →320, conv pos 320×1×7, 6 blocks 320d/FFN 1280 | `image [1,1,48,W]` → `logits [1,T,171]` | 48 / 171 | same failure |
| `heocr-reader-pointed` v2.0 | 18,319,243 / `03d83ac7…` | CRNN 384d, 8 blocks, **second input** `convention int64 [1]` (0 modern/1 biblical/2 liturgical), ArgMax/Where head router, output guard (Sub/Add/Relu/Where), Lanczos resample, cantillation router metadata | `image` + `convention` → `full1216_private_convention_logits [1,T,162]` | 48 / 162 | same failure |
| `heocr-reader-literature` v1.0 | 61,181,345 / `447d2f77…` | CRNN 384d, 8 blocks, float32 storage | `image [1,1,48,W]` → `logits [1,T,162]` | 48 / 162 | same failure |
| `heocr-reader-fullypointed` v1.0 | 18,319,372 / `e9adb829…` | CRNN like pointed v2.0 (bilinear resample) | `image` + `convention` → `pointed_r2_private_convention_logits [1,T,162]` | 48 / 162 | same failure |
| `heocr-reader-table` v1.2 | 16,933,302 / `86a1fa32…` | CRNN like modern v1.1 (table cell reader) | `image [1,1,48,W]` → `logits [1,T,171]` | 48 / 171 | same failure |
| `heocr-scan-table-detector` v1.3 | 257,585 / `18c081c0…` | table detector: box head + page-continuation link head, no text | `page_ink [N,1,512,384]`, `pair_features [N,68]` → `center_logits`, `box_ltrb`, `continuation_logit` | n/a | not attempted |

Also checked: `HeOCR/heocr-order` does not exist in the HeOCR org (HF model
list and search return nothing; reading order lives in `heocr.ocr.bidi`, which
the native runtime mirrors). `HeOCR/heocr-flatten-uvdoc` v1.0 is a copy of
UVDoc (MIT, `tanguymagne/UVDoc`) for page unwarping — input `image
[1,3,712,488]` → `grid [1,2,45,31]`, no alphabet. The `HeOCR/heocr-tess-*`
repos (`-modern`, `-literature`, `-oldprint*`, `-pointed`, `-phone`,
`-r7-tesseract-heb`) ship Tesseract `.traineddata` files, not ONNX line
graphs, and are not our runtime. Other org repos
(`heocr-reader-handwriting-experimental/-full/-mobile-full/-nc*`,
`heocr-seg-handwriting`, `heocr-table-models`, `heocr-vlm-documents*`) were
left out of scope.

What each sibling would need:

- **handwriting-mobile v1.0** is the only HTR-VT sibling and the only one the
  existing runtime could plausibly run (5 conv blocks and pool pattern match,
  `head_dim = 256/4 = 64`, the ONNX qk constant is 0.125, same alphabet
  `d00ffb52…` and priors `5d68e803…` as v1.4, 64 px, 3 width scales). The
  converter needs: resolution of `DequantizeLinear` weights/biases with
  per-output-channel int8 scale/zero_point (convs static int8, MatMul weights
  per-column dynamic-int8 with 256/55-element vectors), encoder depth and
  hidden width taken from the graph instead of the hard-coded 8 layers, and
  head count derived from the attention reshape (`4 heads × 64`) instead of
  the hard-coded 8. Not done in this pass.
- **Print family (print/modern/pointed/literature/fullypointed/table)** is a
  different architecture (`heocr.crnn.line.v1`): 48 px height, 162/171 classes
  with a separate `alphabet` metadata key that includes space/ASCII/niqqud,
  raw logits (no LogSoftmax), conv positional encoder instead of a learned
  additive table, no `heocr.priors`, different decoder (no six-gram LM/word
  prior), `min_confidence` + Tesseract fallback policy, and for
  pointed/fullypointed a second `convention` input with an in-graph router and
  output guard plus Lanczos/bilinear resample metadata. It would need its own
  converter, decoder and preprocessing, not a flag on engine 29.
- **Table detector / UVDoc** are not line recognizers.

## HeOCR handwriting-mobile v1.0 port (1 January 2027)

Second model on engine 29: `HeOCR/heocr-reader-handwriting-mobile` v1.0
(Apache-2.0, HF revision `6af35e973a04d0e2ae0d5c14c53d915e63863c2a`, ONNX
`heocr-reader-handwriting-mobile-v1.0.onnx` 7,933,178 bytes, SHA-256
`522e1cbad6f2c6501ba20c24e6717812b679bae66bd9db546d615b3d61f351f9`), the
distilled HTR-VT sibling. Same alphabet (`d00ffb52…`) and priors (`5d68e803…`)
as v1.4, 64 px line height, 55 classes, 3 width scales, but a smaller graph:

| Property | Value |
|---|---|
| Parameters | 7,321,943 (81 tensors; F32 30,175,456 B, F16 15,853,376 B, Q8_0 13,047,328 B) |
| Topology | stem 80 + 5 conv blocks 80/160/160/320/320 (pools 2x2,2x2,2x1,2x1), proj 1280->256, pos 512x256, 4 transformer layers 256d / 4 heads x 64 / FFN 768, head 55 |
| ONNX quantization | per-channel int8 `DequantizeLinear` conv weights/biases, per-column int8 `MatMulInteger` weights (dyadic QDQ) |

The converter (`models/convert-heocr-to-gguf.py`) was generalised: it resolves
per-channel int8 `DequantizeLinear` weights and biases and per-column
`MatMulInteger` weights, and reads the encoder depth, hidden width, head count,
FFN and conv channel list from the graph instead of the v1.4 constants, writing
only non-v1.4 topology keys to the GGUF metadata (v1.4 F16 still reproduces its
published SHA-256 `29309a8e…` byte-for-byte). The runtime
(`src/heocr_ocr.{h,cpp}`) uses those metadata fields (`heocr.cnn_channels`,
`heocr.hidden_size`, `heocr.num_layers`, `heocr.num_heads`, `heocr.head_dim`,
`heocr.ffn_size`), applies `attn_scale = 1/sqrt(head_dim)` as upstream, and keeps
engine id 29 / gate `CRISPEMBED_HEOCR_OCR`; unified `-m` with the `heocr` arch
accepts both models. v1.4 re-parity after the change: 86 stages PASS, same
numbers as the 2026-12-31 record.

Evidence (local CPU, 1 January 2027, files under
`tests/results/heocr/20270101/`):

- Step-by-step parity, 58 stages (float-MatMul ONNX Runtime reference on the
  committed CC0 fixture row 480): F32 all PASS at cos_min = cos_global =
  1.0000000, logits max_abs 1.526e-5, decoded text identical, 0/223 argmax
  (`stage-parity-f32.txt`); F16 all PASS (logits cos_min 0.9999999, max_abs
  5.454e-3, worst stage 0.9998719), 0/223 argmax (`stage-parity-f16.txt`).
- Against the unmodified dynamic-int8 ONNX graph: logits cos_global 0.9997630,
  max_abs 1.207, 2/223 argmax, one token differs; per-row cos_min dips to 0.986
  from the reference's own uint8 activation rounding (the runtime computes the
  float model with exactly dequantized weights; the same explanation as v1.4).
- Quantization sweep (14 recipes, nine-line stress set; `quant-sweep.json`):
  F16 9/9 lines, 0/2,274 argmax; `q8_0` 8/9, 0/2,274, logits cos_global min
  0.9999973 (one stage row below 0.999 on the borderline `line1`); `q6_k` 8/9,
  0/2,274, cos_global 0.999985; `q5_0` 9/9, 1/2,274 (67 stage rows);
  `q5_k` 6/9, 3/2,274; `q4_k` 6/9, 4/2,274; `q4_0` 6/9, 3/2,274; `iq4_nl` 8/9,
  4/2,274; `q8_0+head_f32` 8/9, 0/2,274 (larger); `q6_k+head_f32` 8/9, 2/2,274;
  `q5_k+head_f32` 7/9, 3/2,274; `q4_k+head_f32` 6/9, 5/2,274;
  `q4_k+head_f32+qkv_q8+out_q8` 7/9, 4/2,274. Recommendation: F16 default,
  Q8_0 the only conservative quant; no Q6_K/4-bit publication.
- Hebrew handwriting CER panel: same manifest as v1.4 (100 CC0-1.0 DEV rows of
  `HeOCR/hebrew-handwriting-lines-v1` rev `031ab427…`, first 50 kids + first 50
  staff_family with `text_past_edge != true`, row 480 included), decoded with
  the mobile F16 GGUF via `tools/bench_heocr_handwriting_panel.py` + `test-heocr`:
  100/100 decoded, 0 failures, 400.9 s wall (decode sum 1193.7 s, 3 workers).

| Variant | CER micro | CER macro | WER micro | WER macro | Exact lines |
|---|---:|---:|---:|---:|---:|
| `raw` | 0.1882 (1010/5366) | 0.2241 | 0.5520 (552/1000) | 0.6203 | 0/100 |
| `norm` | 0.1869 (1005/5378) | 0.2233 | 0.5520 | 0.6203 | 0/100 |
| `norm_ns` | 0.2153 (964/4478) | 0.2573 | — | — | 0/100 |
| `norm_np` | 0.1759 (905/5144) | 0.2130 | 0.5045 (502/995) | 0.5788 | 0/100 |

On the same 100 rows v1.4 records norm CER micro 0.2694 / macro 0.2634 and WER
0.7330, so the mobile model is better on this panel overall, but the split is
mixed: mobile `staff_family` 0.0942 vs v1.4 0.2931 and `text_doubtful` 0.1182
vs 0.3320, while mobile `kids` 0.3525 vs v1.4 0.2271 and `text_clear` 0.2863
vs 0.1789 (mobile `phone_photo` 0.1938, `scanner` 0.1259). Both use the same
decoder (beam + 6-gram char LM + word prior + 3 scales) and the same raw line
crops; the dataset limits recorded for v1.4 still apply (no held-out TEST
split; 50/100 rows `text_doubtful`; 3 writers; 93 phone / 7 scanner), so this is
a comparison, not a population estimate, and the divergence on the `kids`
subset is unexplained.

Publication: `cstr/heocr-handwriting-mobile-v1.0-GGUF` revision
`5965a41fb7a418ec125d8bb69778b87dd764cd83` — F16 15,853,376 B (SHA-256
`1c170fdd284f15f63ccfc42c6f64d6b3b2523f8b4d1455991f44883f8c816769`), Q8_0
13,047,328 B (SHA-256
`f206e4e9168da1e0d7e6221d4f11b70cd017feed2cee833d150e4efad54c09e1`), uploaded
private, read back and SHA-256 verified, then made public and re-verified
anonymously (`tests/results/heocr/20270101/publish.json`; PR [#454](https://github.com/CrispStrobe/CrispEmbed/pull/454)). Registry aliases
`heocr-handwriting-mobile` (default F16), `heocr-handwriting-mobile-f16` and
`heocr-handwriting-mobile-q8_0` are pinned to that revision with SHA-256 pins
in `examples/cli/model_hashes.h`.

Mobile open gates: same CER-panel limits as v1.4 (no public held-out TEST
split, 3 writers, 50 text_doubtful), no comparison against the published
dynamic-int8 ONNX pipeline or Tesseract/`heocr`. Hosted OCR consumer smoke
(regression.yml dispatch run 53275545112 full-cpu, step `OCR registry
auto-download consumer smoke`, 2 tests OK in 19.1 s) covers
`heocr-handwriting-mobile`, `-f16` and `-q8_0` as well as
`heocr-handwriting-v1.4`, `-f16` and `-q8_0`; WASM decode is verified headlessly
for v1.4 Q8_0 by Build WASM run 53274192655 (`Node line-model decode smoke
(Waraqa + HeOCR v1.4)`: decoded `כמדומה לי, שרואה אני מרחוק בהרת לבנה וגדולה
ורועדת בצל הליל..` contains `כמדומה`; F16 WASM loading and browser UI demos
remain open). The 48 px CRNN siblings (`print`, `modern`, `pointed`,
`literature`, `fullypointed`, `table`) are now ported on engine 32
(`docs/heocr-crnn.md`).

## Open gates

- Hosted OCR consumer smoke (regression.yml dispatch run 53275545112 full-cpu,
  step `OCR registry auto-download consumer smoke`) covers
  `heocr-handwriting-v1.4`, `heocr-handwriting-v1.4-f16` and
  `heocr-handwriting-v1.4-q8_0`. WASM headless decode is verified for v1.4
  Q8_0 in Build WASM run 53274192655 (`Node line-model decode smoke (Waraqa +
  HeOCR v1.4)`); the F16 WASM load and a browser UI demo run remain open.
- Published `cstr/heocr-handwriting-v1.4-GGUF` revision
  `b247c2fe613b877c5be8bbd4a3c5eb5983c85cb9` (F16 65,493,472 B, Q8_0
  41,203,488 B; uploaded private, read back and SHA-256 verified, then public);
  provenance in `tests/results/heocr/20261231/publish.json`.
- Hebrew handwriting CER panel (100 CC0 DEV lines, F16) is recorded above and in
  `tests/results/heocr/20261231/cer-panel.json`: norm CER micro 0.2694 / WER
  0.7330 overall, 0.1789 CER on the 50 `text_clear` lines and 0.0803 on the 7
  scanner lines (no held-out TEST split exists in the public dataset; see the
  panel limits). Still open before a broader quality claim: an independent
  held-out panel with more writers (e.g. the gated ivrit.ai benchmark), a
  comparison against the published dynamic-int8 ONNX pipeline and against
  Tesseract/`heocr`, and a CER gate for any 4-bit publication.
- Sibling HeOCR readers graph-checked (see table and
  `tests/results/heocr/20261231/siblings-graph-check.json`): only
  `heocr-reader-handwriting-mobile` v1.0 shares the HTR-VT family and it needs
  converter generalization (per-channel int8 weights/biases, 4 layers, 256d,
  4 heads) before it can convert; the print family (`print`, `modern`,
  `pointed`, `literature`, `fullypointed`, `table`) is a separate CRNN family
  (48 px, 162/171 classes, raw logits, no priors, optional convention input)
  needing its own converter/decoder; `heocr-scan-table-detector` and
  `heocr-flatten-uvdoc` are not line readers; `heocr-tess-*` are Tesseract
  traineddata. None was converted or run, and v1.4 stays the only engine-29
  model; porting the mobile HTR-VT sibling is the next bounded lane.
- The upstream page helper (line segmentation, contrast handling,
  `heocr-flatten-uvdoc`) is not part of this recognizer; callers supply the
  line crop (DBNet or another detector).
- Multi-line batching and a GPU/Metal path are not implemented; the runtime is
  CPU-only like the other line recognizers.
