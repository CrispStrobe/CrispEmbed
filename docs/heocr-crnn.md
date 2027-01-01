# HeOCR 48 px CRNN Hebrew print line readers (engine 32)

[HeOCR](https://huggingface.co/HeOCR) (Apache-2.0) publishes a family of
compact Hebrew printed-line OCR models with the `heocr.crnn.line.v1` schema:
a 48 px convolutional stem + transformer encoder + raw CTC logits head.
This page records the native ggml port of the six sibling readers
(`heocr-reader-print` v1.1, `heocr-reader-modern` v1.1,
`heocr-reader-literature` v1.0, `heocr-reader-pointed` v2.0,
`heocr-reader-fullypointed` v1.0, `heocr-reader-table` v1.2).  The 64 px
handwriting HTR-VT family (engine 29) is separate; see
[docs/heocr-ocr.md](heocr-ocr.md).

## Models

| Model | Version | ONNX file (Apache-2.0) | Params | Blocks / dim / FFN | Classes | Resample | `min_confidence` | Notes |
|---|---|---|---|---|---|---|---|---|
| `heocr-reader-print` | v1.1 | `heocr-reader-print-v1.1.onnx` 16,630,109 B, sha256 `5575f751902fc9095c83d5ea8aaff2692ae770585e180a789f901690e8b9796d` | 15,277,090 | 8 / 384 / 1536 | 162 | bilinear | 0.927 | dynamic-int8 MatMuls (`onnx.infer`); metadata lacks `heocr.crnn.alphabet` in v1.1 -> taken from the v1.0 file (identical net, alphabet sha256 `833ba97b…`) |
| `heocr-reader-modern` | v1.1 | `heocr-reader-modern-v1.1.onnx` 16,933,302 B, sha256 `e046c16fda0c3e34742eb8c97c26761621a1771e260a321ff3771068a0fe0a87` | 8,434,091 | 6 / 320 / 1280 | 171 | bilinear | 0.932 | FP16 storage |
| `heocr-reader-literature` | v1.0 | `heocr-reader-literature-v1.0.onnx` 61,181,345 B, sha256 `447d2f77ccddcdef0ddf54db659af1cbdca666f51fc1a075f2f912268a2762d8` | 15,277,090 | 8 / 384 / 1536 | 162 | bilinear (no resample key) | 0.93 | FP32 storage |
| `heocr-reader-pointed` | v2.0 | `heocr-reader-pointed-v2.0.onnx` 18,319,243 B, sha256 `03d83ac70f09017ae4d05502a6a24add2699e4ef7ee5d394edae01dd8113bfc1` | 15,698,158 | 8 / 384 / 1536 | 162 | **lanczos** | 0.80 | dynamic-int8 MatMuls; `convention` int64 `[1]` input, two correction stages, `margin_y` 0.05, `cantillation_router` |
| `heocr-reader-fullypointed` | v1.0 | `heocr-reader-fullypointed-v1.0.onnx` 18,319,372 B, sha256 `e9adb8295069d0f5f93480f4f0d2d1a79807d38c4f30f7da1e31009e6a7f86ed` | 15,698,158 | 8 / 384 / 1536 | 162 | bilinear | 0.80 | same graph family as pointed v2.0; correction stage 2 initialisers are named `pointed_r2_*` (the converter derives both stage prefixes from the graph) |
| `heocr-reader-table` | v1.2 | `heocr-reader-table-v1.2.onnx` 16,933,302 B, sha256 `86a1fa32c2577c47ef88a48432130165a488af6215089cd29b9843c80f5c1622` | 8,434,091 | 6 / 320 / 1280 | 171 | bilinear | 0.944 | FP16 storage like modern v1.1 (different training) |

All six are Apache-2.0.  Their upstream READMEs are in the ONNX repositories
`HeOCR/heocr-reader-*` (`main` revision recorded in each Hub card and in the
GGUF `general.source_onnx_sha256`).  Neither a character 6-gram LM nor a word
prior exists in this family: decoding is greedy CTC + softmax confidence +
text clean-up.

## Graph (identical topology, parameterised by GGUF metadata)

Input `image` float32 `[1, 1, 48, width]` grayscale `1 - pixel/255`.

- Six 3x3 convs, channels `[32, 64, 128, 128, 192, 192]`, ReLU after each,
  MaxPool after convs 0 (`2x2`), 1 (`2x2`), 3 (`2x1`), 5 (`2x1`): height
  48 -> 3, width -> `width/4` = T frames.
- Collapse conv `3x1` -> hidden (384 or 320) + ReLU (height 3 -> 1), squeeze
  to `[T, hidden]`, depthwise 1-D positional conv (k=7, pad=3, per channel)
  with bias and residual add, transpose to `[hidden, T]`.
- N transformer blocks (`heocr.num_layers`): LayerNorm eps 1e-5, QKV
  (`hidden -> 3*hidden`, reshape `[1,T,3,heads,head_dim]`, heads = 8,
  `head_dim = hidden/8`), per-head scaled dot-product with q scaled by
  `1/sqrt(head_dim)`, output projection residual; LayerNorm; FFN up
  (`hidden -> ffn`) -> exact GELU (`0.5*x*(1+erf(x/sqrt(2)))`) -> down,
  residual.  `heads = 8` for both widths: head_dim 48 (384d) / 40 (320d).
- Final LayerNorm, head `hidden -> classes`, **raw CTC logits** `[1, T, classes]`
  (no LogSoftmax).  Class 0 is the CTC blank.

Weight storage: FP16-stored initialisers are upcast to float32, literature v1.0
is float32.  `print` v1.1, `pointed` v2.0 and `fullypointed` v1.0 use
`DynamicQuantizeLinear` + `MatMulInteger` linear layers with per-output-channel
int8 weights; the converter dequantises them exactly as `(q - zp) * scale` and
transposes to ggml layout (no activation quantisation is emulated; the stage
diff uses the float-MatMul rewritten ONNX graph, the published dynamic-int8
graph is kept as a second reference where useful).  Conv weights, norms and
the CTC head are stored as F32/F16 in the GGUF; the positional conv vector
(`positional.pos.weight`, a `ggml_mul` add operand) stays F32 under `--fp16`.
The vocab/names are `<prefix>`: `cnn.{0..5}.{weight,bias}`, `collapse.{weight,bias}`,
`positional.pos.{weight,bias}`, `enc.blk.{i}.{norm1,norm2}.{weight,bias}`,
`enc.blk.{i}.attn.{qkv,out}.{weight,bias}`, `enc.blk.{i}.ffn.{up,down}.{weight,bias}`,
`enc.norm.{weight,bias}`, `head.{weight,bias}`.

## Preprocessing and decoding (upstream `heocr.ocr.crnn`, PyPI heocr 0.4.31)

- Width: `proportional = ceil(width * 48 / height)` (integer
  `(width*48 + height - 1) / height`), rounded up to a multiple of 4, clamped
  to `[4, 2048]`.
- Grayscale: PIL luma `(r*19595 + g*38470 + b*7471 + 0x8000) >> 16` for RGB/RGBA
  (`convert("L")`); resize to `(width, 48)` with Pillow's 8bpc fixed-point
  resampler (22-bit coefficients, horizontal then vertical pass), filter
  `heocr.resample` = `bilinear` or `lanczos`; input `1 - gray/255`.
- CTC: argmax per frame (first maximum), softmax `exp(f - max)/sum` per frame;
  `confidence = mean(best_prob[t] for frames with argmax != 0)` (no frames ->
  no confidence, not gated).  Repeated labels collapse; blank resets; `U+05BA`
  (holam haser) is emitted as `U+05B9`; a new character more than
  `4/3 * 48 / 4 = 16` frames after the last nonblank frame that is neither a
  space nor preceded by a space inserts a space.
- Post-processing: `settle.round_letters` on the visual string (OCR `0/o/O`
  read as `ס` between/next to Hebrew letters), `logical_with_order` Unicode
  bidi reordering (same implementation as engine 29), optional canonical
  combining-class mark ordering (`heocr.canonical_marks`: enabled for print
  and for the convention-aware pointed/fullypointed readers, upstream sets it
  for the print reader and every convention-aware reader), then
  `settle.samekh_in_words` (doubled quote pairs, `0` between Hebrew letters).
- Confidence gate: below `heocr.crnn.min_confidence` upstream `CrnnReader`
  returns `None` and its page reader keeps Tesseract's text.  The native
  runtime always returns the reading and reports
  `heocr_crnn_last_confidence()` and `heocr_crnn_last_accepted()` so a caller
  can implement that fallback; the orchestrator currently emits the line with
  its confidence.
- `heocr.margin_y` (0.05 on pointed/fullypointed) is the upstream page-level
  line-box expansion (`CROP_MARGIN_Y` applied to Tesseract boxes in
  `heocr.ocr.crnn.line_box`), not part of the single-line tensor.  It is
  stored in the GGUF metadata for documentation; the line API does not pad.

## Pointed v2.0 / fullypointed v1.0 convention input and correction head

Both graphs take a second input `convention` int64 `[1]`
(0 modern, 1 biblical, 2 liturgical; `heocr.conventions`).  After the CTC head
the ONNX graph applies two post-head correction stages, reproduced in host C++
from GGUF metadata (never quantised):

1. A per-convention MLP on the final normalised hidden state
   (`hidden -> 128 -> classes`, `cw1/cb1/cw2/cb2` for pointed; the second
   stage uses `full1216_*` on pointed and `pointed_r2_*` on fullypointed)
   produces `delta`; `updated = logits + delta` (stage 2: `gated_logits + delta`).
2. Guard (`cpoints`, `cfloor = -1e6`, `cmargin = 0.2`): if the row argmax is an
   editable class (`cpoints[argmax]`), editable classes get
   `updated + relu(max_non_editable(logits) - max_editable(updated) + cmargin)`
   and everything else keeps `logits`; otherwise the row is unchanged.
3. Stage 1 is gated per convention by `eligible_conventions`
   (`[False, True, True]`: the modern correction is switched off because it
   did not help); stage 2 is always applied.  Output tensor is
   `*_private_convention_logits`.

The metadata `heocr.crnn.cantillation_router` (`weights[32], bias, threshold`)
is not part of the ONNX graph.  Upstream it chooses the convention when the
caller supplies none: `infer_convention(evidence_text)` returns `biblical` if
the text has cantillation `U+0591..U+05AF`, else `liturgical` if it has
`U+05BD` (meteg), else `modern`; unless already `biblical`, a 32-dimensional
connected-component shape histogram of the bilinear-48px crop is scored with
`dot(features, weights) + bias > threshold` to promote to `biblical`.
The runtime implements this (default `heocr_crnn_set_convention(ctx, -1)`:
visual router on the crop, evidence text empty -> modern unless the visual cue
is positive; explicit 0/1/2 pins it).  The CLI/server/orchestrator do not expose
an evidence-text input, so `liturgical` needs the C API.  `margin_y` and the
router features/guard were checked against the upstream implementation; any
residual difference is noted under open gates.

## Native runtime and C ABI

`src/heocr_crnn_ocr.{h,cpp}` (`heocr_crnn_init/free/recognize/recognize_gray`,
convention accessors, `last_confidence/last_accepted/last_visual/last_logits/
last_timing`, `heocr_crnn_diff`, pure `logical_from_visual`/`logical_left_to_right`/
`round_letters` helpers).  GGUF arch `heocr_crnn`; `--ocr-engine heocr-crnn`
(engine id 32, default-off `CRISPEMBED_HEOCR_CRNN_OCR=1`, DBNet + CRNN line
reader), unified `-m` by GGUF arch, CLI/server stage selector and alias
`heocr-print-v1.1`; server/CLI/orchestrator wired like engine 31.  The
`--ocr-engine` route needs a DBNet `model_a` plus the line GGUF `model_b`;
`-m <alias>` / `--ocr-line` works directly on a cropped line.

`tests/test_heocr_crnn.cpp` exercises any GGUF on one or many line images
(`--bench`, `--fields`, `--convention`, `--logits-dir`);
`tests/test_heocr_crnn_diff.cpp` compares all stage tensors against an archive
from `tools/dump_heocr_crnn_reference.py` (actual ONNX Runtime intermediates,
float-MatMul rewritten graph for dynamic-int8 models; `--original` keeps the
published graph).  The synthetic 1-layer graph in `tests/test_paddle_sequence.cpp`
(`exercise_heocr_crnn`) checks metadata, conv/pool/collapse/pos/attention/head
wiring, greedy CTC, RGB conversion and the convention/router metadata path.

## Evidence (local CPU, 2027-01-01)

Fixture: `tests/data/heocr-crnn/line.png`, Rivok/tesseract-heb-rivok-v2-lines
`dev/milhamot/1923_Milhamot_Hashem_1320559d/p0005_l001.png` (CC BY-SA 4.0,
revision `ec1c76b0170c6defd02a00a8d8c8600c90a197f0`), 576 B, GT
`(תהלה לאל)`; provenance in `tests/data/heocr-crnn/fixture.json`.

- **Stage parity** (`tests/results/heocr-crnn/20270101/stage-parity-<model>-{f32,f16}.txt`):
  F32 and F16 all-stage PASS for all six models — print/literature 75, modern/table 61, pointed/fullypointed 76 named stage captures per file — cos_min = cos_global = 1.0000000 at every stage; the logits row max_abs is <= 4.4e-03 for F16, <= 1.6e-05 for F32; the decoded text `(תהלה לאל)` matches and argmax mismatches are 0/38. The convention paths were verified on the same fixture: pointed v2.0 with `--convention 1` (`stage-parity-pointed-c1-f32.txt`) and fullypointed v1.0 with `--convention 2` (`stage-parity-fullypointed-c2-f32.txt`) also all-PASS with identical decoded text and 0/38 argmax.
  The upstream decoded text `(תהלה לאל)` matches at every stage archive; the
  convention 1/2 correction-head paths were also verified on the fixture
  (`ref-pointed`/`ref-fullypointed` with `--convention 1/2`: logits cos_min
  1.0000000, decoded identical, argmax 0/38).
- **Quantization sweep** (`quant-sweep.json`; 6-line Rivok stress set
  `p0005_l001`..`p0005_l007` from the same dev split; reference = float-MatMul
  ONNX Runtime logits + upstream CrnnReader text):
  | Model | F16 | Q8_0 | Q6_K | Q5_K | Q4_K | Q4_0 | IQ4_NL | Q8_0+head_f32 | Q6_K+head_f32 | Q4_K+head_f32 | Q4K+headF32+qkvQ8+outQ8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| print | 6/6, 0/953 | 6/6, 0/953, 0.9999958 | 6/6, 1/953 | 6/6, 4/953 | 6/6, 3/953 | 6/6, 2/953 | 6/6, 1/953 | 6/6, 0/953 | 6/6, 0/953 | 6/6, 3/953 | 6/6, 2/953 |
| modern | 6/6, 0/953 | 6/6, 2/953, 0.9999944 | 6/6, 2/953 | 6/6, 4/953 | 6/6, 10/953 | 6/6, 9/953 | 6/6, 4/953 | 6/6, 1/953 | 6/6, 1/953 | 6/6, 9/953 | 6/6, 10/953 |
| literature | 6/6, 0/953 | 6/6, 0/953, 0.9999942 | 6/6, 0/953 | 6/6, 2/953 | 6/6, 5/953 | 6/6, 6/953 | **5/6**, 4/953 | 6/6, 0/953 | 6/6, 0/953 | **5/6**, 7/953 | **5/6**, 6/953 |
| pointed | 6/6, 0/953 | 6/6, 0/953, 0.9999952 | 6/6, 0/953 | **5/6**, 3/953 | **5/6**, 5/953 | **5/6**, 4/953 | 6/6, 4/953 | 6/6, 0/953 | 6/6, 0/953 | **5/6**, 4/953 | **5/6**, 4/953 |
| fullypointed | 6/6, 0/953 | 6/6, 0/953, 0.9999958 | 6/6, 1/953 | 6/6, 4/953 | 6/6, 3/953 | 6/6, 2/953 | 6/6, 1/953 | 6/6, 0/953 | 6/6, 0/953 | 6/6, 3/953 | 6/6, 2/953 |
| table | 6/6, 0/953 | 6/6, 1/953, 0.9999921 | 6/6, 2/953 | 6/6, 6/953 | 6/6, 8/953 | 6/6, 8/953 | **3/6**, 11/953 | 6/6, 1/953 | 6/6, 2/953 | 6/6, 8/953 | **5/6**, 5/953 |

Each cell: decoded lines equal / total (6), frame argmax mismatches / 953 total frames; the third column value where
shown is the minimum logits cosine across the six lines.  Because the stored ggml matrices have `ne[0]` = hidden
(384/320) and the FFN-down rows of 1536, Q4_K/Q5_K/Q6_K only apply to the FFN-down matrices and fall back to
Q4_0/Q5_0/Q8_0 elsewhere (`key_tensor_types` in the JSON records this).  **Recommendation: publish F16 + Q8_0.**
Q8_0 keeps every decoded line on all six models with 0–2 frame argmax flips (blank columns); `q8_0+head_f32` is
the safer recipe (0 flips on print/literature/pointed/fullypointed, 1 on modern/table) if exact frame identity
matters; IQ4_NL loses decoded lines on literature (5/6) and table (3/6) and is not recommended.
- **Bounded CER panels** (`cer-panel-*.json`, manifests in `panels/`):
  | Panel | Model | Lines | Source (licence) | Held-out? | CER raw (micro/macro) | CER norm | WER raw | WER norm | norm exact | mean ms/line | mean conf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cer-panel-print.json` | print v1.1 | 100 | `HeOCR/hebrew-print-line-pairs` `lines100_ia_commons` rows 0–99, CC BY-SA 4.0 | no (training data) | 0.0027 / 0.0026 | 0.0000 | 0.0131 / 0.0126 | 0.0000 | 100/100 | 1220 | 0.9733 |
| `cer-panel-modern.json` | modern v1.1 | 100 | `Rivok/tesseract-heb-rivok-v2-lines` dev/milhamot rows 0–99 (rev `ec1c76b0…`), CC BY-SA 4.0 | **yes for modern v1.1** (trained without the Rivok benchmark lines) | 0.0538 / 0.0524 | 0.0201 | 0.1522 / 0.1521 | 0.0983 | 42/100 | 1080 | 0.9543 |
| `cer-panel-literature.json` | literature v1.0 | 100 | same ia_commons rows | no (Rivok/dev split is also in its training data) | 0.0030 / 0.0030 | 0.0006 | 0.0144 / 0.0150 | 0.0026 | 98/100 | 730 | 0.9730 |
| `cer-panel-pointed.json` | pointed v2.0 | 100 | `HeOCR/pointed-synthetic-train` `v2_cc0` rows 0–99, CC0-1.0 | no (HeOCR training dataset) | 0.0025 / 0.0026 | 0.0002 | 0.0199 / 0.0202 | 0.0010 | 99/100 | 1475 | 0.9689 |
| `cer-panel-fullypointed.json` | fullypointed v1.0 | 100 | same pointed-synthetic rows | no (HeOCR training dataset) | 0.0017 / 0.0017 | 0.0002 | 0.0133 / 0.0124 | 0.0010 | 99/100 | 1775 | 0.9706 |

Normalization and CER/WER definitions are recorded in each JSON
(`tools/bench_heocr_crnn_panel.py`): NFC, Hebrew points/cantillation and Unicode
punctuation removed for `norm`, Levenshtein over codepoints/words.  11/100 modern
lines fall below `min_confidence` 0.932 (mean 0.9543) — the upstream page reader
would keep Tesseract's text there; the other four models gate 0–2 lines.  The
visual cantillation router picked `biblical` on 2/100 pointed-synthetic lines
(native auto == upstream `CantillationRouter.classify(crop, "")` on all 100,
`tests/results/heocr-crnn/20270101/router-check.json`).  Table v1.2 has no panel
(see open gates).
- **Hub publication**: @@PUBLISH@@

## Open gates

- Table v1.2 has no bounded CER panel yet (the CBS table-line evaluation
  download was incomplete and its licence is the CBS use licence; the 16 cached
  images have no paired manifest).  Parity and quant sweep cover the model.
- Literature v1.0 and fullypointed v1.0 panels are development panels on the
  same openly licensed data as print/pointed (synthetic pointed lines for
  fullypointed), not held-out sets.
- `liturgical` convention selection from evidence text is API-only; the page
  pipeline has no Tesseract fallback or convention evidence text yet, so it
  always auto-selects with the visual router.
- The cantillation router visual classifier and `samekh_in_words`/
  `round_letters` edge cases were tested against upstream on the fixture and
  synthetic strings, not on a large annotated run.
- No hosted CI auto-download consumer test or WASM build yet; engine 32 stays
  default-off behind `CRISPEMBED_HEOCR_CRNN_OCR`.
