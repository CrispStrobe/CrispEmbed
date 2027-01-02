# Muharaf Arabic handwriting line OCR

[sdkv2/muharaf-arabic-ocr](https://huggingface.co/sdkv2/muharaf-arabic-ocr)
(MIT, revision `e75d511257d6a0c0ffdede92308e8e022c79e1c5`) is a 4.25M-parameter
character-level CNN-Transformer-CTC recognizer for Arabic handwritten
manuscript lines trained on the Muharaf corpus. This page records the native
ggml port: converter, runtime, wiring and the measured evidence.

## Model

| Property | Value |
|---|---|
| Parameters | 4,245,671 upstream (4,244,263 stored after folding the 4 BatchNorm layers into the convs) |
| Line height | 96 px (grayscale, `gray / 255.0`, white background = 1.0, no color inversion) |
| Width | aspect-preserving `max(1, round(width * 96 / height))`; no padding; runtime guard `max_width` 4096 px |
| Classes | 166 (class 0 = CTC blank, classes 1..165 = upstream charset: Arabic letters, digits and punctuation, ASCII subset, `ºÁÃÈÉÊÑÓÚàáãçèéêï`) |
| Backbone | 4 conv blocks (1→64→128→256→256, 3×3 pad 1, eval BN folded, exact GELU, two 2×2 max-pools), `HeightAttentionPool` (Conv1x1 256→64 + GELU + Conv1x1 64→1, softmax over height, weighted sum), Linear 256→256, sinusoidal positional encoding (max_len 8192), 4 pre-norm Transformer encoder layers (256d, 8 heads, head_dim 32, FFN 1024, exact GELU), final LayerNorm, 166-class head |
| Decode | default greedy CTC over raw logits (`greedy_ctc_decode`: blank 0 skipped, repeats collapsed, `alphabet[id-1]`); the model emits logical order so there is no bidi conversion. Opt-in calibrated prefix-beam CTC + character 5-gram LM (`--muharaf-lm FILE` / `CRISPEMBED_MUHARAF_LM`, default-off) uses the upstream `char_lm.json` with `lm_weight 0.2, length_bonus 0.1, blank_penalty 0.6, score_mode sum, word_boundary_bonus 0.0, beam_width 25, top_k 40`; see the decoder section below |
| GGUF sizes | F32 16,983,744 B, F16 10,528,448 B (conv kernels + head F32, 1-D F32, other matrices F16) |
| Licence | MIT (model card `license: mit`); training dataset Muharaf is CC-BY-NC-SA-4.0 and is not redistributed |

Upstream `submission_code/ocr_helpers.py` preprocessing is mirrored exactly:
PIL `convert("L")` luma (`(r*19595 + g*38470 + b*7471 + 0x8000) >> 16`),
Pillow uint8 bilinear resize to height 96 (skipped when the source is already
96 px high; width `max(1, round(width * 96 / height))`, Python nearest-even
rounding) and `float32 / 255.0`. The upstream attention height pooling is a
1×1 conv score head followed by a softmax over the height axis; the native
graph computes it in ggml (`ha_score`, `ha_weights`, `pooled` diff stages).
The sinusoidal positional table is not stored in the GGUF; the runtime
reproduces the formula from the metadata.

The upstream repository also ships a calibrated beam decoder with a character
5-gram LM (`models/char_ngram_lm/char_lm.json`, CER ~0.1416) plus a neural
character LM and risk-aware reranker (CER ~0.1331). Their driver code lives in
the unpublished original project scripts (README note). This port keeps greedy
CTC as the default and adds the calibrated beam + character 5-gram LM as a
reconstructed, opt-in decoder (below); the neural-LM and risk-reranker stages
remain open gates because their feature extraction and N-best driver code is not
shipped and is not guessed.

## Calibrated CTC beam + character 5-gram LM (opt-in)

The upstream `models/char_ngram_lm/char_lm.json` ships the LM counts and
`models/decode_config/v5_antideletion_summary.json` the selected hyperparameters,
but the decode driver is not published. `tools/muharaf_beam_lm_reference.py` is
the frozen reference implementation and `src/muharaf_lm.{h,cpp}` mirrors it in
the runtime with the same double-precision operation order.

**Upstream asset (not committed).** Download the 10,089,873-byte JSON from
`sdkv2/muharaf-arabic-ocr` revision `e75d511257d6a0c0ffdede92308e8e022c79e1c5`
and verify its SHA-256:

```sh
curl -L -o char_lm.json \
  https://huggingface.co/sdkv2/muharaf-arabic-ocr/resolve/e75d511257d6a0c0ffdede92308e8e022c79e1c5/models/char_ngram_lm/char_lm.json
shasum -a 256 char_lm.json   # 267ff28a50136e78557367106d4d26b49c3a56d366b957acd8dadf5c67189020
```

`v5_antideletion_summary.json` has SHA-256
`f8f55082bb2e2f279bd6420598ac35af1dcbfa803dc66342024324793b656cad`.
The runtime loads that upstream JSON directly (no conversion step and no 10 MB
file in this repository). `tests/data/muharaf/lm/char_lm_min.json` is a small
derived fixture (exact vocabulary + unigram counts only) for offline parity
tests.

**Frozen reconstruction (documented ambiguities).** The upstream files do not
state the exact formulas, so this port fixes them explicitly:

- `order=5`, `smoothing=0.1`, `vocabulary` of 165 UTF-8 characters,
  `context_counts` / `ngram_counts` are **linear integer counts**. Totals are
  consistent: every `context_counts[c]` equals the sum of its child n-gram
  counts and `context_counts[""] = 1,049,918` equals the unigram total. There is
  no line-end (`</s>`) padding; a line start is padded with `order-1 = 4`
  copies of `U+0002`.
- Character LM conditional probability: at the current context (padded to 4
  characters at the start, then slid to the last 4 characters), if
  `context_counts[ctx] > 0` use Lidstone/additive smoothing
  `P(ch|ctx) = (count(ctx+ch) + 0.1) / (context_count(ctx) + 0.1 * 165)`;
  otherwise drop the leftmost context character and retry (backoff to `""`,
  whose total always exists). Probabilities are natural logs. This chooses
  additive smoothing with longest-context backoff over an alternative
  interpolated-Dirichlet reading; both use only the published fields, and this
  one is what the reference and C++ runtime freeze.
- Frame acoustic: raw logits are converted with a per-frame log-softmax in
  double precision. `blank_penalty 0.6` is subtracted from the blank
  log-probability on every frame (anti-deletion). `score_mode` is the documented
  `"sum"` only; any other value is rejected. `length_bonus 0.1` is added once per
  emitted character; `word_boundary_bonus` (0.0 upstream) would be added per
  emitted space.
- Candidates per frame: blank is always included plus the `top_k` highest
  non-blank classes (lower class id wins ties). CTC prefix beam search merges
  alignments by prefix (`p_blank` / `p_nonblank`), ranks states by
  `acoustic + lm_weight*LM(text) + length_bonus*chars + word_boundary_bonus*spaces`
  (sum mode, no length normalisation), and keeps `beam_width` states.
  Defaults follow the upstream wide-validation config: beam 25 / top-k 40.
- `blank_penalty` placement (on each frame's blank log-probability rather than
  only final states), `top_k` including blank, and the LM smoothing/backoff
  formula are the main unverifiable choices from the upstream documentation;
  they are recorded here and in `HISTORY.md`. No claim of byte parity with the
  unpublished upstream driver is made. The neural Transformer char LM and
  81-feature risk reranker are not reconstructed.

**Wiring (default-off).** Greedy CTC is unchanged unless the LM decoder is
enabled:

```sh
# single-model line path; prints the same text as greedy on short_line.png
CRISPEMBED_MUHARAF_OCR=1 build/crispembed -m muharaf-arabic-ocr-f16.gguf \
  --ocr line.png --muharaf-lm char_lm.json
# process-level opt-in: also reaches --ocr-pipeline / server / bindings
CRISPEMBED_MUHARAF_LM=char_lm.json ...
# test/bench driver
build/test-muharaf muharaf-arabic-ocr-f16.gguf line.png --lm char_lm.json --bench
```

C API: `muharaf_ocr_set_lm` / `muharaf_ocr_clear_lm` /
`muharaf_ocr_set_lm_config` / `muharaf_ocr_lm_enabled` /
`muharaf_ocr_last_score` (`src/muharaf_ocr.h`) and the unified
`crispembed_ocr_model_set_muharaf_lm(ctx, path)` (`src/crispembed.h`). The
standalone `muharaf_lm_decoder_*` API decodes a raw logits matrix directly.
`CRISPEMBED_MUHARAF_LM` is read at `muharaf_ocr_init`; a bad path or an
alphabet/LM mismatch is a load error rather than a silent fallback. On the beam
path per-character `last_confidences` are empty and `last_confidence` is 0.0;
`muharaf_ocr_last_score` returns the combined score. `--muharaf-lm` is accepted
on the unified `--ocr` lane and the `--ocr-engine muharaf` pipeline (the
pipeline carries it through `CRISPEMBED_MUHARAF_LM`).

**Reference CLI.** The reference accepts a raw logits or log-probability JSON
matrix plus the LM/config and reports text, score and optional N-best:

```sh
python3 tools/muharaf_beam_lm_reference.py --char-lm char_lm.json \
  --config models/decode_config/v5_antideletion_summary.json \
  --logits logits.json --nbest 5
```

```python
from muharaf_beam_lm_reference import CharNgramLM, LmConfig, decode
result = decode(logits, alphabet, CharNgramLM.load("char_lm.json"), LmConfig())
```

## Convert

```sh
python3 models/convert-muharaf-to-gguf.py \
  --checkpoint models/ctc_backbone/model.pt \
  --output muharaf-arabic-ocr-f16.gguf --fp16
# optional PyTorch <-> native parity check:
python3 models/convert-muharaf-to-gguf.py \
  --checkpoint models/ctc_backbone/model.pt --repo-dir . \
  --output muharaf-arabic-ocr-f16.gguf --fp16 \
  --parity-image tests/data/muharaf/short_line.png \
  --crispembed build/crispembed --parity-json parity.json
```

The converter folds eval BatchNorm into the preceding 3×3 convolutions,
keeps PyTorch Linear weights (`[out, in]` = ggml `[in, out]`) and conv OIHW
layout unchanged, keeps `head.weight`, the conv kernels and all 1-D tensors
F32 under `--fp16`, and writes the alphabet, dimensions, line height, width
stride/limit, pooling and decode metadata (`muharaf.*`, architecture
`muharaf`). Keeping the conv kernels F32 under `--fp16` matters: storing them
F16 drops near-cancelling intermediate GELU rows below the 0.999 per-row stage
gate (measured; logits were still fine). `crispembed-quantize` has a muharaf
arch guard that copies the 4-D conv kernels as-is so they are never flattened
to 2-D or quantized.

## Use

Engine id 31 (`--ocr-engine muharaf`, server engine 31,
`CRISPEMBED_OCR_ENGINE_MUHARAF`), requires `CRISPEMBED_MUHARAF_OCR=1` and a
line GGUF in `--ocr-rec` (DBNet supplies the crops). The recognizer is also
reached through the unified OCR model path (`-m muharaf-arabic-ocr-f16.gguf`
and registry aliases) and the C API (`crispembed_ocr_model_*`) by its GGUF
architecture `muharaf`. Engine id 30 is left reserved for the pending PyLaia
lane (HTR-08).

```sh
CRISPEMBED_MUHARAF_OCR=1 build/crispembed --ocr-pipeline page.png \
  --ocr-engine muharaf --ocr-rec muharaf-arabic-ocr-f16.gguf
build/crispembed -m muharaf-arabic-ocr-f16 --ocr line.png
build/test-muharaf muharaf-arabic-ocr-f16.gguf line.png --bench
```

`CRISPEMBED_MUHARAF_BENCH=1` prints preprocess/graph/decode timings to stderr
(`--bench` on `test-muharaf` prints the same). Registry aliases
`muharaf-arabic-ocr` (default, F16), `muharaf-arabic-ocr-f16` and
`muharaf-arabic-ocr-q8_0` resolve to the published files in
`cstr/muharaf-arabic-ocr-GGUF` and verify pinned SHA-256 digests before use.

## Published GGUFs

Publication receipt: `tests/results/muharaf/20261231/publish.json`.
`cstr/muharaf-arabic-ocr-GGUF` on Hugging Face, revision
`6f9554db6a931df8364c0d85fbfa941854638366` (public, MIT with `LICENSE`,
`UPSTREAM.md` and `manifest.json`). Built from `sdkv2/muharaf-arabic-ocr`
revision `e75d511257d6a0c0ffdede92308e8e022c79e1c5`
(`models/ctc_backbone/model.pt`, SHA-256
`12b0299b40e9d47d66a0d1b06c00631e2e7b33e41154e15aa05f0b21036a66c7`) with the
converter at commit `4220bd38f`:

```sh
python3 models/convert-muharaf-to-gguf.py --checkpoint models/ctc_backbone/model.pt \
  --output muharaf-arabic-ocr-f16.gguf --fp16
build/crispembed-quantize muharaf-arabic-ocr-f16.gguf muharaf-arabic-ocr-q8_0.gguf q8_0
```

| File | Recipe | Bytes | SHA-256 |
|---|---|---:|---|
| `muharaf-arabic-ocr-f16.gguf` | converter `--fp16` (conv + head F32, 1-D F32, matrices F16) | 10,528,448 | `ee5e1530c63ae26ea16665ec8dd9d8cafadf283b9cd6a62760d6f41125defb9d` |
| `muharaf-arabic-ocr-q8_0.gguf` | plain `crispembed-quantize ... q8_0` from F16 | 7,393,120 | `805edab190ae452ffc87663ee3244bc3ecf4b04982393d5b5493a08e74a57c15` |

Re-running the quantize command on the published F16 with a CPU Release build
reproduces the Q8_0 file byte-for-byte (SHA-256 verified). The files were
uploaded private, read back and hash-checked, then made public; the F32
conversion and reference archives are not published. Q8_0 was chosen over
Q6_K/4-bit because it kept all 11 stress lines and the 100-line panel CER
identical to F16. Receipt: `tests/results/muharaf/20261231/publish.json`.

## Evidence (31 December 2026, local CPU)

### Step-by-step parity with crispembed-diff

`tools/dump_muharaf_reference.py` runs the real published PyTorch checkpoint
through the upstream `CNNTransformerCTC` with forward hooks (and a wrapper on
each layer's real GELU activation), capturing 42 tensors: input canvas, the
four conv GELU stages and two max-pool stages, height-attention score/weights
and pooled sequence, projection, positional add, per-layer norm1/qkv/
attn-residual/norm2/ffn-gelu/ffn-linear/out, final norm and logits. The qkv
capture is the exact `F.linear(norm1, in_proj_weight, in_proj_bias)` of the
real `MultiheadAttention` weights (the q=k=v path of `_in_projection_packed`).
`tests/test_muharaf_diff.cpp` (`build/test-muharaf-diff model.gguf ref.gguf
line.png`) compares every native stage via `crispembed_diff::Ref`, checks
decoded text and logits argmax, and exits nonzero on any failure.

F32 GGUF on the real fixtures (`tests/results/muharaf/20261231/stage-parity-f32.txt`):
all 42 stages PASS at cos_min = cos_global = 1.0000000, norms identical;
max_abs grows from 3.8e-6 at stem0 to 2.4e-5 at the logits (rms 4.9e-6);
decoded text equals the PyTorch reference; 0/72 (short) and 0/384 (long)
argmax mismatches. A derivative fixture with resized width 290 (not a
multiple of 4, T=72) also passes all stages and 0/72 argmax. F16 GGUF
(`stage-parity-f16.txt`): all 42 stages PASS, logits cos_min 0.9999999,
max_abs 1.0e-2, 0/72 and 0/384 argmax, text identical.

Converter `--parity-image` on `short_line.png`: PyTorch text
`المنشيديق` = native text, steps 72, canvas 96×288, parameters 4,245,671.

### Quantization with crispembed-quantize

Built from the F16 GGUF, evaluated on 11 lines (the 3 real fixtures plus 8
synthetic Geeza Pro lines from `tools/render_muharaf_lines.py`; rendered text
is a quantization stress input, not a CER panel). Full data:
`tests/results/muharaf/20261231/quant-sweep.json`.

| Recipe | Size | Lines equal to ref | Logits argmax mismatches | logits cos_global min / mean | Stage rows below 0.999 |
|---|---:|---:|---:|---|---:|
| F32 | 16.98 MB | 11/11 | 0/1545 | 1.000000 / 1.000000 | 0 |
| F16 | 10.53 MB | 11/11 | 0/1545 | 1.000000 / 1.000000 | 0 |
| `q8_0` | 7.39 MB | 11/11 | 8/1545 | 0.999936 / 0.999964 | 0–10 per line |
| `q6_k` | 6.61 MB | 7/11 | 33/1545 | 0.999319 / 0.999698 | 9–22 per line |
| `q5_k` | 6.17 MB | 6/11 | 40/1545 | 0.999248 / 0.999454 | 22–23 per line |
| `q4_k` | 5.77 MB | 3/11 | 67/1545 | 0.996870 / 0.997969 | 32 per line |
| `q4_0` | 5.77 MB | 4/11 | 79/1545 | 0.996205 / 0.997359 | 32 per line |
| `iq4_nl` | 5.77 MB | 5/11 | 85/1545 | 0.995403 / 0.997475 | 32 per line |
| `q5_0` | 6.17 MB | 5/11 | 53/1545 | 0.998250 / 0.998995 | 22–26 per line |
| `q8_0` + `head=f32` + `proj=f32` + `qkv=f32` | 10.02 MB | 10/11 | 6/1545 | 0.999976 / 0.999985 | 0–5 per line |
| `q8_0` + `head=f32` | 7.52 MB | 11/11 | 9/1545 | 0.999939 / 0.999967 | 0–10 per line |
| `q8_0` + ffn up/down = F16 | 8.2 MB | 11/11 | 8/1545 | 0.999960 / 0.999975 | 0–9 per line |

Tensor precision audit: conv kernels (`stem.*`, 4 tensors) and the two
height-attention 1×1 convs stay F32 (4-D as-is); norm/bias vectors stay F32
(47 F32 tensors in every quantized file); `q8_0` has 18 Q8_0 matrices and
1 F16 tensor (`height_attention.score.0.weight` from the F16 conversion);
every linear natural row is 256/1024-aligned, so no k-quant fallback occurs.
Per-tensor sensitivity (single matrix to Q8_0, rest F32): `head.weight`
1/1545 argmax, `projection` 5, `attn.qkv` 2, `attn.out` 4, `ffn.up` 5,
`ffn.down` 4; restoring subsets did not beat plain `q8_0` on decoded-text
equality. Recommendation: publish F16 (lossless reference) and plain `q8_0`;
do not publish q6_k or any 4-bit recipe (decoded text changes on 4–8 of 11
stress lines). q8_0's 8 argmax flips are near-tie frames and do not change any
of the 11 decoded lines; the 100-line real panel below confirms identical CER.

### CER panel (Muharaf test, bounded 100 lines)

Public test split via `aamijar/muharaf-public` revision
`20f5f2864fd922d30a9620c45fe2bb3049c702ef` (`data/test-00000-of-00001.parquet`,
1,334 rows, CC-BY-NC-SA-4.0), rows **offset 0, length 100** (no cherry-picking;
manifest with row indices and image SHA-256 in
`tests/results/muharaf/20261231/cer-panel-manifest.json`). Normalization:
`raw` = model text vs dataset text; `norm` = NFC + tatweel U+0640 removed +
whitespace collapsed + strip (upstream `TextConfig` defaults); `norm_np` =
norm plus ASCII/Arabic punctuation removed. Decoder: greedy CTC (no LM/beam).
Results: `tests/results/muharaf/20261231/cer-panel.json`.

| Model | raw CER | raw WER | norm CER | norm WER | norm_np CER |
|---|---:|---:|---:|---:|---:|
| native F32 | 0.1713 | 0.5597 | 0.1709 | 0.5597 | 0.1704 |
| native F16 | 0.1710 | 0.5585 | 0.1707 | 0.5585 | 0.1702 |
| native Q8_0 | 0.1710 | 0.5621 | 0.1707 | 0.5621 | 0.1702 |
| upstream PyTorch | 0.1713 | 0.5597 | 0.1709 | — | — |

Native F32 matches the upstream PyTorch greedy text on 100/100 panel lines;
F16 differs on 1/100 by one character; Q8_0 differs from F32 on 29/100 lines
by small character edits but the aggregate CER is identical (0.1710). This
matches the upstream reported greedy backbone CER (~0.170 on the full 1,334
lines). It is a bounded 100-line panel, not the full split, and not a
comparison against Tesseract/Qari.

### Calibrated beam + 5-gram LM decoder evidence (2 January 2027)

Receipts: `tests/results/muharaf/20270102/lm-parity.json` and
`tests/results/muharaf/20270102/cer-panel-lm.json`.

Reference parity (`build/test-muharaf-lm` versus
`tools/muharaf_beam_lm_reference.py`, default config 0.2/0.1/0.6 sum, beam 25,
top-k 40):

- Deterministic 3×5 synthetic logits + order-3 tiny LM, five configurations
  (acoustic-only, calibrated, LM-dominant, length-bonus, one-frame): the C++
  self-test and Python reference agree bit-for-bit on text and score, including
  `ab / -1.8788878197397063` at the calibrated config.
- Committed real native F16 logits for `short_line.png` (72×166,
  `tests/data/muharaf/lm/short_line_logits.f32`, SHA-256 `5eb5e68e…`):
  greedy text `المنشيديق`; Python and C++ both give `المنشيديق` with the full
  upstream LM score `-42.52377428200346` and the derived min-LM score
  `-41.394295644112731` (text/score match at printed double precision).
- Scratch native long-line logits (384×166, `long_line.png`): Python and C++
  both give `في السنوات الجمس الاخيرة. ولهذا يجب ان نون المساحة المنصوص عليه`
  with score `-202.58069592945102`; greedy differs (`في:` and `الجمسى`).
- Decode timings on 4 threads (`test-muharaf --bench --lm`): short line T=72
  20.8 ms; long line T=384 168.6 ms. The panel CLI runner spawns one process per
  line and therefore also pays the JSON load per line; the in-process C API does
  not.

Bounded 100-line test panel (same rows/hashes as the 20261231 panel, F16 GGUF
`ee5e1530…`, upstream `char_lm.json` `267ff28a…`; greedy values from the
20261231 result, beam values from this run; reference/prediction text is not
stored in the committed receipt):

| Decoder (F16) | raw CER | raw WER | norm CER | norm WER | norm_np CER | exact |
|---|---:|---:|---:|---:|---:|---:|
| greedy CTC | 0.1710 | 0.5585 | 0.1707 | 0.5585 | 0.1702 | 5/100 |
| beam + char 5-gram LM | 0.1491 | 0.4824 | 0.1488 | 0.4824 | 0.1478 | 7/100 |

Char edits on raw text fall from 789 to 688 (58 lines improved, 11 worsened, 31
unchanged by raw edit count). This is a bounded 100-line panel with the
reconstructed decoder; the upstream headline 0.1416 is on the full 1,334-line
test split with the unpublished driver, so this is not a parity claim against
it. The neural char-LM rerank and risk reranker are not included.

`tests/test_muharaf.py` adds Python reference synthetic/formula/config checks,
the committed min-LM real-logit parity check, and conditional C++ parity checks
(`build/test-muharaf-lm`, plus `MUHARAF_CHAR_LM` for the full 10 MB JSON).
`test-muharaf-lm` runs the C++ synthetic cases model-free.

### Other checks

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_muharaf`): metadata, CTC single-character decode, UTF-8 byte
  length, confidence, RGB path, height-48 resize path (`T=26`), logits shape
  `w/4 x classes`, head bias signal. `build/test-paddle-sequence` passes.
- `build/test-muharaf` on F16 short line: `المنشيديق`, confidence 0.8896;
  long line: 0.9221. Timing (4 threads) on the 1536 px-wide long line:
  preprocess 1.5 ms, graph 281 ms, decode 0.3 ms.
- `tests/test_muharaf.py`: offline wiring checks (stage selector, registry
  rows and pinned hashes, converter/runtime/diff contracts, env docs, panel
  record, publication receipt).

## Open gates

- Hosted OCR consumer smoke (regression.yml full-cpu, run 53208973428, step 'OCR registry auto-download consumer smoke') covers
  `muharaf-arabic-ocr-q8_0`; the F16 aliases (`muharaf-arabic-ocr`,
  `muharaf-arabic-ocr-f16`) and a WASM/browser build remain open.
- The calibrated beam + character 5-gram LM (~0.1416 upstream) is ported as an
  opt-in reconstructed decoder (reference + native, parity-tested); the exact
  unpublished upstream driver is not available, so its byte parity and its full
  1,334-line test-split CER are not claimed. The neural char Transformer LM
  (`char_transformer_lm.pt`) N-best reranking and the 81-feature risk-aware
  reranker (~0.1331) remain open gates: their N-best/feature-extraction driver
  code is not shipped and was not guessed.
- The CER panel is the first 100 test lines (7.5% of 1,334); the new beam+LM
  comparison uses that bounded panel only, not the full split. No independent
  modern-scan panel, no comparison against Tesseract-LSTM `ara` or Qari 2B.
- The 4-bit/q6_k recipes were measured and are not recommended/published;
  any future 4-bit publication needs its own real-scan CER gate.
- Widths above 4096 px are rejected rather than resized (upstream has no clamp
  but the positional table ends at 8192 frames).
