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
reached through the unified OCR model path (`-m waraqa-v1-f16.gguf` or its
registry alias) and the C API (`crispembed_ocr_model_*`) by its GGUF
architecture `waraqa`.

```sh
CRISPEMBED_WARAQA_OCR=1 build/crispembed --ocr-pipeline page.png \
  --ocr-engine waraqa --ocr-rec waraqa-v1-f16.gguf
build/crispembed -m waraqa-v1-f16 --ocr line.png
build/crispembed -m waraqa-v1-q6_k --ocr line.png
build/test-waraqa waraqa-v1-f16.gguf line.png --bench
```

`CRISPEMBED_WARAQA_BENCH=1` prints preprocess/graph/decode timings to stderr
(`--bench` on `test-waraqa` prints the same). Registry aliases `waraqa-v1`
(default, F16), `waraqa-v1-f16`, `waraqa-v1-q6_k` and `waraqa-v1-q8_0` resolve
to the published files, download them on demand into the model cache and verify
the pinned SHA-256 before use (refusing a mismatched payload); `--offline` or
`CRISPEMBED_OFFLINE=1` fails before downloading and names the expected cache
path. The exact URLs, source revision and digests are in
`tests/results/waraqa/20261231/publish.json`.

## Published GGUFs

`cstr/waraqa-v1-GGUF` on Hugging Face, revision
`4576dd702241ac12a2798625b6d1be7d503b165a` (public, Apache-2.0 with the upstream
`LICENSE`/`NOTICE`/`UPSTREAM.md` and a provenance card). Built from
`ieasybooks-org/waraqa` `models/v1.onnx` (revision
`e4832897906b6de6fdbe4245653031ddc70ede33`, SHA-256
`4b365feb518204c465543c94174d839234c07d3f00444d1ed9b7d963ee3b65d5`) with the
converter at commit `23e35cba1` (merged as `2e7cf7309`):

```sh
python3 models/convert-waraqa-to-gguf.py --onnx models/v1.onnx --output waraqa-v1-f16.gguf --fp16
build/crispembed-quantize waraqa-v1-f16.gguf waraqa-v1-q6_k.gguf q6_k
build/crispembed-quantize waraqa-v1-f16.gguf waraqa-v1-q8_0.gguf q8_0
```

| File | Recipe | Bytes | SHA-256 |
|---|---|---:|---|
| `waraqa-v1-f16.gguf` | converter `--fp16` (biases/norms F32) | 23,635,360 | `1b3fe9b757cadb7996ff38247fa87a16c5fac4dcf2d0a72159d4089c755821d2` |
| `waraqa-v1-q6_k.gguf` | plain `crispembed-quantize ... q6_k` from F16 | 12,280,544 | `9ce8cb38b79421045fed2b86b94e04ec5345cf785068613fe1e4eb3df4dd1a8c` |
| `waraqa-v1-q8_0.gguf` | plain `crispembed-quantize ... q8_0` from F16 | 13,232,864 | `a75689af86b134f382f572e6da9294d8fe94cb4fc162a4030cef1024dae22f58` |

Re-running both quantize commands on the published F16 file with a CPU Release
build of merged main reproduces the Q6_K and Q8_0 bytes byte-for-byte, and the
three files were read back from the Hub and hash-checked after upload (31
December 2026). The F32 conversion (`47.1 MB`) and the reference archive are
not published. The local online auto-download smoke on 31 December 2026
(`build/crispembed -m waraqa-v1`, `-m waraqa-v1-q6_k` and `-m waraqa-v1-q8_0`)
downloaded each file into `~/.cache/crispembed`, printed `Verifying SHA-256...`
and decoded `أبجدية عربية`.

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
convolutions at F16, and all norms, biases and `pos.weight.*` at F32. The
384/224-wide matrices are not multiples of the k-quant block size, so on `q6_k`
`attn.qkv`, `attn.out`, `ffn.up` and `head` fall back to Q8_0 while
`enc.blk.*.ffn.down` (ne0 1536) and `proj.weight` (ne0 1024) take Q6_K (the
published file has 7 Q6_K, 19 Q8_0, 8 F16, 70 F32 tensors); the earlier sweep
note that `proj` stays Q8_0 is corrected by the final tensor audit. Which
tensors need high precision: the output head is the most sensitive single
tensor (boosting it to Q8_0/F16 on a Q4_K base raises logits cos_global from
0.99949 to 0.99974 and cuts below-threshold rows from 15 to 10), then
`attn.qkv`; the 4-bit recipes still change 7-11 argmax decisions in 844 steps
even with those boosts, so 4-bit is not recommended as a default. Use `q6_k`
(12.3 MB, zero argmax mismatches, all stage rows pass on these nine lines) or
`q8_0` (13.2 MB). `q4_k` (7.9 MB) was later published as an optional small
recipe after the 185-line real-scan CER gate below (norm CER 0.0229 vs F16
0.0226); `q4_0` and `iq4_nl` remain unpublished.

### Other checks

- Synthetic GGUF contract cases in `tests/test_paddle_sequence.cpp`
  (`exercise_waraqa`): metadata, CTC single-character decode, UTF-8 byte length,
  confidence, RGB path, logits shape `ceil(W/4) x classes`, bidi conversion and
  LTR passthrough. `build/test-paddle-sequence` passes.
- `build/test-waraqa` on the F32 GGUF: `أبجدية عربية`, conf 0.9989728, visual
  `ةيبرع ةيدجبأ`; timing (4 threads) preprocess 0.33 ms, graph 33.2 ms,
  decode 0.09 ms.
- `tests/test_waraqa.py`: offline wiring checks (stage selector, registry
  entries and pinned hashes, converter/runtime/diff contracts, env docs).

## Real-scan Arabic print CER panel (1 January 2027)

Frozen panel `wikisource-arabic-print-3books-v1`: 185 line crops from nine
proofread `Page:` pages (namespace 104, quality level 3) of three Arabic
Wikisource books whose scanned PDFs are on Wikimedia Commons. Receipts are in
`tests/results/waraqa/20270101/` (`manifest.json`, `panel-summary.json`,
`cer-panel-{f16,q6_k,q8_0,q4_k,q4_0,iq4_nl}.json`, `cer-panel-tesseract-ara.json`,
`cer-panel-qari-0.2.2.1.json`, `cer-panel-qari-v0.3.json`, `publish-q4_k.json`); the 185
grayscale PNG crops are committed under `tests/data/waraqa-panel/`.

### Sources, revisions and licences

Every page's text is CC-BY-SA-4.0 (Arabic Wikisource); the Commons scan files
are public domain. Per-page `revid`, `pageid`, quality level, render URL and
render SHA-256 are in `manifest.json`.

| Book (Commons file) | Index | File licence | Selected pages (all quality 3, lines) |
|---|---|---|---|
| رياض الصالحين (دار الريان).pdf — al-Nawawi, دار الريان Cairo print, scan dated 1900 | فهرس:رياض الصالحين (دار الريان).pdf | Public domain, `PD-old-100` (author d. 1277) | 34 (22), 89 (22), 145 (23), 175 (21), 216 (21), 355 (21), 426 (22) = 152 lines |
| الآراء والمعتقدات (1926) - غوستاف لوبون.pdf — Gustave Le Bon, Arabic translation, 1926 Cairo print | فهرس:الآراء والمعتقدات (1926) - غوستاف لوبون.pdf | Public domain, `PD-two` (`PD-Egypt` + `PD-US-expired`) | 101 (25) = 25 lines |
| الأدب الصغير لابن المقفع.pdf — Ibn al-Muqaffaʿ, ed. Ahmad Zaki Pasha, 1911 Egypt print (AUB/ACO scan) | فهرس:الأدب الصغير لابن المقفع.pdf | Public domain, `PD-old-70-expired` | 50 (8) = 8 lines |

Text coverage of the 185 lines (15,506 characters): 8,566 Arabic letters, 3,886
tashkeel marks (U+064B..U+0652), 8 ornate Quranic brackets (﴿ ﴾), one dagger
alif (U+0670), 12 ﷺ ligatures, 162 Arabic-Indic digits, no Latin letters.
Rows carry fully vocalized classical hadith with Quran quotations (riyad),
modern unvocalized book print with punctuation and digits (araa) and a
low-contrast microfilm-style 1911 scan (adab). Small-high Quranic annotation
marks U+06D6..U+06ED happen not to occur in these pages.

### Cropping and pairing

Page renders are the 1280px Wikimedia PDF-page thumbnails (SHA-256 frozen in
the manifest). A horizontal-projection cropper normalises the background
(Gaussian blur sigma = 0.02 x width, diff > 28, 2x2 open, full-height dark
border bars whitened) and segments lines either at row-profile peaks/valleys
(`prominence` 0.03, valley cut capped at 0.62 x line pitch; riyad, araa) or with
a row-density threshold and 4-row gap merge (0.025 threshold, minimum band
height 0.028 x page height; the noisy adab scan). Each line is cropped to its
band, trimmed horizontally to columns holding more than 2% of band height ink
plus 8 px padding, and stored as grayscale PNG.

Ground truth is the rendered page text (`action=parse`, which resolves the
proofread templates — `{{خطأ}}` displays the printed wrong form) with lines
keeping at least five Arabic letters (ornaments, rules, page numbers dropped).
Bands are paired one-to-one with GT lines in reading order only when the band
count equals the GT line count and per-line checks pass: band height between
0.55x and 1.8x the median, non-space character count divided by band width
within 0.5x-2.0x the median, and uniform right margin (x1 standard deviation
<= 2% of width). Pages 216 and 426 also passed the count/height/width checks
but contain a centred chapter heading and indented definition lines, so the
margin rule was relaxed for them after Tesseract spot checks on six bands of
each confirmed the pairing. 19 tested pages were rejected and recorded with the
failing check in `manifest.json` (`rejected_pages`): mostly line-count
mismatches between detected bands and proofread line breaks (including riyad
174, where several printed lines carry two wikitext lines), plus width-ratio
and margin outliers. No page was selected by OCR accuracy.

### Normalisation variants

All variants are implemented in `tools/bench_waraqa_panel.py` and recorded in
the receipts: `raw` (NFC, whitespace collapsed, everything kept as printed);
`nfkc` (NFKC, Unicode format characters such as bidi marks removed);
`nfkc_nopunct` (also removes P* punctuation, keeps diacritics/Quranic marks);
`nfkc_nomarks` (also removes tashkeel U+064B..U+0652/U+0653..U+065F, tatweel
U+0640, U+0670, Quranic annotation U+0610..U+061A/U+06D6..U+06ED/U+08D3..U+08FF
and ornate brackets U+FD3E/U+FD3F); `nfkc_nomarks_nopunct` (nomarks plus P*
punctuation, the "norm" headline below); and
`nfkc_nomarks_nopunct_nospace` (all whitespace removed). CER is Levenshtein over
codepoints, WER over whitespace words; micro and macro (per-line mean) are both
reported, as are exact lines.

### Results (1 January 2027)

Waraqa runs used `build/test-waraqa <gguf> <crop> --bench` (4 threads, greedy
CTC; model SHA-256 checked against the published files:
`1b3fe9b7…821d2`, `9ce8cb38…1a8c`, `a75689af…2f58`). Tesseract-LSTM
`ara` is `/opt/homebrew/bin/tesseract` 5.5.2 with `-l ara --psm 13` (raw line)
on the identical crops. Qari 2B runs used a hosted Google Colab Tesla T4
(Colab session, `torch.float16`, greedy decoding, `max_new_tokens=2000`) via
`tools/bench_waraqa_panel_qari.py` and were scored on the same 185 lines with
`tools/bench_waraqa_panel.py --engine predictions`.

Qari models and revisions (all repos public, card metadata `license:
apache-2.0`; the cards also say the models follow Qwen2-VL licensing terms):

- `NAMAA-Space/Qari-OCR-0.2.2.1-VL-2B-Instruct` @`6a3fe1f00c3d358674b74d07f9d54764f84ac8f2`
  — PEFT LoRA adapter on `Qwen/Qwen2-VL-2B-Instruct` @`1860c46f12b7449d0f5b426a7474ab715342bc65`
  (bf16/fp16 weights, adapter merged; the saved adapter keys use the
  transformers 4.x `model.layers`/`visual` names, remapped to the installed
  transformers 5.24.1 `model.language_model.layers`/`model.visual` names before
  loading, 392 language + 256 visual LoRA keys, 0 missing).
- `NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct` @`dabe11e3990176858b26eacfef3ee16fff1d5970`
  — full Qwen2-VL 2B checkpoint.

Both used the prompt documented on the model cards verbatim ("Below is the
image of one page of a document, as well as some raw textual content that was
previously extracted for it. Just return the plain text representation of this
document as if you were reading it naturally. Do not hallucinate.") with the
card's chat template and `max_new_tokens=2000`. `Qari-OCR-0.1-VL-2B-Instruct`
was not run: the card disclaims tashkeel support and it is superseded by 0.2.2.1.

| Model | raw CER micro / macro | norm CER micro / macro | raw WER micro / macro | norm WER micro / macro | exact (norm) | mean ms/line |
|---|---|---|---|---|---|---|
| Waraqa v1 F16 | 0.0861 / 0.0926 | 0.0226 / 0.0229 | 0.3797 / 0.4001 | 0.0556 / 0.0601 | 121/185 | 1191 |
| Waraqa v1 `q6_k` | 0.0860 / 0.0926 | 0.0227 / 0.0230 | 0.3810 / 0.4012 | 0.0560 / 0.0606 | 120/185 | 1194 |
| Waraqa v1 `q8_0` | 0.0860 / 0.0923 | 0.0226 / 0.0229 | 0.3789 / 0.3971 | 0.0556 / 0.0601 | 121/185 | 208 |
| Tesseract-LSTM `ara` | 0.2420 / 0.2454 | 0.1383 / 0.1394 | 0.7040 / 0.7323 | 0.3402 / 0.3550 | 8/185 | 703 |
| Qari-OCR 0.2.2.1 VL-2B (T4) | 0.3479 / 0.3878 | 0.1907 / 0.1779 | 0.4977 / 0.5223 | 0.1690 / 0.1565 | 65/185 | 2957 |
| Qari-OCR v0.3 VL-2B (T4) | 0.9360 / 1.0126 | 0.8261 / 0.7833 | 0.8444 / 0.8178 | 0.6540 / 0.6197 | 0/185 | 4181 |

CER micro across every normalisation variant (WER micro in parentheses):

| Variant | F16 | `q6_k` | `q8_0` | Tesseract `ara` | Qari 0.2.2.1 | Qari v0.3 |
|---|---|---|---|---|---|---|
| raw | 0.0861 (0.3797) | 0.0860 (0.3810) | 0.0860 (0.3789) | 0.2420 (0.7040) | 0.3479 (0.4977) | 0.9360 (0.8444) |
| nfkc | 0.0743 (0.3594) | 0.0742 (0.3607) | 0.0742 (0.3586) | 0.2486 (0.7076) | 0.3455 (0.4973) | 0.9232 (0.8438) |
| nfkc_nopunct | 0.0652 (0.2742) | 0.0650 (0.2742) | 0.0651 (0.2737) | 0.2378 (0.6579) | 0.3436 (0.4047) | 0.8813 (0.8260) |
| nfkc_nomarks | 0.0388 (0.1704) | 0.0391 (0.1720) | 0.0388 (0.1695) | 0.1579 (0.4443) | 0.2043 (0.3031) | 0.8869 (0.6981) |
| nfkc_nomarks_nopunct | 0.0226 (0.0556) | 0.0227 (0.0560) | 0.0226 (0.0556) | 0.1383 (0.3402) | 0.1907 (0.1690) | 0.8261 (0.6540) |
| nfkc_nomarks_nopunct_nospace | 0.0227 (0.3243) | 0.0228 (0.3297) | 0.0227 (0.3243) | 0.1492 (0.9459) | 0.2159 (0.6270) | 0.9463 (1.0000) |

Per-book norm (`nfkc_nomarks_nopunct`) CER / WER and raw CER:

| Subset (lines) | F16 norm CER / WER (raw CER) | `q6_k` norm CER / WER (raw CER) | `q8_0` norm CER / WER (raw CER) | Tesseract norm CER / WER (raw CER) | Qari 0.2.2.1 norm CER / WER (raw CER) | Qari v0.3 norm CER / WER (raw CER) |
|---|---|---|---|---|---|---|
| riyad vocalized hadith (152) | 0.0218 / 0.0405 (0.0904) | 0.0219 / 0.0410 (0.0902) | 0.0218 / 0.0405 (0.0902) | 0.1235 / 0.2873 (0.2371) | 0.2172 / 0.1674 (0.2387) | 0.8882 / 0.6803 (0.9939) |
| araa modern print (25) | 0.0291 / 0.1401 (0.0374) | 0.0291 / 0.1401 (0.0380) | 0.0291 / 0.1401 (0.0380) | 0.1169 / 0.4459 (0.1311) | 0.0818 / 0.2038 (1.2580) | 0.5336 / 0.5318 (0.6191) |
| adab 1911 microfilm scan (8) | 0.0124 / 0.0769 (0.1363) | 0.0124 / 0.0769 (0.1382) | 0.0124 / 0.0769 (0.1382) | 0.6615 / 1.3385 (0.7294) | 0.0093 / 0.0462 (0.1075) | 0.5963 / 0.4923 (0.5202) |

Observations and limits:

- On these 185 real-scan lines the three Waraqa recipes are within 0.0001 CER of
  each other (14/185 hypotheses differ F16 vs `q6_k`, 10/185 F16 vs `q8_0`);
  `q6_k` misses one line that F16/`q8_0` read exactly. A 4-bit gate was run
  separately on the same 185 lines (below): `q4_k` normalised CER 0.0229
  (exact 118/185), `q4_0` 0.0229 (117/185), `iq4_nl` 0.0233 (117/185) against
  F16 0.0226 (121/185); `q4_k` is published, `q4_0` and `iq4_nl` are not.
- 4-bit gate receipts: `cer-panel-q4_k.json`, `cer-panel-q4_0.json`,
  `cer-panel-iq4_nl.json`. Raw CER is 0.0869/0.0871/0.0869 (F16 0.0861);
  `q4_k` reproduces byte-for-byte from the published F16
  (`eefaa3a0…`, 7,881,440 B) and was uploaded private → SHA-256 readback →
  public → anonymous readback at `cstr/waraqa-v1-GGUF` revision
  `396c526824f4e2b4c202c8ed1a35a2a766577039` (`publish-q4_k.json`), with
  registry alias `waraqa-v1-q4_k` pinned to that revision.
- Raw CER is dominated by tashkeel/Quranic-mark placement and punctuation;
  stripping marks and punctuation (`norm`) moves F16 from 0.0861 to 0.0226 and
  Tesseract from 0.2420 to 0.1383. Tesseract emits bidi format characters, so
  its `nfkc` CER is slightly above its raw CER.
- The 8-line adab subset is a noisy 1911 microfilm scan; it carries
  diacritics-heavy classical prose but is too small to rank models alone.
- Timings are wall-clock observations, not a controlled speed comparison:
  the F16 and `q6_k` sweeps ran while other work shared the host (1191/1194 ms
  per line mean, maxima 10.2/26.2 s), whereas `q8_0` ran idle (208 ms mean).
  Each Waraqa line spawns a fresh `test-waraqa` process (model load included in
  wall time, excluded from `total_ms`). Tesseract's 703 ms per line includes
  process start-up on every crop. Qari timings are single-line sequential
  greedy generation from one loaded model on a hosted T4, excluding model
  download/load; the means (2.96 s and 4.18 s) and maxima (~70 s) include the
  degenerate 2000-token lines described below.
- The panel is small (nine pages, three books, one modern book and one scan per
  classical book), uses greedy CTC without an LM for Waraqa and single-line
  `--psm 13` without LM tuning for Tesseract, and crops lines with a projection
  heuristic rather than DBNet. It is a first frozen real-scan panel, not a
  general quality claim, and it is not hosted CI.
- Qari 2B was measured on hosted Colab T4 (1 January 2027, same 185 crops and
  same variants; per-line predictions, timings and model revisions in
  `cer-panel-qari-0.2.2.1.json` and `cer-panel-qari-v0.3.json`).
  `Qari-OCR-0.2.2.1-VL-2B-Instruct` (the best-fitting public Qari for this
  vocalized panel) reached norm CER 0.1907 / macro 0.1779, WER 0.1690 / 0.1565,
  65/185 exact lines, raw CER 0.3479 (macro 0.3878), mean 2.96 s/line on T4. It
  beats Tesseract on WER and exact lines and is excellent on the 8-line adab
  scan (norm CER 0.0093, 5/8 exact), but is far behind Waraqa on norm CER
  (0.0226) and fails on much of the vocalized riyad hadith (0.2172; the model
  substitutes the ﷺ ligature with corrupted words such as `بَكَّةٍ`, drops four
  lines to empty output, and twice degenerated to the 2000-token cap: one line
  of repeated digits and one of repeated tatweel, 70 s each). The v0.3 card's
  newer repo is a structural/markdown model: its output carries `<p>`, `<b>`,
  `<i>`, `<u>`, `<h2>` tags on all 185 lines, so the frozen variants score
  tag-inclusive text at norm CER 0.8261 / raw 0.9360 with 0 exact lines
  (three 2000-token degenerations); stripping HTML tags is only an exploratory
  diagnostic (norm CER 0.2686, 58 exact) and is not a receipt variant. Both
  Qari cards were trained on synthetic digital-font pages rather than real
  scans, and the cards list full-page input and limited fonts as limitations;
  the measured 2B runs are not better than the 11.8M Waraqa CTC model on this
  panel. `Qari-OCR-0.1-VL-2B-Instruct` was not run (superseded and its card
  disclaims tashkeel support).

## Extended real-scan Arabic print CER panel (1 January 2027)

Second frozen panel `wikisource-arabic-print-extended-v2`: 548 line crops from 29
proofread/validated `Page:` pages (namespace 104, quality level 3 or 4) of four
Arabic Wikisource books whose scanned PDFs are hosted on Wikimedia Commons /
ar.wikisource. It is **book-disjoint** from the original 185-line panel above
(`wikisource-arabic-print-3books-v1`, kept untouched as its frozen receipt; zero
shared pages, zero shared books). Receipts are in
`tests/results/waraqa/20270101-v2/` (`manifest.json`, `panel-summary.json`,
`cer-panel-{f16,q6_k,q8_0,q4_k}.json`, `cer-panel-tesseract-ara.json`); the 548
grayscale PNG crops are committed under `tests/data/waraqa-panel-v2/`.

### Sources, revisions and licences

Every page's text is CC-BY-SA-4.0 (Arabic Wikisource); every scan file is public
domain per its ar.wikisource file page (`license_short=Public domain`; templates
and categories recorded per source in `manifest.json`). Per-page `revid`,
`pageid`, quality level, 1280px render URL and render SHA-256 are frozen in the
manifest, as are the source file SHA-1 and timestamp.

| Book (scan file), author, edition | Index | File licence | Selected pages (all quality 3/4, lines) |
|---|---|---|---|
| الروم في سياستهم وحضارتهم ودينهم وثقافتهم وصلاتهم بالعرب (1951) ج.1.pdf — أسد رستم (Asad Rustum), الروم في سياستهم وحضارتهم ودينهم وثقافتهم وصلاتهم بالعرب, ج.1; دار المكشوف 1951 Arabic print, vol. 1 (ar.wikisource local scan) | فهرس:الروم في سياستهم وحضارتهم ودينهم وثقافتهم وصلاتهم بالعرب (1951) ج.1.pdf | Public domain (ar.wikisource file metadata license_short=Public domain; categories PD-Lebanon) | 71, 77, 81, 85, 86, 90, 91, 92 = 173 lines |
| دمعة وابتسامة (1914) - جبران خليل جبران.pdf — جبران خليل جبران (Khalil Gibran), دمعة وابتسامة, New York 1914; 1914 New York Arabic print (ar.wikisource local scan, Internet Archive source) | فهرس:دمعة وابتسامة (1914) - جبران خليل جبران.pdf | Public domain (ar.wikisource file metadata license_short=Public domain; categories PD-US-expired; Internet Archive abookoftearsmirt00gibr) | 21, 26, 37, 47, 51, 56, 121, 153 = 90 lines |
| مذكراتي عن الثورة العربية الكبرى.pdf — أحمد قدري (Ahmad Qadri), مذكراتي عن الثورة العربية الكبرى, مطبعة ابن زيدون دمشق 1956; 1956 Damascus Arabic print (ar.wikisource local scan) | فهرس:مذكراتي عن الثورة العربية الكبرى.pdf | Public domain (ar.wikisource file metadata license_short=Public domain; category PD-Syria) | 13, 15, 46, 51, 54, 55, 56, 57, 58, 63, 64 = 240 lines |
| التيجان في ملوك حمير.pdf — وهب بن منبه (attributed), التيجان في ملوك حمير; Arabic print of التيجان في ملوك حمير (ar.wikisource local scan, Internet Archive source; 1928 edition category) | فهرس:التيجان في ملوك حمير.pdf | Public domain (ar.wikisource file metadata license_short=Public domain; categories PD Old / PD-scan (PD-old-70); 1928 book; Internet Archive Al-tijanFiMulukHimyar) | 60, 69 = 45 lines |

Text coverage of the 548 lines (32,223 characters): 25,481 Arabic
letters, 355 tashkeel marks (U+064B..U+0652), 2 tatweel,
137 Arabic-Indic digits, 0 Latin letters, no ornate Quranic
brackets, no dagger alif, no ﷺ ligature and **no small-high Quranic annotation marks
U+06D6..U+06ED**. 503 of 548 lines are modern unvocalized print (rum, mudh, damaa;
punctuation, parentheses and dates) and 45 are lightly vocalized classical prose
(tijan). Latin text occurs only in Latin-only footnote lines of rum, which the
`>=5 Arabic letters` GT rule drops.

### U+06D6..U+06ED coverage: census and why the panel has none

The original panel's open gate asked for pages carrying small-high Quranic
annotation marks. A full census of ar.wikisource namespace 104 was run:

- CirrusSearch `insource:/[U+06D6..U+06ED]/` returned 108 `Page:` pages; 38 of them
  are quality 3/4, spread over about 25 books, with 1,178 U+06D6..U+06ED marks in
  their rendered GT. The dense carrier is `المقدمة الآجرومية (1283 هـ).pdf`
  (1866 Alger print, 20 quality-3 pages, 1,043 marks; vocalized matn with Quran
  verses and وقف marks).
- The `{{قرآن}}` template expands through `Module:Quran|ayat` and can inject
  marks into rendered GT even when the wikitext has none. `insource:"{{قرآن"` gives
  376 `Page:` pages in 115 books; among quality 3/4 template pages only four tijan
  pages and one page of `السلام العالمي والإسلام (1951) - سيد قطب.pdf` (quality 1)
  add marks.
- None of the quality-3/4 mark pages passed the pairing gate; the rejections are
  geometric, not OCR tests. In the Ajurrumiyya, the print has marginal
  gloss/page-number/rule bands and headings or short lines that the proofread text
  merges or splits, so the detected band count differs from the GT line count on
  every page (e.g. page 12: 16 bands vs 14 GT lines; Waraqa `q8_0` reads the body
  lines, but two proofread lines sit in one detected band and the three top bands
  cover one heading line). The Tijan mark pages 293/326/337 (21/21/22 GT lines,
  5/14/2 marks) have Quran-verse GT wrapped over 155-353-character lines. The
  remaining quality-3/4 mark pages (مصطلح التاريخ, آثار البلاد وأخبار العباد,
  لغة الجرائد, محاضرات في تاريخ الدولة العباسية) have paragraph-wrapped GT;
  السلام العالمي والإسلام p7 (58 marks) and the other mark pages of these books are
  quality 1 and ineligible. Pages that were rendered and tested are listed in
  `rejected_pages` (246 entries); the rest were checked on rendered wikitext only.
  No page was selected by OCR accuracy.

The consequence is explicit: on this source, quality-3/4 proofread pages with
U+06D6..U+06ED marks do not have line-per-print transcriptions, so the U+06D6..U+06ED
gate stays open; meeting it needs a different scan/GT source or a transcription
convention that preserves those lines.

### Cropping and pairing

Page renders are the 1280px Wikimedia PDF-page thumbnails (SHA-256 frozen). The
cropper normalises the background (Gaussian blur sigma = 0.02 x width, diff > 28,
2x2 open, full-height dark border bars whitened) and segments lines at row-profile
peaks (`prominence` 0.03, valley cut capped at 0.62 x line pitch). Differences from
the original panel, needed for modern prose with running heads and indents:

- at most one marginal band at the top and one at the bottom are dropped when
  separated from the text block by more than 2.0x the median line gap (running
  heads and page numbers that are not GT lines); the dropped side is recorded per
  page;
- right-margin uniformity is checked over flush lines only: paragraph first lines
  indented more than 3% of page width and centred headings (short line, band
  centre within 4% of page centre, narrower band) are exempted; both exemption
  lists are stored per page;
- band count must still equal the rendered-GT line count (lines with >=5 Arabic
  letters), non-space chars divided by band width must stay within 0.5-2.0x the
  median and band heights within 0.55-1.8x the median;
- every accepted page was verified by Tesseract `ara` spot checks on up to five
  bands (first/25%/50%/75%/last): the paired GT line had to score a lower
  normalised CER than its immediate neighbours on at least 4 of 5 spots. Three
  pages that passed geometry failed this check (mudh 31 and 52 at 3/5, mudh 62 at
  2/5) and were rejected; two tested tijan pages (48, 49) turned out to be quality
  1 and were rejected for quality.

275 candidate pages were rendered, cropped and evaluated for this panel; 29 passed
and 246 are recorded in `manifest.json` `rejected_pages` with the failing check
(192 line-count mismatches between detected bands and GT lines, 22 chars/width
outliers, 22 right-margin/indent outliers, 3 band-height outliers, 3 spot-check
failures, 2 quality<3, 1 render error, 1 page that passed all checks but was
omitted to keep the panel inside its line target). Further candidate pages were
probed on wikitext only because their rendered GT is paragraph-wrapped rather than
line-per-print-line (for example تاريخ الفلسفة اليونانية (1936), طريق الهجرتين
(1375هـ), الآراء والمعتقدات (1926) new pages, مرآة الحسناء (1872) and الأمثال
العامية); they are not part of the 275 evaluated renders.

### Results (1 January 2027)

Waraqa runs used `build/test-waraqa <gguf> <crop> --bench` (4 threads, greedy CTC)
with the same local GGUFs as the original panel; Tesseract-LSTM `ara` is
`/opt/homebrew/bin/tesseract` 5.5.2 `-l ara --psm 13` on the identical crops. Qari
2B was **not** run on this panel (open gate). Headline `norm` is
`nfkc_nomarks_nopunct`, `raw` keeps everything:

| Model | raw CER micro / macro | norm CER micro / macro | raw WER micro / macro | norm WER micro / macro | exact (norm) | mean ms/line |
|---|---|---|---|---|---|---|
| Waraqa v1 F16 | 0.0605 / 0.0633 | 0.0374 / 0.0399 | 0.3064 / 0.3128 | 0.1835 / 0.1841 | 126/548 | 265 |
| Waraqa v1 `q6_k` | 0.0603 / 0.0632 | 0.0372 / 0.0397 | 0.3050 / 0.3116 | 0.1823 / 0.1831 | 127/548 | 111 |
| Waraqa v1 `q8_0` | 0.0604 / 0.0633 | 0.0372 / 0.0397 | 0.3062 / 0.3125 | 0.1825 / 0.1830 | 128/548 | 147 |
| Waraqa v1 `q4_k` | 0.0611 / 0.0640 | 0.0381 / 0.0404 | 0.3068 / 0.3146 | 0.1860 / 0.1870 | 123/548 | 149 |
| Tesseract-LSTM `ara` | 0.2601 / 0.2686 | 0.2307 / 0.2382 | 0.6755 / 0.6850 | 0.5929 / 0.5981 | 5/548 | 113 |

CER micro across every normalisation variant (WER micro in parentheses):

| Variant | F16 | `q6_k` | `q8_0` | `q4_k` | Tesseract `ara` |
|---|---|---|---|---|---|
| raw | 0.0605 (0.3064) | 0.0603 (0.3050) | 0.0604 (0.3062) | 0.0611 (0.3068) | 0.2601 (0.6755) |
| nfkc | 0.0605 (0.3064) | 0.0603 (0.3050) | 0.0604 (0.3062) | 0.0611 (0.3068) | 0.2542 (0.6748) |
| nfkc_nopunct | 0.0497 (0.2182) | 0.0495 (0.2168) | 0.0496 (0.2172) | 0.0505 (0.2209) | 0.2402 (0.6122) |
| nfkc_nomarks | 0.0488 (0.2746) | 0.0486 (0.2734) | 0.0486 (0.2744) | 0.0493 (0.2751) | 0.2455 (0.6582) |
| nfkc_nomarks_nopunct | 0.0374 (0.1835) | 0.0372 (0.1823) | 0.0372 (0.1825) | 0.0381 (0.1860) | 0.2307 (0.5929) |
| nfkc_nomarks_nopunct_nospace | 0.0397 (0.7591) | 0.0394 (0.7555) | 0.0395 (0.7555) | 0.0405 (0.7646) | 0.2443 (0.9891) |

Per-book norm (`nfkc_nomarks_nopunct`) CER / WER and raw CER:

| Subset (lines) | F16 norm CER / WER (raw CER) | `q6_k` norm CER / WER (raw CER) | `q8_0` norm CER / WER (raw CER) | `q4_k` norm CER / WER (raw CER) | Tesseract norm CER / WER (raw CER) |
|---|---|---|---|---|---|
| rum الروم 1951 modern print (173) | 0.0432 / 0.2179 (0.0834) | 0.0432 / 0.2179 (0.0832) | 0.0430 / 0.2168 (0.0832) | 0.0437 / 0.2179 (0.0839) | 0.1195 / 0.4574 (0.1589) |
| mudh مذكراتي 1956 modern print (240) | 0.0284 / 0.1319 (0.0416) | 0.0279 / 0.1293 (0.0411) | 0.0281 / 0.1304 (0.0416) | 0.0292 / 0.1358 (0.0415) | 0.3434 / 0.6910 (0.3693) |
| damaa دمعة وابتسامة 1914 modern print (90) | 0.0214 / 0.0964 (0.0433) | 0.0214 / 0.0964 (0.0441) | 0.0211 / 0.0949 (0.0430) | 0.0208 / 0.0949 (0.0459) | 0.1135 / 0.4232 (0.1518) |
| tijan التيجان classical print (45) | 0.0849 / 0.4230 (0.0937) | 0.0849 / 0.4230 (0.0937) | 0.0852 / 0.4249 (0.0940) | 0.0875 / 0.4323 (0.0956) | 0.2282 / 0.7922 (0.2366) |

Observations and limits:

- The extended panel is harder than the original 185-line panel: F16 norm CER rises
  from 0.0226 to 0.0374 and raw CER from 0.0861 to
  0.0605, exact norm lines fall from 121/185 (65%) to
  126/548 (23%). The panel is 92% modern unvocalized
  prose (different typography, punctuation, digits and line breaks) where the
  original was 82% fully vocalized hadith.
- Recipe spread on these 548 lines: `q6_k`, `q8_0` and `q4_k` stay within 0.0007
  norm CER of F16 (`q6_k` 0.0372, `q8_0` 0.0372, `q4_k` 0.0381 vs F16 0.0374; norm
  exact 127/128/123/126 of 548). F16 vs `q6_k` hypotheses differ on 36/548 lines,
  F16 vs `q8_0` on 23/548, F16 vs `q4_k` on 141/548. No
  recipe is uniformly ahead on this panel; `q4_k` is 0.0007 norm CER behind F16 and
  drops 3 exact lines. Tesseract-LSTM `ara` is far behind on both raw
  and norm CER and on WER, as on the original panel (norm CER 0.2307, 5/548 exact).
- Tashkeel coverage is much lower than in the original panel (355 marks, mostly in
  tijan and the few vocalized words of rum/mudh); raw CER therefore tracks norm CER
  more closely (0.060 vs 0.037 for F16) than on the vocalized riyad panel. Tesseract
  drops from raw CER 0.2601 to 0.2542 under `nfkc` here (format characters removed)
  but stays above 0.23 in every variant.
- Timings are single-run wall-clock observations on the local Apple Silicon CPU
  (4 threads, a fresh `test-waraqa` process per line: model load included in wall
  time, excluded from `total_ms`; Tesseract includes process start-up). The F16 mean
  is 265 ms/line (max 1.0 s), so this run was not
  contended, unlike the WARAQA-02 timings; they are still not a controlled speed
  comparison.
- The panel remains a projection-cropped, greedy-CTC single-line reading task with
  no language model and no hosted CI; it has no Arabic answer-key for Latin footnote
  lines. Qari 2B, `q4_0` and `iq4_nl` were not run on these 548 lines.

## Quranic annotation mark benchmark (U+06D6..U+06ED, 2 January 2027)

WARAQA-06 closes the mark-evidence gap with a bounded real-source re-check
(negative) and a frozen **synthetic minimal-pair** benchmark; no real-scan
marks panel was frozen. Receipts are in `tests/results/waraqa/20270101-marks/`
(`manifest.json`, `panel-summary.json`, `real-source-search.json`,
`cer-panel-{f16,q6_k,q8_0,q4_k,tesseract-ara}.json`) and the 100 PNGs are
under `tests/data/waraqa-panel-marks/`. The builder/renderer is
`tools/build_waraqa_marks_panel.py`; `tools/bench_waraqa_panel.py` now records
mark-presence metrics and `by_variant` subsets. The panel is **synthetic** and
must not be reported as real-scan provenance.

### Bounded real-source re-check (negative)

A fresh ar.wikisource.org CirrusSearch query on 2 January 2027
(`insource:/[ۖ-ۭ]/`, namespace 104) returned 108 `Page:` pages: quality 1 = 35,
quality 3 = 59, quality 4 = 14, i.e. 73 quality-3/4 pages across 27 books with
1,463 wikitext U+06D6..U+06ED marks. (The WARAQA-05 census note recorded 38
quality-3/4 pages and 1,178 rendered-GT marks; the fresh wikitext count is
broader and includes low-mark prose pages. Both censuses find no line-pairable
page.) The dense carriers are the 21 quality-3 pages of
`المقدمة الآجرومية (1283 هـ).pdf`, the two quality-3 pages of
`التوراة (مخطوطة 1353م).pdf`, and the transcribed tijan pages already rejected
in the WARAQA-05 panel.

Specimen geometry check (rendered GT lines from `action=parse`; projection
bands from a probe on the 1280px page render):

| Page | revid | quality | GT lines | GT U+06D6..U+06ED | projection bands | pairing gate |
|---|---|---:|---:|---:|---:|---|
| صفحة:التوراة (مخطوطة 1353م).pdf/415 | 606548 | 3 | 14 | 103 | 11 | count mismatch |
| صفحة:التوراة (مخطوطة 1353م).pdf/424 | 606549 | 3 | 12 | 83 | 14 | count mismatch; GT line 7 is 202 chars and wraps two print lines |
| صفحة:المقدمة الآجرومية (1283 هـ).pdf/12 | 608348 | 3 | 14 | 56 | 9 | count mismatch |
| صفحة:المقدمة الآجرومية (1283 هـ).pdf/13 | 618963 | 3 | 14 | 63 | 12 | count mismatch |
| صفحة:المقدمة الآجرومية (1283 هـ).pdf/14 | 608491 | 3 | 13 | 66 | 12 | count mismatch |

The Ajurrumiyya print has marginal gloss/heading/short-line breaks that the
proofread GT does not follow; the Torah pages include an unprinted proofread
header notice and wrapped GT lines. All 246 rejected pages of the WARAQA-05
render/crop pass remain recorded in `tests/results/waraqa/20270101-v2/manifest.json`;
no page was selected by OCR accuracy.

Quran editions and open datasets were also checked within the bounded search:
Wikimedia Commons `File:Madinah Mushaf.pdf` is a public-domain **digital
typeset** Mushaf (547 pages, no line-level GT, not a scan); `Sheople3/data-quran`
is CC BY-NC-ND 4.0 (NC/ND excluded, text only); `hazemIII/Quran-OCR-data` is
CC BY-ND 4.0 (ND excluded, extracted Madina-Mushaf lines, not an independently
licensed scan); Tanzil Quran text is CC BY 3.0 with a "CHANGING IT IS NOT
ALLOWED" term (no derivatives, text only); the Kaggle/EUDL candidates had no
verified open scan+line-GT licence. Queries, candidates and reasons are in
`real-source-search.json`. **Outcome: no clean bounded real-scanned line-for-line
pairing exists in the checked sources; the real-scan U+06D6..U+06ED gate stays
open.**

### Synthetic minimal-pair panel

`tests/results/waraqa/20270101-marks/manifest.json` freezes
`synthetic-quranic-marks-minimal-pairs-v1`:

- **GT provenance:** 50 clean base lines from the two frozen real-scan panels
  (20 from `wikisource-arabic-print-3books-v1`: 5 riyad, 10 araa, 5 adab;
  30 from `wikisource-arabic-print-extended-v2`: 8 rum, 9 mudh, 7 damaa,
  6 tijan). Each base keeps its source manifest, page title, pageid, revid,
  quality, source crop SHA-256 and CC-BY-SA-4.0 attribution; base texts contain
  no U+06D6..U+06ED.
- **Rows:** 100 PNGs = 50 `clean` pairs + 50 `marked` pairs, rendered with
  Pillow 12.2.0 + Geeza Pro Regular 40 px through the raqm-less
  `arabic_reshaper` (3.1.0, `delete_harakat=False`, `shift_harakat_position=False`)
  + `python-bidi` path, white 255 / ink 0, padding 20, ink-crop margin 8.
- **Insertion rule (deterministic):** four marks per marked line, ordered
  sequence MARKS[(4*i + j) % 24] for base line i and slot j, where MARKS is
  U+06D6..U+06ED ascending; the four target words are the Arabic-block runs at
  `floor((j + 0.5) * n_words / 4)` (n_words >= 4); a mark is appended
  immediately after the last Arabic character of the target run (before
  punctuation/whitespace), never inside a word, so raqm-less letter joining is
  unchanged. Total 200 insertions; each of the 24 marks occurs 8 or 9 times
  (`coverage.marks_by_codepoint` records the exact per-mark counts). Clean and
  marked lines differ only by those insertions.
- **Glyph verification:** fixed-canvas Pillow pixel diff (`كتاب` vs
  `كتاب`+mark) plus font cmap check: **all 24 marks drawable in Geeza Pro**
  (pixel diff 19-1,439 px, 24/24 cmap present; `undrawable_marks = []`).
  SF Arabic also has 24/24 cmap and pixel diff; `ArialHB.ttc` lacks all 24
  codepoints in its cmap (24/24 undrawable there, fallback glyph not used), so
  Geeza Pro is the chosen scoring font. No chosen mark is undrawable.
- **Waraqa alphabet coverage:** the published F16 alphabet has 223 classes and
  covers only 7 of the 24 marks: U+06DD, U+06DE, U+06DF, U+06E1, U+06E5,
  U+06E6, U+06E9. The other 17 (U+06D6..U+06DC, U+06E0, U+06E2..U+06E4,
  U+06E7, U+06E8, U+06EA..U+06ED) are absent from the model alphabet and
  cannot be emitted; `manifest.json` and `panel-summary.json` record this
  explicitly.

### Results (2 January 2027, local CPU)

Waraqa ran `build/test-waraqa <gguf> <crop> --bench` (4 threads, greedy CTC,
model SHA-256 checked against the published files) and Tesseract-LSTM `ara`
5.5.2 with `--psm 13` on the identical 100 PNGs. Headline `norm` is
`nfkc_nomarks_nopunct`; `raw` keeps marks; clean/marked are the 50-line subsets.

| Model | raw CER micro / macro | norm CER micro / macro | raw WER micro / macro | norm WER micro / macro | exact raw / norm | clean raw CER | marked raw CER | marks emitted / deleted | all-marks lines | mean ms/line |
|---|---|---|---|---|---|---|---|---|---|---|
| Waraqa v1 F16 | 0.0526 / 0.0523 | 0.0138 / 0.0116 | 0.2624 / 0.2769 | 0.0400 / 0.0371 | 27 / 73 | 0.0175 (27 exact) | 0.0854 (0 exact) | 0/200 / 200/200 | 0/50 | 654 |
| Waraqa v1 `q6_k` | 0.0524 / 0.0522 | 0.0138 / 0.0116 | 0.2624 / 0.2769 | 0.0400 / 0.0371 | 27 / 73 | 0.0175 (27) | 0.0851 (0) | 0/200 / 200/200 | 0/50 | 911 |
| Waraqa v1 `q8_0` | 0.0524 / 0.0522 | 0.0138 / 0.0116 | 0.2624 / 0.2769 | 0.0400 / 0.0371 | 27 / 73 | 0.0175 (27) | 0.0851 (0) | 0/200 / 200/200 | 0/50 | 726 |
| Waraqa v1 `q4_k` | 0.0535 / 0.0533 | 0.0138 / 0.0116 | 0.2642 / 0.2776 | 0.0400 / 0.0370 | 26 / 72 | 0.0182 (26) | 0.0866 (0) | 0/200 / 200/200 | 0/50 | 1356 |
| Tesseract-LSTM `ara` | 0.0992 / 0.0980 | 0.0352 / 0.0361 | 0.3128 / 0.3434 | 0.1106 / 0.1160 | 19 / 35 | 0.0639 (19) | 0.1323 (0) | 0/200 / 200/200 | 0/50 | 232 |

CER micro across every normalisation variant (keep-marks variants `raw`,
`nfkc`, `nfkc_nopunct`; strip-marks variants `nfkc_nomarks*`):

| Variant | F16 | `q6_k` | `q8_0` | `q4_k` | Tesseract `ara` |
|---|---|---|---|---|---|
| raw (keeps marks) | 0.0526 | 0.0524 | 0.0524 | 0.0535 | 0.0992 |
| nfkc (keeps marks, removes Cf) | 0.0567 | 0.0565 | 0.0565 | 0.0576 | 0.1015 |
| nfkc_nopunct (keeps marks) | 0.0556 | 0.0555 | 0.0555 | 0.0564 | 0.0983 |
| nfkc_nomarks (strips marks) | 0.0220 | 0.0222 | 0.0222 | 0.0220 | 0.0423 |
| nfkc_nomarks_nopunct (norm) | 0.0138 | 0.0138 | 0.0138 | 0.0138 | 0.0352 |
| nfkc_nomarks_nopunct_nospace | 0.0141 | 0.0141 | 0.0141 | 0.0141 | 0.0405 |

Mark-presence metrics (scope U+06D6..U+06ED on raw/NFC text; mark-sensitive
alignment emits/deletes/substitutes reference marks; emitted = matched same
codepoint, deleted = reference mark aligned to a gap, inserted = extra
hypothesis mark):

| Model | reference marks | hypothesis marks | matched | deleted | substituted | inserted | emitted fraction | deleted fraction | lines with all marks emitted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Waraqa v1 F16 | 200 | 0 | 0 | 200 | 0 | 0 | 0.0000 | 1.0000 | 0/50 |
| Waraqa v1 `q6_k` | 200 | 0 | 0 | 200 | 0 | 0 | 0.0000 | 1.0000 | 0/50 |
| Waraqa v1 `q8_0` | 200 | 0 | 0 | 200 | 0 | 0 | 0.0000 | 1.0000 | 0/50 |
| Waraqa v1 `q4_k` | 200 | 0 | 0 | 200 | 0 | 0 | 0.0000 | 1.0000 | 0/50 |
| Tesseract-LSTM `ara` | 200 | 0 | 0 | 200 | 0 | 0 | 0.0000 | 1.0000 | 0/50 |

Observations and limits:

- On the synthetic minimal pairs the Waraqa recipes read the clean lines
  essentially as well as the real-panel typography (`clean` raw CER 0.0175,
  27/50 raw exact) but **drop every inserted mark**: marked raw CER rises to
  0.0854-0.0866 and marked raw exact falls to 0/50, while strip-marks `norm`
  CER stays at 0.0129 clean / 0.0147 marked (F16). The four Waraqa recipes
  agree on the mark outcome (0/200 emitted, 200/200 deleted); Tesseract
  behaves the same (0/200 emitted), and is much worse on the base text
  (norm CER 0.0352 vs 0.0138).
- The model alphabet has only 7/24 marks, so at most 7 codepoints could be
  emitted at all; the 17 missing codepoints cannot be scored as model
  recognition successes or failures. Per-mark inserted counts and alphabet
  membership are in the manifest/summary; none of the 24 was emitted by any
  engine on these renders.
- This is a **synthetic font benchmark**, not a real-scan result: Geeza Pro 40
  px with a raqm-less reshaper, 50 base lines, marks appended at word ends by a
  deterministic rule rather than full Quranic orthography, and single-layout
  greedy decoding without LM. It isolates mark retention from the base reading
  but does not establish real-scan mark accuracy. The real-scan
  U+06D6..U+06ED gate therefore remains open.
- Timings are wall-clock observations including process start-up on a shared
  MacBook; the `q4_k` and `q6_k` sweeps were contended (1,356/911 ms per line)
  and are not a controlled speed comparison. Raw `nfkc` CER is above raw
  because NFKC compatibility decomposition of ligatures (e.g. ﷺ) lengthens
  some references while removing Cf marks; the strip-marks variants are the
  reading-quality comparison.

## Open gates

- WASM decode is now verified headlessly: Build WASM run 53274192655 (step
  `Node line-model decode smoke (Waraqa + HeOCR v1.4)`) loads Waraqa v1 Q8_0
  through `wasm_ocr_init` and decodes `tests/data/waraqa_arabic_line_crop.png`
  as `أبجدية عربية` (no browser UI demo test yet). Hosted OCR consumer smoke
  (regression.yml dispatch run 53275545112 full-cpu, step `OCR registry
  auto-download consumer smoke`, 2 tests OK in 19.1 s) covers `waraqa-v1` (F16
  default), `waraqa-v1-f16`, `waraqa-v1-q4_k`, `waraqa-v1-q6_k` and
  `waraqa-v1-q8_0`. The F16/Q6_K/Q8_0 GGUFs are published with pinned digests
  (plus `q4_k` at the later revision `396c5268` above).
- Page-level evaluation with DBNet is now measured ([docs/page-pipeline-eval.md](page-pipeline-eval.md)): on 12 frozen pages the detector emits 923 regions for 248 GT lines and page norm CER is 0.7138 vs 0.0446 on the same pages' line crops. Over-segmentation/reading order, not line recognition, is the blocker; no line merging is implemented yet.
- No WASM/browser build yet. The F16/Q6_K/Q8_0 GGUFs are published with pinned
  digests (plus `q4_k` at the later revision `396c5268` above). Hosted OCR
  consumer smoke (regression.yml full-cpu, run 53208973428, step 'OCR registry auto-download consumer smoke') covers `waraqa-v1-q4_k`,
  `waraqa-v1-q6_k` and `waraqa-v1-q8_0`; the default `waraqa-v1` F16 alias was
  verified by the earlier local online smoke and Hub readback but is not yet in
  the hosted consumer step.
- The 185-line real-scan panel above measures Waraqa F16/`q6_k`/`q8_0` against
  Tesseract-LSTM `ara` and Qari-OCR 0.2.2.1 / v0.3 VL-2B; it is small. The
  4-bit gate measured `q4_k`/`q4_0`/`iq4_nl` on those lines (see above; `q4_k`
  published). The extended 548-line panel (`wikisource-arabic-print-extended-v2`,
  29 pages of four different books, 92% modern unvocalized print with punctuation
  and digits, book-disjoint from the original three books) now measures F16,
  `q6_k`, `q8_0`, `q4_k` and Tesseract-LSTM `ara` locally. Still open on that
  panel: small-high Quranic annotation marks U+06D6..U+06ED are absent (the census
  and rejection reasons are in its section; no quality-3/4 page pairs line for
  line). WARAQA-06's bounded re-check again found no clean real line-for-line
  mark pairing (`real-source-search.json`), so the real-scan mark gate stays
  open; the synthetic minimal-pair panel measures mark retention on Geeza Pro
  renders (0/200 marks emitted by every Waraqa recipe and Tesseract) but is not
  a real-scan result. Qari 2B and `q4_0`/`iq4_nl` were not run on it, and a
  named-book held-out split is only book-disjoint between v1 and v2 (no
  training uses either panel). Qari v0.1, other Qwen2-VL prompts/recipes
  (e.g. max-token caps or repetition penalty), and Qari on the marks panel
  were not measured.
- The upstream page helper (line cropping, gentle contrast normalization) is not
  part of this recognizer; callers supply the line crop (DBNet or BLLA). The
  panel uses a committed projection cropper, not the DBNet pipeline.
- v1-int8 ONNX conversion and multi-line batching remain open; `q4_k` is published,
  `q4_0`/`iq4_nl` and multi-line batching remain unpublished/open.
