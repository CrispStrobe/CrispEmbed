# Medieval-data TrOCR medieval-script recognizers

[medieval-data/trocr-medieval-base](https://huggingface.co/medieval-data/trocr-medieval-base),
[-print](https://huggingface.co/medieval-data/trocr-medieval-print) and
[-textualis](https://huggingface.co/medieval-data/trocr-medieval-textualis)
(MIT on the HF cards; base model `microsoft/trocr-base-handwritten` MIT) are
TrOCR `VisionEncoderDecoderModel` fine-tunes for medieval Latin/French/Spanish
scripts, fine-tuned from the base checkpoint through
`medieval-data/trocr-medieval-latin-caroline` on CATMuS/medieval. This page
records the native CrispEmbed port through the existing TrOCR converter and
`src/math_ocr.cpp` runtime: no new engine id was needed, only metadata,
Pillow-bilinear preprocessing, UTF-8 robustness and a per-stage diff harness.

## Models

All three checkpoints share one architecture (480 tensors, 333,921,792
parameters, fp32 safetensors 1,335,747,032 B each); only the weights differ.

| Property | Value |
|---|---|
| Architecture | `general.architecture = trocr` — ViT-B encoder (12 layers, 768 hidden, 12 heads, 3072 FFN, patch 16, 384×384, `qkv_bias=false`, exact GELU, LayerNorm eps 1e-12) + TrOCR decoder (12 layers, 1024 d_model, 16 heads, 4096 FFN, learned positions 514, LayerNorm eps 1e-5, `scale_embedding=false`, embedding LayerNorm, GELU FFN) |
| Head | Tied `lm_head` via `dec.d.embed_tokens.weight` (50,265 × 1024) |
| Tokenizer | GPT-2/RoBERTa Byte-Level BPE, 50,265 tokens (`<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3, `<mask>`=50264); `trocr.byte_level_bpe=true`, `tokenizer.ggml.model=gpt2` |
| Special tokens | `decoder_start_token_id=0` (top-level config overrides decoder 2 and generation_config 2, matching upstream `model.generate`), `eos=2`, `pad=1`, `bos=0` |
| Preprocessing | `ViTImageProcessor`: RGB, resize to 384×384 with **PIL resample 2 = bilinear** (not bicubic), `/255`, normalize mean/std 0.5 (`encoder.rgb_input=true`, `encoder.resample=2`) |
| GGUF sizes | F16 669,301,280 B (638.3 MiB), F32 1,336,483,360 B; F16 keeps 1-D norms/biases F32 |
| Licence | MIT (HF card `license: mit`); base model `microsoft/trocr-base-handwritten` MIT; training data CATMuS/medieval CC-BY-4.0 (not redistributed) |
| Upstream revisions | base `2b54c9eba9966d12e7cfe9ac7f033648897d0561`; print `e15c028415041fd1d48f03ba48a2b2559b896191`; textualis `ac8495f9960fde66e3923e1334303469d4e9b3e1` |

The card usage (`model.generate(pixel_values)`) decodes greedily (the shipped
`generation_config.json` carries no beam settings) with `decoder_start_token_id`
taken from the top-level config (0). The native runtime mirrors that greedy
path, including its existing 3-token no-repeat guard; the reference dumper
validates the manual cached greedy loop against `model.generate` token-for-token.

## Converter changes

`models/convert-trocr-to-gguf.py` already converted these standard
VisionEncoderDecoderModel safetensors checkpoints (HTR-02) with the right
special-token precedence, tied-head deduplication and 50k Byte-Level BPE
tokenizer. This lane added only `encoder.resample` from
`preprocessor_config.json` (HF ViTImageProcessor default 3 = bicubic; these
cards ship `resample: 2` = bilinear). Without it the runtime used its
Pillow-bicubic path and the preprocessed canvas differed by up to 11/255 on
samples where bilinear and bicubic diverge. Older GGUFs without the key keep
the previous bicubic behaviour.

## Runtime changes

- `src/image_preprocess.cpp`: `resize_bilinear_pil_u8_hwc`, the same Pillow
  22-bit fixed-point, 8-bit-intermediate separable resampler as the existing
  bicubic path with Pillow's bilinear filter (support 1.0). Pinned against
  Pillow golden resizes in `tests/test_pil_resize.cpp` (5×5, 7×4, 16×16) and
  bit-exact on the committed parity fixtures.
- `src/math_ocr.cpp`: reads `encoder.resample` (2 selects the bilinear path,
  default 3 preserves the old behaviour); per-stage diff capture and
  `math_ocr_diff()`; UTF-8 sanitisation (`sanitize_utf8`, maximal-subpart
  replacement with U+FFFD) for byte-level BPE output so a rare sequence that
  splits a multi-byte glyph matches upstream `tokenizer.decode` instead of
  emitting invalid bytes. No new environment variable or engine id.
- `tests/test_trocr_diff.cpp` (`test-trocr-diff`) and
  `tools/dump_trocr_medieval_reference.py`: PyTorch `VisionEncoderDecoderModel`
  + `TrOCRProcessor` hooks capture `input_image`, `enc_embed`,
  `enc_layer_0..11`, `enc_output`, `cross_k/v_0..11`, and for every greedy
  step `step{s}_logits` and `step{s}_dec0..11`; `math_ocr_diff` compares every
  stage through `crispembed_diff::Ref` (cos_min ≥ 0.999 gate), decoded text,
  token sequence and raw-logits argmax, exiting nonzero on any failure.

## Convert and use

```sh
python3 models/convert-trocr-to-gguf.py \
  --model-dir trocr-medieval-print --output trocr-medieval-print-f16.gguf \
  --fp16 --name trocr-medieval-print --license MIT \
  --source https://huggingface.co/medieval-data/trocr-medieval-print
build/crispembed-quantize trocr-medieval-print-f16.gguf trocr-medieval-print-q8_0.gguf q8_0
MATH_OCR_FORCE_CPU=1 build/test-ocr-recognize trocr-medieval-print-f16.gguf line.png
build/test-trocr-diff trocr-medieval-print-f16.gguf ref.gguf line.png
```

The models are reached through the unified OCR model path (`-m
trocr-medieval-print-f16.gguf` or registry aliases) and the TrOCR runtime; the
line crop is supplied by the caller (DBNet or another detector). Registry
aliases `trocr-medieval-{base,print,textualis}` (F16 default),
`-f16` and `-q8_0` resolve the pinned Hugging Face URLs with SHA-256 pins in
`examples/cli/model_hashes.h`; see Published GGUFs below.

## Published GGUFs

Each model is published as its own repository, uploaded private, read back
(SHA-256 + byte size) before the public flip, and re-downloaded anonymously
afterwards; `publish-{base,print,textualis}.json` and the combined
`publish.json` hold the records, commands, upstream file hashes and readback
text. The F16 file is the reference conversion; Q8_0 is the only published
lossy recipe (see the sweep above) and re-quantizing the published F16 with a
CPU Release build reproduced it byte-for-byte.

| Model | Repository | Hub revision | f16 | q8_0 |
|---|---|---|---|---|
| base | [`cstr/trocr-medieval-base-GGUF`](https://huggingface.co/cstr/trocr-medieval-base-GGUF) | `5e3e90c7fcad2a62570e10f7b253aa94c1b23efe` | trocr-medieval-base-f16.gguf (669,301,280 B, `f7f8c9d7cdd587b6ed5ead573d91ef481e5e2822fc731470ba905c1da182bef3`) | trocr-medieval-base-q8_0.gguf (417,801,504 B, `d9b0c6beb6b5fff67eaf48028d4f4ce076031bc3f6991a9de1bb09e16f0a8fec`) |
| print | [`cstr/trocr-medieval-print-GGUF`](https://huggingface.co/cstr/trocr-medieval-print-GGUF) | `50ec3edbc4d76fbce3eac112f92f7d8badb7e611` | trocr-medieval-print-f16.gguf (669,301,280 B, `431102e77c799809527b36ddd935cd3ce85315f9fdedbdf89b396fc2cb4b3541`) | trocr-medieval-print-q8_0.gguf (417,801,504 B, `35f175feed90bd82643a917553d86530fe4ffe338634bbce37ac972e428cc4c5`) |
| textualis | [`cstr/trocr-medieval-textualis-GGUF`](https://huggingface.co/cstr/trocr-medieval-textualis-GGUF) | `611db8a96acd440be297b1f660ec675c0808f9cf` | trocr-medieval-textualis-f16.gguf (669,301,280 B, `9c4ba59ef52c805aa0e5764662685f2e58d099a30e75f8a203408ed8dcdb02e6`) | trocr-medieval-textualis-q8_0.gguf (417,801,504 B, `d61c8038529d621aa76aa106ac27a1a6d50d739e4d2689882870bd4f87440444`) |

Registry aliases added to `examples/cli/model_mgr.cpp` (pins in
`examples/cli/model_hashes.h`):

- `trocr-medieval-base` -> `trocr-medieval-base-f16.gguf`, `trocr-medieval-base-f16`, `trocr-medieval-base-q8_0`
- `trocr-medieval-print` -> `trocr-medieval-print-f16.gguf`, `trocr-medieval-print-f16`, `trocr-medieval-print-q8_0`
- `trocr-medieval-textualis` -> `trocr-medieval-textualis-f16.gguf`, `trocr-medieval-textualis-f16`, `trocr-medieval-textualis-q8_0`

Every repository also carries `README.md`, `LICENSE` (MIT), `NOTICE`
(medieval-data MIT + microsoft/trocr-base-handwritten MIT + CATMuS/medieval
CC-BY-4.0 attribution), `UPSTREAM.md` (upstream card + pinned architecture
facts) and `manifest.json` (upstream revision/file hashes, byte sizes, SHA-256).

## Evidence (1 January 2027, local CPU)

### Step-by-step parity with crispembed-diff

`tools/dump_trocr_medieval_reference.py` drives the real upstream
`transformers` 4.57.1 `VisionEncoderDecoderModel` + `TrOCRProcessor`
(torch 2.7.1, local model dirs) with forward hooks and a cached greedy loop
validated against `model.generate(num_beams=1, do_sample=False, use_cache=True)`.
`tests/test_trocr_diff.cpp` (`build/test-trocr-diff model.gguf ref.gguf
line.png`) compares every captured stage, decoded text, token IDs and logits
argmax and exits nonzero on any failure.

Committed fixture per model: `tests/data/trocr-medieval/<model>-panel000.png`
(lossless PNG conversion of CATMuS/medieval test line, metadata in
`fixture.json`). Full outputs:
`tests/results/trocr-medieval/20270101/stage-parity-{base,print,textualis}-{f32,f16}.txt`.

| Model | Precision | Stages (incl. input/cross/steps) | min cos_min | enc_output max_abs | logits max_abs | decoded / tokens / argmax |
|---|---|---:|---:|---:|---:|---|
| base | F32 | 221 | 1.0000000 | 1.888e-04 | 2.384e-05 | identical / identical / 0/14 |
| base | F16 | 221 | 0.9999761 | 3.363e-02 | 5.300e-03 | identical / identical / 0/14 |
| print | F32 | 169 | 1.0000000 | 3.061e-04 | 2.718e-05 | identical / identical / 0/10 |
| print | F16 | 169 | 0.9999594 | 7.953e-02 | 5.931e-03 | identical / identical / 0/10 |
| textualis | F32 | 208 | 1.0000000 | 4.220e-04 | 2.593e-05 | identical / identical / 0/13 |
| textualis | F16 | 208 | 0.9997663 | 1.056e-01 | 7.084e-03 | identical / identical / 0/13 |

All stage checks PASS with the 0.999 per-row gate in both precisions (F16 min cos_min
0.9997663 textualis cross_v_11; F32 min 1.0000000);
`input_image` is bit-exact (max_abs 0) on the committed PNG fixtures. Decoded
strings: base `roismes proudoins ⁊ de grant`, print
`Et si courte cheuision`, textualis `ie pooie estre en hardoir don so`.

### Quantization with crispembed-quantize

`crispembed-quantize` was run on each model's F16 GGUF (3 real CATMuS/medieval
test lines per model, lossless PNG conversions so the comparison is graph-only;
`tools/sweep_trocr_medieval_quant.py` driving `build/test-trocr-diff` against
the PyTorch reference archives). Committed JSON: `quant-sweep.json` (combined)
and `quant-sweep-{base,print,textualis}.json`. Acceptance per the quant
protocol uses decoded-text equality with the PyTorch reference on every line,
logits argmax mismatches over all greedy steps, and logits cos_global; the 0.999
per-row gate is the F32/F16 port gate and the lossy-recipe stage rows below 0.999
are recorded but do not accept a quantized artifact.

| Model | Recipe | Size | Lines equal | Argmax mismatches | logits cos_global min | Stage rows < 0.999 (per line) |
|---|---|---:|---:|---:|---:|---|
| base | `f32` | 1336.5 MB | 3/3 | 0/43 | 1.000000 | [0, 0, 0] |
| base | `f16` | 669.3 MB | 3/3 | 0/43 | 1.000000 | [0, 0, 0] |
| base | `q8_0` | 417.8 MB | 3/3 | 0/43 | 0.999455 | [28, 31, 27] |
| base | `q8_0_embed_f16` | 466.1 MB | 3/3 | 0/43 | 0.999762 | [28, 31, 27] |
| base | `q6_k` | 365.4 MB | 3/3 | 0/43 | 0.998255 | [37, 35, 30] |
| base | `q6_k_embed_f16` | 413.7 MB | 3/3 | 0/43 | 0.997686 | [36, 37, 30] |
| base | `q5_0` | 336.7 MB | 3/3 | 0/43 | 0.976842 | [82, 101, 67] |
| base | `q5_k` | 336.7 MB | 2/3 | 8/42 | 0.948218 | [66, 76, 127] |
| base | `q4_k` | 309.7 MB | 2/3 | 5/43 | 0.971639 | [176, 226, 137] |
| base | `q4_k_attn_q8` | 320.3 MB | 2/3 | 5/43 | 0.971742 | [167, 214, 117] |
| base | `q4_k_embed_f16` | 357.9 MB | 2/3 | 5/43 | 0.971694 | [178, 226, 138] |
| base | `q4_0` | 309.7 MB | 1/3 | 11/43 | 0.022633 | [198, 257, 159] |
| base | `iq4_nl` | 309.7 MB | 2/3 | 9/43 | 0.714220 | [183, 239, 155] |
| print | `f32` | 1336.5 MB | 3/3 | 0/30 | 1.000000 | [0, 0, 0] |
| print | `f16` | 669.3 MB | 3/3 | 0/30 | 1.000000 | [0, 0, 0] |
| print | `q8_0` | 417.8 MB | 3/3 | 0/30 | 0.999799 | [28, 28, 30] |
| print | `q8_0_embed_f16` | 466.1 MB | 2/3 | 1/30 | 0.995677 | [28, 28, 85] |
| print | `q6_k` | 365.4 MB | 2/3 | 8/29 | 0.169462 | [30, 30, 121] |
| print | `q6_k_embed_f16` | 413.7 MB | 2/3 | 1/30 | 0.942497 | [30, 30, 108] |
| print | `q5_0` | 336.7 MB | 2/3 | 1/30 | 0.994098 | [66, 68, 136] |
| print | `q5_k` | 336.7 MB | 3/3 | 0/30 | 0.996114 | [58, 64, 64] |
| print | `q4_k` | 309.7 MB | 2/3 | 8/29 | 0.173038 | [147, 141, 152] |
| print | `q4_k_attn_q8` | 320.3 MB | 2/3 | 8/29 | 0.162494 | [142, 133, 148] |
| print | `q4_k_embed_f16` | 357.9 MB | 2/3 | 8/29 | 0.167965 | [147, 141, 152] |
| print | `q4_0` | 309.7 MB | 1/3 | 9/29 | 0.183772 | [156, 145, 156] |
| print | `iq4_nl` | 309.7 MB | 2/3 | 8/29 | 0.187554 | [152, 141, 154] |
| textualis | `f32` | 1336.5 MB | 3/3 | 0/45 | 1.000000 | [0, 0, 0] |
| textualis | `f16` | 669.3 MB | 3/3 | 0/45 | 0.999999 | [0, 0, 0] |
| textualis | `q8_0` | 417.8 MB | 3/3 | 0/45 | 0.999738 | [30, 34, 30] |
| textualis | `q8_0_embed_f16` | 466.1 MB | 3/3 | 0/45 | 0.999587 | [30, 34, 30] |
| textualis | `q6_k` | 365.4 MB | 2/3 | 4/44 | -0.032687 | [34, 39, 73] |
| textualis | `q6_k_embed_f16` | 413.7 MB | 3/3 | 0/45 | 0.997961 | [34, 39, 34] |
| textualis | `q5_0` | 336.7 MB | 3/3 | 0/45 | 0.991761 | [109, 159, 119] |
| textualis | `q5_k` | 336.7 MB | 2/3 | 4/44 | -0.055231 | [80, 120, 115] |
| textualis | `q4_k` | 309.7 MB | 3/3 | 8/44 | -0.147258 | [193, 259, 193] |
| textualis | `q4_k_attn_q8` | 320.3 MB | 3/3 | 0/45 | 0.988113 | [187, 264, 186] |
| textualis | `q4_k_embed_f16` | 357.9 MB | 3/3 | 8/44 | -0.147185 | [193, 259, 193] |
| textualis | `q4_0` | 309.7 MB | 2/3 | 3/44 | 0.308406 | [198, 275, 186] |
| textualis | `iq4_nl` | 309.7 MB | 2/3 | 4/44 | -0.049718 | [197, 267, 183] |

Tensor precision audit (from the committed JSON, `gguf` reader): every lossy
file keeps 282 F32 tensors (all 1-D norms/biases plus the 3-D position/cls/pooler
tensors) and 40 F16 tensors (4-D patch convolution, embeddings and the ViT
FFN/dense weights that the quantizer's existing `.dense.` guard preserves);
`q8_0` quantizes 158 matrices (including 2 embedding tables as Q8_0), `q6_k`
writes 156 Q6_K + 2 Q8_0, and 4-bit recipes write 156 Q4_K/Q4_0/IQ4_NL/Q5_0 +
2 Q8_0. Every linear matrix `ne0` (768, 1024, 3072, 4096) is 256-aligned, so no
k-quant block fallback occurs. `tools/quantize.cpp` was not modified.

**Recommendation: publish F16 (default) and plain `q8_0` only.** `q8_0` is the
only lossy recipe that keeps 3/3 decoded lines identical to the PyTorch
reference and 0 argmax mismatches on all three models (logits cos_global min
0.999455 base, 0.999799 print, 0.999738 textualis) and is reproducible
byte-for-byte from the published F16 with `build/crispembed-quantize ... q8_0`.
`q6_k` kept 3/3 lines and 0/43 argmax on base (cos 0.998255) but flipped a line
on print (2/3, 8/29 argmax, cos 0.169462) and textualis (2/3, 4/44, cos
-0.032687); `q5_0`/`q5_k`/`q4_k`/`q4_0`/`iq4_nl` changed decoded text or argmax
on at least one model. Per-tensor overrides did not rescue them:
`dec.d.embed_tokens.weight=f16` did not improve argmax/line counts on base and
regressed print `q8_0` to 2/3 (1/30); `enc...attention.*=q8_0` on `q4_k` still
failed base/print (2/3, 5/43 and 2/3, 8/29) and only reached 3/3 + 0/45 on
textualis with cos 0.988113. No 4-bit or Q5/Q6_K file is published.

### CATMuS/medieval test CER/WER panel

`CATMuS/medieval` (CC-BY-4.0, revision
`e11965909ba89dea89476f665fc4d8541b0bf7a1`, config `default`, split `test`,
22,590 lines) read through the HF datasets-server `/filter` endpoint; the
models were trained on CATMuS train, so this split is held out. Samples:
print = `script_type='Print'` rows offset 0 length 60 (of 416); textualis =
`script_type='Textualis'` offset 0 length 60 (of 3,870); base = six scripts
(Textualis, Hybrida, Semihybrida, Cursiva, Humanistica, Praegothica), 10
rows each from offset 100 in each filter (60 lines). Exact row indices,
script labels, image SHA-256 and the CC-BY-4.0 reference lines are in
`tests/results/trocr-medieval/20270101/cer-panel-manifest-{base,print,textualis}.json`;
driver `tools/bench_trocr_medieval_panel.py` (F16 GGUF, greedy, 4 threads,
`build/test-ocr-recognize`). Normalization: `raw` = whitespace-collapsed
reference vs prediction; `norm` = NFKC + lowercase + whitespace collapse
(medieval glyphs ſ, combining tildes/macrons, ⁊ and ꝑ are preserved); CER/WER
are Levenshtein edits / reference chars or words. Full per-line records:
`cer-panel-{base,print,textualis}-f16.json`.

| Model | Lines | CER raw micro / macro | CER norm micro / macro | WER norm micro / macro | exact norm | seconds / line |
|---|---:|---:|---:|---:|---:|---:|
| base | 60 | 0.1819 / 0.1715 | 0.1810 / 0.1703 | 0.4811 / 0.4688 | 4/60 | 2.85 |
| print | 60 | 0.0852 / 0.0962 | 0.0835 / 0.0948 | 0.3417 / 0.4096 | 8/60 | 5.83 |
| textualis | 60 | 0.1356 / 0.1450 | 0.1320 / 0.1383 | 0.5108 / 0.5327 | 5/60 | 6.50 |

Base per-script norm CER: Semihybrida 0.0598, Hybrida 0.0844, Praegothica
0.1272, Textualis 0.1612, Cursiva 0.2230, Humanistica 0.3663 (10 lines each).
The print card reports CER 0.05; our bounded 60-line test panel with greedy
decoding measures 0.0852 raw / 0.0835 norm micro, consistent with a small
subset and a model whose card warns it was not formally tested.

### Other checks

- `tests/test_trocr_medieval.py`: synthetic Manicule/tridis-v2 layout cases
  (F32/F16, medieval UTF-8, RGB and kill-switches) plus offline wiring checks
  for the converter metadata, runtime, diff harness, results, publication
  records and registry pins.
- `build/test-pil-resize`: bicubic golden resizes plus three new Pillow
  bilinear goldens (`resample: 2`) pass.
- No new `CRISPEMBED_*` environment variables were added (the diff harness
  reuses the documented `MATH_OCR_DIFF_REF` hook).

## Open gates

- Hosted CI consumer/auto-download test of the published aliases has not run
  (local registry pin checks and anonymous Hub readback only); no WASM build.
- The panel is a bounded 60-line-per-model subset of the 22,590-line test
  split and scoring uses greedy decoding only; no comparison with upstream
  training-eval scripts, beam search or Tesseract/Qari baselines.
- Native decoding reads JPEGs through `stb_image`, whose IDCT differs ±1 from
  Pillow/libjpeg on occasional pixels; the committed parity/sweep fixtures are
  lossless PNGs so the stage harness isolates the model graph. A JPEG-decoder
  alignment panel is not done.
- Only `base`, `print` and `textualis` are converted/published; the other
  medieval-data scripts (semihybrida, castilian-hybrida, cursiva, humanistica,
  semitextualis, praegothica, latin-caroline) share the same architecture and
  converter path but were not converted in this lane.
- No 4-bit or Q6_K/Q5_K publication unless the sweep section above says
  otherwise; any lossy publication beyond the recommended recipe needs its own
  larger CER gate.
- The runtime's greedy decode applies a 3-token no-repeat guard (existing
  TrOCR behaviour) whereas the shipped `generation_config.json` has no
  no-repeat values; tokens matched upstream on every parity/sweep line, but
  the guard is not disabled per model.
