# CrispEmbed v0.17.22

Patch release, 24 December 2026. Changes since [v0.17.21](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.21),
PRs #276-#349.

## Before you upgrade

- **ggml 1.0.** The bundled ggml libraries now have version 1 names, for example
  `libggml-base.so.1` instead of `libggml-base.so.0`. Replace all CrispEmbed and ggml
  libraries together, and update installers that list them by name.
- **Restricted licences are checked when a model loads.** PosFormer and Transcoda now refuse to
  load until their licence is accepted, like GOT-OCR2, LFM2-VL, TeleOCR, OXR and Jina OCR
  already did. Accept with `crispembed_accept_model_license(tag)` or
  `CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE=1`. `--accept-license` covers the download only.
  Restricted embedders, rerankers and GLiNER models, `hmer-hw`, `bttr-hw` and `surya-det` only
  print a warning in this release; `CRISPEMBED_ENFORCE_LICENSE_GATE=1` refuses them already.
- **Compute stored MPNet vectors again.** Every MPNet embedding was wrong in v0.17.21 and
  before, short texts most (see "Embeddings and entities" below). The model files are right and
  need no new download.
- **Texts with characters that a SentencePiece model does not know** (multilingual-e5, XLM-R and
  others) get slightly different vectors, now as in the original. `CRISPEMBED_SPM_FUSE_UNK=0`
  brings the former ones back. Vectors of other texts can differ in the last digits, because the
  CPU kernels are new.
- **Rust.** `deskew_consensus` is now a `DeskewConsensus` value (`true.into()` works), and
  `OcrStageSpec` and `OcrCleanupSpec` have new fields. End struct literals with
  `..Default::default()`.
- **Three more models ask for consent before the download.** `hmer-hw` and `bttr-hw` were listed as
  MIT, but their weights are CC BY-NC-SA 3.0: pass `--accept-license cc-by-nc-sa-3.0`. `surya-det`
  may not be used by companies above USD 5 million in revenue or funding, nor for products that
  compete with Datalab's: `--accept-license openrail-m`.
- The C API only gained functions and constants.

## New: split a page stack into documents

`pagecleave` finds where each document starts in one ordered stack of scanned pages
([#344](https://github.com/CrispStrobe/CrispEmbed/pull/344)). It is a native port of
[PageCleave](https://github.com/arbazsiddiqui/pagecleave) 1.0.2 (Apache-2.0) with a 1.3 MB model,
and works from the CLI (`--doc-split`), the C API, the HTTP server, Python, Rust, Dart and the
browser build, or as an optional last step of the OCR pipeline. It is off until you select a model.
On 1,204 page joins all feature values equal the upstream package and probabilities differ by at
most 1.1e-16. That shows the port is faithful; accuracy on your own scans is not measured here.
See [the guide](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/docs/doc-split.md).

## New: links between the words of two texts

Word alignment says which word of a translation belongs to which word of the original
([#348](https://github.com/CrispStrobe/CrispEmbed/pull/348)). It has the methods of awesome-align and
SimAlign, reads BERT, XLM-R, RoBERTa and MPNet encoders, and works from the CLI (`--align`), the
C API, Python, Rust and Dart. The option `window` keeps long paragraphs right. Three models
download by name: `awesome-align-co`, `philberta-word-alignment` and `ugarit-grc-alignment`. Links equal the
original Python code on 1,726 of 1,727 sentence pairs with awesome-align and on all 1,265 with
SimAlign. See [the guide](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/docs/word-alignment.md).

## New: vowel points and accents for Hebrew, Arabic and Ancient Greek

`--diacritize` adds vowel points and accents to Hebrew, Arabic and Ancient Greek text
([#347](https://github.com/CrispStrobe/CrispEmbed/pull/347)), also from C, Python, Rust and Dart. It
runs Nakdimon 2.0.0 and Ichkil 0.3.0 with the same labels as the originals on 117,907 characters.
Two models of our own are for the Hebrew of the Bible and the Mishnah, and for Ancient Greek, where
every grave is written as an acute. `--diacritize nakdimon`, `ichkil`, `older-hebrew-points` and
`ancient-greek-accents` download the models. Letters never change, and marks that are there stay.
See [the assessment](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/docs/diacritics.md).

## Embeddings and entities

- **MPNet:** a wrong end token and a missing position term are corrected. Cosine to the original
  on five texts was 0.19 to 0.9995 for `all-mpnet-base-v2` Q8_0 and is now 0.9996 or better.
- **Faster on x86-64 CPUs:** the quantized encoders we measured (Q8_0 and Q4_K) take 0.3 to 0.6 of
  the former time ([#349](https://github.com/CrispStrobe/CrispEmbed/pull/349)). On Linux, CPUs with
  VNNI gain most, through code that is chosen when the program runs; Windows has the AVX2 version.
  `CRISPEMBED_ENCODER_REPACK=0` restores the former path.
- **Entity positions** no longer shift after an unknown character or a removed accent, and entity
  extraction with RoBERTa-style models finds entities at all.

## Changed defaults

| Change | Restore the old behaviour |
|---|---|
| Text detection returns rotated boxes for tilted lines (PP-OCRv6 and DBNet) | `CRISPEMBED_OCR_DETECT_AXIS_BOXES=1` |
| PP-OCRv6 stages straighten a page when both skew detectors agree | `CRISPEMBED_PPOCRV6_DESKEW=0` |
| Vulkan picks the discrete GPU before an integrated one; LightOnOCR uses it | `CRISPEMBED_GPU_DEVICE=<name or index>` selects a device |
| Pages for the Qwen2-VL family, LightOnOCR and InternVL2 shrink to fit free GPU memory | `CRISPEMBED_VLM_FIT_MEMORY=0` |
| Generation stops after 200 tokens of a repeating loop | `CRISPEMBED_VLM_REPEAT_STOP=0` |
| GLM-OCR: 1-megapixel page cap, bicubic resize, plain greedy decoding | `CRISPEMBED_GLM_OCR_MAX_PIXELS=9633792`, `CRISPEMBED_GLM_OCR_TORCH_RESIZE=0`, `GLM_OCR_NO_REPEAT_NGRAM=3` |
| Older PaddleOCR-VL files interpolate vision positions like the original | `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=0` |
| InternVL2 1B and 2.5 2B use the original's resize, prompt and plain greedy decoding | `CRISPEMBED_INTERNVL2_PIL_RESIZE=0`, `CRISPEMBED_INTERNVL2_GREEDY=0`, and `CRISPEMBED_INTERNVL2_HERMES2_OCR_PROMPT=0` (1B) or `CRISPEMBED_INTERNVL25_2B_PROMPT=0` (2.5 2B) |
| Granite Vision uses the original's multi-tile image grid | `CRISPEMBED_GRANITE_ANYRES=0` |
| Qwen2.5-VL vision windows are computed one at a time | `CRISPEMBED_QWEN2VL_WINDOW_MASK=1` |
| OvisOCR2 shrinks images above its patch limit instead of rejecting them | `CRISPEMBED_OVISOCR2_NO_FIT=1` |
| Unlimited-OCR-2 uses the fast decoder for the shared-F16 Q8 file on CPU | `CRISPEMBED_UNLIMITED_OCR2_FAST=0` |
| `--biencoder` gives queries and documents their own prefix | `CRISPEMBED_BIENCODER_ROLES=0` |
| Nomic v2 gets its prefixes when loaded as a file | `CRISPEMBED_NOMIC_V2_PREFIX=0` |

These names now download a different file:

| Name | Now | Previous file |
|---|---|---|
| `granite-vision` | Q8_0 with F16 vision, 3.5 GB | `granite-vision-q8-legacy` |
| `granite-vision-q4k` | mixed Q4_K, 2.7 GB, experimental | `granite-vision-q4k-legacy` |
| `internvl2-2b` | Q8_0, 2.2 GB | `internvl2-2b-q4k-legacy` |
| `internvl2-1b` | Q8_0, 1.0 GB | `internvl2-1b-q4_k` |
| `firered-ocr` | corrected Q8_0 conversion, 2.3 GB | none; the old conversion had a tokenizer fault |

New names: `pagecleave`, `paddleocr-vl-1.8`, `firered-ocr-f16`, `granite-vision-f16`,
`internvl2-2b-f16` and `internvl2-2b-q4k`. `pplcnet-textline-ori` can now be downloaded.

## OCR results

- **Tilted and photographed pages:** character error of PP-OCRv6 tiny fell from 0.691 to 0.000 on
  the benchmark photo and from 0.651 to 0.000 on the skewed scan. Straightening costs about a
  second per page.
- **PaddleOCR-VL 1.8** is new. It stays below 3% character error on all six reference pages.
  Position interpolation improved 45 of 46 comparisons with the older files. The 1.6 Q4_K table
  got slightly worse and three form runs made more digit errors, so check amounts separately.
- **InternVL2.5 2B** went from 58.59% to 8.21% mean character error on six pages at Q8_0, and
  **InternVL2 1B** from 39.95% to 11.43% with the new default file and settings.
- **FireRed-OCR** decodes tables correctly and stops at its second end token.
- **PP-LCNet** text-line orientation and the **Heron** layout decoder now match their originals on
  the tested inputs.
- Oversized pages, failed allocations and failed OCR stages now return an error instead of
  crashing or reporting partial text as success.

## New options, off by default

- Continuous batching for PaddleOCR-VL in the library and server, with priority classes and memory
  feedback, and a document parser using PP-DocLayoutV4
  ([#324](https://github.com/CrispStrobe/CrispEmbed/pull/324), [#326](https://github.com/CrispStrobe/CrispEmbed/pull/326),
  [#329](https://github.com/CrispStrobe/CrispEmbed/pull/329)). GPU placement, load curves and
  independent page accuracy are still open.
- PPLX Decider models through the System One API, `CRISPEMBED_PPLX_DECIDER=1`
  ([#293](https://github.com/CrispStrobe/CrispEmbed/pull/293)).
- Faster matrix products in the browser, `CRISPEMBED_WASM_MATMUL=1`: 1.7x on one embedding model.
- Quantized or CPU-side KV cache (`CRISPEMBED_KV_QUANT`, `CRISPEMBED_KV_ON_CPU`) and recognition
  confidence for PP-OCRv6 (`CRISPEMBED_PPOCRV6_REC_CONFIDENCE=1`).

## Downloads

- New: `crispembed-linux-x86_64-vulkan.tar.gz`. It needs glibc 2.35 and the system Vulkan loader,
  and runs on the CPU when there is no Vulkan device.
- New: `crispembed-cuda-backend-windows-x86_64.zip` and `crispembed-cuda-backend-linux-x86_64.tar.gz`.
  They add CUDA to the CPU or Vulkan build of this same release through `crispembed_load_backends()`
  or `CRISPEMBED_BACKEND_PATH`, and need an NVIDIA driver R580 or newer
  ([#297](https://github.com/CrispStrobe/CrispEmbed/pull/297)).
- The Windows Vulkan build now starts on machines without a Vulkan loader.

All settings are in [the environment reference](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/docs/environment-variables.md),
measurements in [PERFORMANCE](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/PERFORMANCE.md) and the
[OCR report](https://github.com/CrispStrobe/CrispEmbed/blob/v0.17.22/docs/ocr-portfolio-status.md).
Nothing is published to pub.dev, crates.io or PyPI with this release.

[Full comparison since v0.17.21](https://github.com/CrispStrobe/CrispEmbed/compare/v0.17.21...v0.17.22).
