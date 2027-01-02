# Environment variables

Single reference for every runtime environment variable CrispEmbed reads. The
curated sections below explain the variables that matter for normal use and for
the recently added engines; the **full inventory** at the bottom is generated
from the source by [`tools/list_env_vars.py`](../tools/list_env_vars.py) and is
checked in CI by [`tests/test_env_vars_documented.py`](../tests/test_env_vars_documented.py),
which fails when a `CRISPEMBED_*` variable read by code is missing from this file
or when the generated block is stale.

Adding a variable: read it through `core_env::on()` (default-off gate),
`core_env::explicitly_off()` (default-on gate with `=0` opt-out) or
`core_env::value()` (path/int/string; empty counts as unset) from
`src/core/env_gate.h`, add a sentence to the matching curated section if users
need it, then run `python tools/list_env_vars.py --write`. See the
[contribution checklist](contributing.md).

## Semantics

The explicit PCS step diagnostic adds default-off `PCS_STEP_CAPTURE` and its
fresh output directory `PCS_STEP_CAPTURE_PATH`. Default-off `PCS_STEP_REPLAY`
requires capture and an explicit `PCS_STEP_REPLAY_REF` archive; it feeds
independent reference values between observed operators for error attribution.
These variables exist only in generated test builds, do not select production
paths, and do not establish composed quality. See the
[matched-operator contract](pcs-step-diff.md).

The explicit test-only `punct-ab-capture` target uses default-off
`PCS_GATE_CAPTURE` (`core_env::on`) and the output file path
`PCS_GATE_CAPTURE_PATH`. These are unavailable in production builds. See the
[PCS source audit](pcs-casing-source-audit.md) for its uncompiled status and
future capture/neutrality requirements; no ordinary gate is changed.

Document cleanup correctness and binary PDF storage are enabled by default.
Ruled-photo perspective rectification is explicitly requested with cleanup
`deskew_consensus=2`, or enabled for diagnostics with
`CRISPEMBED_SCAN_RULE_GEOMETRY=1`. It fits bounded horizontal/vertical line
families and retains the full frame. Weak, sparse or excessive geometry falls
back to the existing consensus rotation; ordinary mode 1 stays unchanged.
`CRISPEMBED_SCAN_CENTERED_WHITEN=0` replays the old trailing morphological
window; `CRISPEMBED_SCAN_PRESERVE_RULES=0` replays median despeckling that can
erase one-pixel lines. `CRISPEMBED_PDF_PACK_BINARY=0` retains 8-bit RGB PDF
rasters instead of lossless, row-aligned 1-bit DeviceGray for images containing
only opaque black/white after alpha compositing. All three accept the false
spellings below and retain the former paths for paired checks. Packing never
thresholds grayscale or color pixels. The bounded deskew gate remains opt-in.

| Kind | Reader | Unset | `=` (empty) | `=0` / `false` / `off` / `no` | Any other non-empty value |
|---|---|---|---|---|---|
| `on` | `core_env::on` | off | off | off | on |
| `off` | `core_env::explicitly_off` | **on** (default) | on (default) | off | on |
| `value` | `core_env::value` / getenv + parse | built-in default | built-in default (`core_env::value`) | parsed | parsed |

Off words match exactly, without trimming, and are ASCII case-insensitive.
`core_env::value` lives in `src/core/env_value.h`. Raw presence truth tests (`getenv(X) != nullptr`,
`if (getenv(X))`, `!getenv(X)`), for which `X=0` meant *on*, were all converted
on 2 November 2026 (131 variables; defaults unchanged, only explicit
`=0`/empty changed meaning). `tests/test_env_vars_documented.py`
fails on any new one (`python tools/list_env_vars.py --presence` lists them);
deliberate exceptions go in its `PRESENCE_ALLOWLIST` with a reason.
Status values in the
inventory: *production default (opt-out)*, *default-off experimental / opt-in*,
*debug* (dumps, timing, bench, trace output), *tuning / config* (value knobs) and
*internal* (written by the CLI/orchestrator, not a user knob).

## Core, threads, backends, model registry

| Variable | Default | Meaning |
|---|---|---|
| `CRISPEMBED_FORCE_CPU` | unset | Force the CPU backend for the main embedding context (also honoured by GLiNER). |
| `CRISPEMBED_SHARED_GPU_BACKEND` | off | Share one GPU backend between contexts. |
| `CRISPEMBED_GPU_PREF_CPU_LEGACY` | unset | Restore the legacy CPU-preference rule for GPU backend selection. |
| `CRISPEMBED_BACKEND_PATH` | unset | CLI and server load ggml backend modules from a file or directory before loading a model. See `crispembed_load_backends`. |
| `CRISPEMBED_GPU_DEVICE` | unset | Pick the GPU device by name (`Vulkan1`, `CUDA0`, case-insensitive) or by zero-based index over the registered GPU/iGPU devices. Unset: a discrete GPU wins over an integrated one, then the device with the most memory. `GGML_VK_VISIBLE_DEVICES` still limits which Vulkan devices exist. |
| `CRISPEMBED_METAL_RESIDENCY`, `CRISPEMBED_METAL_PIPELINE_CACHE_MAX_MB` | unset | Metal residency-set and pipeline-cache tuning. |
| `CRISPEMBED_CONV2D_GEMM`, `CRISPEMBED_CONV2D_MK`, `CRISPEMBED_CONV2D_THREADS`, `CRISPEMBED_CONV1X1_FAST`, `CRISPEMBED_CONVDW_FAST` | unset | Shared CPU convolution kernels (`src/core/cpu_ops.h`): GEMM path, micro-kernel, thread count. |
| `CRISPEMBED_RAM_GUARD`, `CRISPEMBED_RAM_GUARD_AVAILABLE_MB` | unset | Pre-load memory guard mode and the available-memory override. |
| `CRISPEMBED_OCR_POOL_SIZE` | unset | Number of pooled OCR contexts. |
| `CRISPEMBED_CACHE_DIR` | platform cache | Model cache directory (also set by CLI `--cache-dir`). |
| `CRISPEMBED_OFFLINE` | off | Never download; resolve only cached models (also honours `HF_HUB_OFFLINE`). |
| `CRISPEMBED_ALLOW_UNPINNED_MODEL` | unset | One-off override that lets a registry URL without a SHA-256 pin download. |
| `CRISPEMBED_ACCEPT_LICENSE`, `CRISPEMBED_ACCEPT_*_LICENSE`, `CRISPEMBED_ACCEPT_BIOMETRIC` | unset | Explicit licence / biometric acknowledgements required by specific models. |
| `CRISPEMBED_STRICT_HPARAMS`, `CRISPEMBED_ARCH_HPARAMS`, `CRISPEMBED_GGUF_REPARSE` | unset | GGUF metadata strictness and re-parse controls. |
| `CRISPEMBED_SERVER_RERANK_RAW_SCORES` | off | `/v1/rerank` emits raw logits instead of `sigmoid(logit)`. |
| `CRISPEMBED_SERVER_USAGE_TOKENS` | on | `=0` restores the historical `0` / text-count token usage on `/v1/embeddings` and `/api/embed`; the default reports the observed tokenizer ids. |
| `CRISPEMBED_SERVER_METRICS` | off | `GET /metrics` (Prometheus): running/waiting/in-flight requests, admitted/rejected/completed, request seconds, reported tokens. |
| `CRISPEMBED_SERVER_MAX_INFLIGHT` | unset (uncapped) | POST requests beyond N in flight get `429` before touching a model; `0`, empty or junk = uncapped. |
| `CRISPEMBED_SERVER_RETRY_AFTER` | unset | Seconds to send as `Retry-After` on those 429s; unset = no header. |
| `CRISPEMBED_SERVER_OPENAI_CHAT` | off | `POST /v1/chat/completions` + `GET /v1/models` for the `--ocr` model (one base64 data-URL image per request). |
| `CRISPEMBED_SERVER_MAX_IMAGE_BYTES` | 64 MiB | Decoded image size limit for `/v1/chat/completions`. |
| `CRISPEMBED_SERVER_LEGACY_JSON` | unset | Legacy server JSON shape. |
| `CRISPEMBED_LIB` (Python/examples), `CRISPEMBED_SYS_LIB_DIR` (Rust build) | unset | Location of the native library. |

## Embeddings and tokenizers

| Variable | Default | Meaning |
|---|---|---|
| `CRISPEMBED_ENCODER_PACKED`, `CRISPEMBED_ENCODER_PACK_MAXTOK`, `CRISPEMBED_ENCODER_4D`, `CRISPEMBED_ENCODER_4D_GROUP`, `CRISPEMBED_ENCODER_NO_SWA` | unset | Encoder batching layout (packed sequences, 4-D attention) and sliding-window override. |
| `CRISPEMBED_ENCODER_REPACK` | encoder default on x86-64, CANINE opt-in | Packs supported quantized projection matrices for ggml CPU kernels. `=0` uses the ordinary layout. `=1` also enables the experimental Q8_0 path for `crispembed-salamanca-canine` on CPUs with an eligible kernel. |
| `CRISPEMBED_DECODER_PREFIX_CACHE` | unset | Decoder-embedding prompt-prefix KV cache. |
| `CRISPEMBED_EMBED_RAW_NORM`, `CRISPEMBED_DECODER_EMBED_RAW_NORM` | unset | Print the pre-normalisation norm (debug). |
| `CRISPEMBED_SPARSE_KEEP_SPECIAL` | off | Keep special tokens in SPLADE/BGE-M3 sparse output. |
| `CRISPEMBED_RERANK_POOLER_GELU_ERF` | unset | Exact-erf GELU in the reranker pooler. |
| `CRISPEMBED_PAIR_ROBERTA_SEP` | on | Cross-encoder pairs for `<s>`/`</s>` (XLM-R/RoBERTa) vocabularies use HF's `<s> a </s></s> b </s>`; `=0` restores the single separator. |
| `CRISPEMBED_POS_EMBD_TRUNCATE` | on | Truncate encoder input to the learned position table (`rows - position_offset`, 512 for XLM-R) instead of aborting; `=0` restores the old limit. |
| `CRISPEMBED_WORDPIECE_HF_*`, `CRISPEMBED_SPM_*`, `CRISPEMBED_BPE_LEGACY_WHITESPACE`, `CRISPEMBED_WARN_UNK` (default on) | — | Tokenizer normalisation compatibility switches. |
| `CRISPEMBED_ULTRABERT`, `_QUANT`, `_TRUNCATE`, `_UNICODE_PRETOKEN` | off | Default-off UltraBERT CPU/F32 text API and its options. |
| `CRISPEMBED_LFM2_ENCODER`, `CRISPEMBED_LFM2_F32_DOT`, `CRISPEMBED_LFM2_F32_MATMUL` | off | LFM2 encoder gate and precision options. |
| `CRISPEMBED_GEMMA_DECISION` (+ `_DUMP`, `_DUMP_PATH`, `_F32_DOT`, `_LEGACY_GELU`) | off | Gemma decision head gate, dumps and precision options. |

### WASM rounding gates

`CRISPEMBED_WASM_Q8_0_ROUND` (default off, `core_env::on`) enables the
per-backend Q8_0 activation-rounding candidate in `src/crispembed.cpp`. The
model A/B rejected it (8/10 finals); keep it off.
CPU backends that are made with `core_cpu_backend::init()` round in browser builds
without this variable, as in CrispASR, whose header `src/core/ggml_cpu_backend.h` has to
match. None of the functions that the browser builds export uses one.

### WASM matrix products

`CRISPEMBED_WASM_MATMUL` (default off, `core_env::on`) computes Q8_0 and F32
matrix products four rows at a time in browser builds (`src/wasm_matmul.cpp`,
about 1.7× for e5-small). Sums are added in another order, so results differ in
the last bits and quantised models can round differently. Set it before the
module starts: `preRun: [m => { m.ENV.CRISPEMBED_WASM_MATMUL = '1'; }]`.

### MoEdern (moedern-1.5m / 27m / 115m)

All default off (`core_env::on`).

| Variable | Meaning |
|---|---|
| `CRISPEMBED_MOEDERN_COLBERT` | Required gate for the MoEdernColBERT engine. |
| `CRISPEMBED_MOEDERN_TEXT_FRONTEND`, `CRISPEMBED_MOEDERN_PUBLIC_TEXT`, `CRISPEMBED_MOEDERN_TEXT_COMPOSED`, `CRISPEMBED_MOEDERN_PACKED` | Raw-text frontend, public text API (`crispembed_moedern_*`), composed text path, packed GGUF loader. |
| `CRISPEMBED_MOEDERN_FAMILY` | Allows the 27M and 115M family members (1.5M works without it). |
| `CRISPEMBED_MOEDERN_FAST` | Fast ggml graph path; lifts the one/two-thread bound (Python allows up to 64 threads only with this set). |
| `CRISPEMBED_MOEDERN_QUANT` with `CRISPEMBED_MOEDERN_Q8_0` or `CRISPEMBED_MOEDERN_Q4_K_PADDED` | Quantized weights; fast path only. |

### Josev SystemOne (josev2b-systemone)

`CRISPEMBED_JOSEV_BACKBONE`, `_HEAD`, `_COMPOSED`, `_PACKED`, `_TEXT_FRONTEND`,
`_ANSWER_SERIALIZER` gate the stages of the packed CPU/F32 model, and
`CRISPEMBED_JOSEV_QUANT` (with `CRISPEMBED_QWEN35_QUANT`) the quantized backbone.
The backbone also requires `CRISPEMBED_QWEN35_OCR=1` because it reuses the
qwen35 decoder kernels. All default off.

### PPLX Decider SystemOne (pplx-decider)

`CRISPEMBED_PPLX_DECIDER=1` lets `crispembed_systemone_init` (and the server's
`--systemone-model`) load a llama.cpp-style `qwen35` GGUF of Perplexity's PPLX
Decider (protocol v4, `joint-chunked-readout-v1`, `separate` mode; metadata
`qwen35.decision.type = pplx-decider`, `qwen35.attention.causal = false`) and
answer `{"state", "questions"}` requests on the CPU backend
(`src/pplx_decider.cpp`). Off by default; with it off such a file is not
recognised and System One serves Josev-2B only.
`CRISPEMBED_PPLX_DECIDER_MAX_TOKENS` (default 8192) caps the tokens of one
question's sequence; longer requests are refused, never truncated.
`CRISPEMBED_PPLX_DECIDER_MAX_QUESTIONS` (default 64) caps the questions of one
request, each of which is a full forward pass; larger requests are refused.

## OCR engines

FireRed-OCR defaults to greedy decoding without the repeated trigram ban.
Set `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=3` to reproduce the earlier output
for comparison. This can damage HTML tables. The override does not restore
a missing tokenizer. See the [FireRed controls](ocr-portfolio-status.md#firered-ocr).

### Glyphless searchable PDF text

`CRISPEMBED_MARKER_GLYPHLESS_TEXT=1` enables the default-off correction for
artificial fixed-pitch styling in searchable PDFs produced with `GlyphLessFont`.
Only that exact case-sensitive name and its six-uppercase-letter PDF subset
form match. Marker clears the derived monospace flag, allowing ordinary prose
classification, and reports that the original font style is unknown. It retains
extracted text, spacing, coordinates and other style fields. Genuine Courier/Mono
fonts and near matches keep their existing behavior. The gate participates in
raw-checkpoint identity; processed artifacts preserve their recorded output.
See [the Marker guide](marker.md#optional-glyphless-ocr-font-correction) and the
[frozen replay protocol](../tests/regression/marker/pdf-craft-glyphless-followup-v1.json).

### Document repetition diagnostics

`CRISPEMBED_MARKER_REPETITION_CHECK=1` enables the default-off Unicode tandem
repeat diagnostic in native Marker document processing. It reports possible
repeated prose through block warnings and document metadata, retaining all
text and provenance. Structured assets and malformed UTF-8 are excluded. The
bounded thresholds and output fields are in [the Marker guide](marker.md#optional-repetition-diagnostics).

### Unlimited-OCR-2 (`unlimited-ocr2`, `unlimited-ocr2-q8`; orchestrator engine 13)

| Variable | Default | Meaning |
|---|---|---|
| `CRISPEMBED_UNLIMITED_OCR2` | off | **Required.** A variant-2 GGUF refuses to decode without it (never falls back to v1 attention). |
| `CRISPEMBED_UNLIMITED_OCR2_FAST` | CPU Q8-sh16 | Set to 0 for the F32 reference. Other profiles require opt-in. |
| `CRISPEMBED_UNLIMITED_OCR2_FUSED_STEP` | on (`0`/`false`/`off`/`no` disables) | FAST decoder only: fuses graph B of layer l with graph A of layer l+1 per decode token (half the graph launches, same ops in the same order). 20 November: IDs, text, EOS and confidences bit-identical to the unfused path on CPU and T4 CUDA, original-exact on the four trial pages; CUDA decode 1.13-1.32x, CPU within noise. Default on since 21 November 2026 (exact in 21/21 pairs); `=0` keeps the unfused path. |
| `CRISPEMBED_UNLIMITED_OCR2_FORCE_IDS` | unset | Diagnostic teacher forcing for the fast decoder: a file of whitespace-separated token IDs fed instead of the argmax (docs/unlimited-ocr2-q4k-recipes.md). |
| `CRISPEMBED_UNLIMITED_OCR2_LOGITS_OUT` | unset | Diagnostic: write each fast-decoder step's raw lm_head logits (F32) to this file. |
| `CRISPEMBED_UNLIMITED_OCR2_TILES` | on | Follows the original >640 px tiling (images wider or taller than 640 px are tiled). `=0` forces the untiled path. |
| `CRISPEMBED_UNLIMITED_OCR2_TILES_LEGACY_PREP`, `..._TILES_LEGACY_UPSAMPLE` | off | Restore the earlier tile preprocessing / SAM tile-grid upsampling. |
| `CRISPEMBED_UNLIMITED_OCR2_VISION_CACHE` | on | Speed-up: vision cache and row-parallel projection for variant 2. `=0` disables. |
| `CRISPEMBED_UNLIMITED_OCR2_VISION_F32` | on | F32 copies of the SAM/CLIP block matrices made once at init (variant 2 only); F32 x F32 vision products. Default since 2026-11-03: 4/4 trial pages exact, real scans 1.43x, 17/19 ids-identical to the F16 path, original-exact 12 -> 13/20. `=0` restores the F16 path. |
| `CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY` | auto | Skip those F32 copies (F16 vision path, the pre-2026-11-03 default) when available RAM < copies + 1 GiB, with one stderr notice. `=1` always, `=0` never checks. |
| `CRISPEMBED_UNLIMITED_OCR2_TILE_BATCH` | off | Gundam tiles run through SAM's layers and CLIP as one graph per layer (vision bytes identical to unbatched). About 2% faster only. |
| `CRISPEMBED_UNLIMITED_OCR2_TILE_BATCH_MAX` | 16 | Tiles per batched graph (1-64) when `..._TILE_BATCH=1`. |
| `CRISPEMBED_UNLIMITED_OCR2_OUTPUT` | raw | `clean` (alias `markdown`) strips layout markup; `legacy` reproduces the earlier post-processing; anything else is raw model text. |
| `CRISPEMBED_UNLIMITED_OCR_BENCH` | off | Stage timings on stderr. |
| `UOCR_MAX_NEW`, `UOCR2_DUMP_VISION`, `UOCR_DUMP_PIXELS` | unset | Token cap override and debug dumps. |

See [the inference spec](unlimited-ocr2-inference-spec.md).

### Waraqa Arabic line OCR (`waraqa-v1`; orchestrator engine 28)

Waraqa v1 (`ieasybooks-org/waraqa`, Apache-2.0, 11.78M parameters) reads one printed
Arabic text line with a CTC transformer and returns logical reading order. The
registry aliases `waraqa-v1` (F16 default), `waraqa-v1-f16`, `waraqa-v1-q6_k` and
`waraqa-v1-q8_0` download the pinned files from `cstr/waraqa-v1-GGUF`; rebuild them
with `python3 models/convert-waraqa-to-gguf.py --onnx v1.onnx --output waraqa-v1-f16.gguf --fp16`
(add `--parity-image line.png --crispembed build/crispembed` to compare with ONNX).
The stage is opt-in: `CRISPEMBED_WARAQA_OCR=1` is required for `--ocr-engine waraqa`
and server engine 28 with a line GGUF in `--ocr-rec`; the line recognizer also loads
through the unified `-m waraqa-v1-f16` (or `-q6_k`/`-q8_0`) OCR model path by its GGUF
architecture. `CRISPEMBED_WARAQA_BENCH=1` prints preprocess/graph/decode timings to
stderr. See [docs/waraqa-ocr.md](waraqa-ocr.md).

### HeOCR Hebrew line OCR (`heocr`; orchestrator engine 29)

HeOCR (`HeOCR/heocr-reader-handwriting` v1.4, Apache-2.0, 31.17M parameters) reads
one Hebrew handwritten (or printed) text line with an HTR-VT CTC transformer,
runs the upstream three-width beam/LM decoder and returns logical reading order.
The registry aliases `heocr-handwriting-v1.4` (F16 default), `heocr-handwriting-v1.4-f16`,
`heocr-handwriting-v1.4-q8_0` and `heocr-handwriting-v1.4-q6_k` name local conversion
artifacts (not published to the Hub yet); rebuild them with
`python3 models/convert-heocr-to-gguf.py --onnx heocr-reader-handwriting-v1.4.onnx --alphabet heocr_lines_handwriting.alphabet.json --priors heocr_lines_handwriting.priors.json.gz --output heocr-handwriting-v1.4-f16.gguf --fp16`
(add `--parity-image line.png --crispembed build/crispembed --heocr-src <heocr/ocr>` to compare
with ONNX and the upstream decoder). The stage is opt-in: `CRISPEMBED_HEOCR_OCR=1`
is required for `--ocr-engine heocr` and server engine 29 with a line GGUF in
`--ocr-rec`; the line recognizer also loads through the unified
`-m heocr-handwriting-v1.4` OCR model path by its GGUF architecture `heocr`.
`CRISPEMBED_HEOCR_BENCH=1` prints preprocess/graph/decode timings to stderr.
See [docs/heocr-ocr.md](heocr-ocr.md).

### PyLaia HOME-Alcar Latin line OCR (`pylaia`; orchestrator engine 30)

PyLaia HOME-Alcar (`Teklia/pylaia-home-alcar`, MIT, 5.36M parameters) reads one
medieval Latin handwritten text line (Himanis French + HOME-Alcar training mix)
with PyLaia's LaiaCRNN (four 3x3 conv + BatchNorm + LeakyReLU blocks, three
stacked bidirectional LSTMs, 512->130 linear head) and decodes greedily with
CTC. The optional upstream 6-gram character language model is not part of the
decoder. The registry aliases `pylaia-home-alcar` (F16 default),
`pylaia-home-alcar-f16` and `pylaia-home-alcar-q8_0` download the pinned files
from `cstr/pylaia-home-alcar-GGUF`; rebuild them with
`python3 models/convert-pylaia-to-gguf.py --checkpoint weights.ckpt --model model --syms syms.txt --output pylaia-home-alcar-f16.gguf --fp16`
(add `--parity-image line.png --pylaia-src ../PyLaia --crispembed build/crispembed`
to compare with the PyTorch reference). The stage is opt-in:
`CRISPEMBED_PYLAIA_OCR=1` is required for `--ocr-engine pylaia` and server
engine 30 with a line GGUF in `--ocr-rec`; the line recognizer also loads
through the unified `-m pylaia-home-alcar` (or `-f16`/`-q8_0`) OCR model path
by its GGUF architecture `pylaia`. `CRISPEMBED_PYLAIA_BENCH=1` prints
preprocess/graph/decode timings to stderr. See
[docs/pylaia-ocr.md](pylaia-ocr.md).

### Muharaf Arabic handwriting line OCR (`muharaf`; orchestrator engine 31)

Muharaf (`sdkv2/muharaf-arabic-ocr`, MIT, 4.25M parameters) reads one Arabic
handwritten text line with a character-level CNN-Transformer-CTC backbone
(attention height pooling, 4 encoder layers) and returns the upstream greedy
CTC transcription in logical order. The registry aliases `muharaf-arabic-ocr`
(F16 default), `muharaf-arabic-ocr-f16` and `muharaf-arabic-ocr-q8_0` download
the pinned files from `cstr/muharaf-arabic-ocr-GGUF`; rebuild them with
`python3 models/convert-muharaf-to-gguf.py --checkpoint models/ctc_backbone/model.pt --output muharaf-arabic-ocr-f16.gguf --fp16`
(add `--parity-image line.png --crispembed build/crispembed --repo-dir <repo>` to
compare with the upstream PyTorch model). The stage is opt-in:
`CRISPEMBED_MUHARAF_OCR=1` is required for `--ocr-engine muharaf` and server
engine 31 with a line GGUF in `--ocr-rec`; the line recognizer also loads
through the unified `-m muharaf-arabic-ocr` OCR model path by its GGUF
architecture `muharaf`. `CRISPEMBED_MUHARAF_BENCH=1` prints
preprocess/graph/decode timings to stderr. `CRISPEMBED_MUHARAF_LM=/path/to/char_lm.json`
(and the CLI `--muharaf-lm FILE`) opts into the reconstructed calibrated CTC
beam + character 5-gram LM decoder; greedy CTC remains the default. See
[docs/muharaf-ocr.md](muharaf-ocr.md).

### MiniCPM-OCR (`minicpm-ocr`, `minicpm-ocr-q8`; orchestrator engine 23)

`--ocr-engine minicpm-ocr` without a model resolves the published `minicpm-ocr`
alias in both the CLI and the HTTP server; both gates below are still required.

| Variable | Default | Meaning |
|---|---|---|
| `CRISPEMBED_MINICPM_OCR` | off | **Required** engine gate. |
| `CRISPEMBED_QWEN35_OCR` | off | **Required**: the decoder is the shared qwen35 implementation. |
| `CRISPEMBED_MINICPM_OCR_DUMP` | unset | Directory for intermediate dumps. |
| `CRISPEMBED_MINICPM_OCR_FORCE_IDS` | unset | Test-only teacher forcing: file of token IDs that replace the greedy choice step by step (quantization A/B, docs/minicpm-ocr-q4k.md). |
| `CRISPEMBED_MINICPM_OCR_LOGITS_OUT` | unset | Test-only: append each step's raw F32 vocabulary scores to this file. |
| `CRISPEMBED_MINICPM_OCR_TIMING` | off | Per-stage wall times on stderr. |
| `CRISPEMBED_MINICPM_OCR_VISION_FLASH` | on | Fused flash attention in the vision tower (performance only). `=0` opts out. |
| `CRISPEMBED_MINICPM_OCR_GRAPH` | off | Older stateless graph-decoder candidate (`src/qwen35_graph_decoder.cpp`); disabled under `CRISPEMBED_QWEN35_IMATRIX`; exclusive with `CRISPEMBED_QWEN35_GRAPH_DECODER` (setting it to 1 turns the default graph decoder off unless that is forced with `=1`). |
| `CRISPEMBED_QWEN35_GRAPH_DECODER` | on | qwen35 text decoder as one ggml graph with persistent KV and delta-net state (`src/qwen35_graph_kv_decoder.cpp`; MiniCPM is the only caller). `=0` restores the CPU reference decoder. |
| `CRISPEMBED_QWEN35_GRAPH_MATMUL` | `f32` (MiniCPM), `native` (`qwen35_ocr`) | Matmul precision of that graph decoder: `f32`, `exact` or `native` (`native` saves the F32 copies' RAM; also 5/5 exact). Unset or empty selects the engine default. |
| `CRISPEMBED_QWEN35_OCR_GRAPH_DECODER` | on | OvisOCR2/3 and the other `qwen35_ocr` engines: run prefill/decode on that graph decoder (t/h/w multimodal RoPE positions passed through) instead of `decoder_cpu`, which re-converts every F16 matrix each token. Default on since 2026-11-11 (owner-approved): all eleven OvisOCR2 quality cases (1,841 tokens) have exact IDs/text/EOS with both `native` and `f32` matmul (max confidence drift 8.4e-6 / 7.3e-6; reference `tests/results/qwen35-ocr/ovisocr2-graph-quality.json`). Matmul precision follows `CRISPEMBED_QWEN35_GRAPH_MATMUL`, which defaults to `native` for this engine (no F32 copies); `f32` adds ~3 GB of F32 copies at init. `=0` restores `decoder_cpu`, the path of the frozen first-F16 reference. Not used while a stage observer is attached. |
| `CRISPEMBED_QWEN35_OCR_GPU` | off | OvisOCR2/3 and the other `qwen35_ocr` engines: run vision and decoder as standard-ggml-op graphs (`src/qwen35_ocr_gpu.cpp`; no CPU-only custom ops) on the preferred backend, with the matrices copied once to that backend. GPU (CUDA/Metal/Vulkan) when built and present, otherwise the CPU backend. Takes precedence over `CRISPEMBED_QWEN35_OCR_GRAPH_DECODER`. Not used while a stage observer is attached. |
| `CRISPEMBED_QWEN35_OCR_GPU_LOG` | off | Print, once per graph kind (vision/prefill/decode), the scheduler placement: nodes on the backend, nodes elsewhere (by op) and split count. |
| `CRISPEMBED_QWEN35_OCR_GPU_STRICT` | off | With a GPU backend, fail the call if any graph node is placed off the GPU (implies the placement log). |
| `CRISPEMBED_QWEN35_OCR_GPU_F32_VISION` | off | With `CRISPEMBED_QWEN35_OCR_GPU` on a GPU backend: upload the vision matrices (patch, blocks, merger) as F32 so they multiply in F32 instead of rounding activations to F16. About +0.4 GB device memory. Precision bisect gate; see PERFORMANCE. |
| `CRISPEMBED_QWEN35_OCR_GPU_F32_DECODER` | off | Same for the decoder matrices and LM head (about +1.5 GB device memory). |
| `CRISPEMBED_MINICPM_OCR_VISION_F32` | on | Copy vision and projector matrices to F32 once at init (part of the ~3.3 GB higher peak RSS). `=0` opts out. |
| `CRISPEMBED_MINICPM_OCR_LOW_MEMORY` | auto | Skip the default F32 copies (vision matrices and the `f32` graph-decoder matmul; F16 vision + `exact` matmul instead, token-exact on the measured panels) when available RAM < copies + 1 GiB, with one stderr notice. `=1` always, `=0` never checks. |
| `CRISPEMBED_MINICPM_OCR_VISION_BATCH` | on | Run equally sized slices in one graph as independent sequences. `=0` opts out. |

The speed set (graph decoder `f32` + vision F32 + batch + flash) is the default since 2026-11-02:
token-ID exact on all five Kaggle cases and IDs identical to the old default on all 20 real-scan pages,
6.2x faster, peak RSS 8.4 GB (was 5.1 GB). Setting all four gates to `0` restores the old path. See
[the inference spec](minicpm-ocr-inference-spec.md) and PERFORMANCE.md.

### qwen35 decoder (shared by LightOnOCR-3 `qwen35_ocr`, OvisOCR2/3, MiniCPM-OCR, Josev)

| Variable | Default | Meaning |
|---|---|---|
| `CRISPEMBED_QWEN35_OCR` | off | Master gate for every qwen35 kernel. |
| `CRISPEMBED_QWEN35_QUANT` | off | Quantized linear weights. |
| `CRISPEMBED_QWEN35_PARALLEL_F16` | off | Thread-parallel F16 conversion of large matrices. |
| `CRISPEMBED_QWEN35_WEIGHT_CACHE` | off | Per-context converted-weight cache (measured 2.7% cold / 0.8% warm gain with more RSS; kept off). |
| `CRISPEMBED_QWEN35_WEIGHT_CACHE_BYTES` | 268435456 (256 MiB) | Cache budget in bytes; empty or invalid = 0. |
| `CRISPEMBED_QWEN35_IMATRIX` | off | Importance-matrix collection (observer); `CRISPEMBED_IMATRIX_OUT` names the output. |
| `CRISPEMBED_QWEN35_VISION_THREADED_ATTN` | on | qwen35 vision attention split over the context's threads with contiguous value accumulation; same per-element operation order as the scalar loop, bit-identical to it at 2 and 4 threads (receipt `tests/results/qwen35-ocr/ovisocr2-graph-speed-ab.json`). Vision 25.5 → 8.3 s per OvisOCR2 page on Kaggle CPU. Default on since 2026-11-11 (owner-approved); `=0` restores the scalar loop. Ignored when `..._VISION_PRECISE_ATTN` is on. |
| `CRISPEMBED_QWEN35_PRECISE_RMS`, `CRISPEMBED_QWEN35_VISION_PRECISE_ATTN`, `..._PRECISE_NORM`, `..._CASCADE_NORM`, `..._SOURCE_INTERPOLATION` | off | Precision experiments; kept default-off. |
| `CRISPEMBED_QWEN35_TOKENIZER_MARKS`, `CRISPEMBED_QWEN35_PROFILE` | off | Tokenizer mark handling; profiling output. |
| `CRISPEMBED_OVISOCR2_FRONTEND`, `_INFERENCE`, `_LARGE_IMAGES`, `CRISPEMBED_OVISOCR3_FRONTEND`, `_INFERENCE` | off | OvisOCR2/3 gates. |
| `CRISPEMBED_OVISOCR2_NO_FIT` | off | OvisOCR2 resizes like the reference processor (448² to 2880² pixels). When that size is over the qualified native patch bound (1024, or 2048 with `_LARGE_IMAGES`), it reruns the processor's smart-resize at the bound and prints the fit to stderr. `1` rejects such images instead, with the largest size that fits in the error. |

### MinerU2.5-Pro full native document route

`CRISPEMBED_MINERU25_PRO_FULL_DOC` selects the complete native C++ document route
(`crispembed_mineru_extract_document`, orchestrator engine 25 / `mineru25-pro`)
over the basic route. It is quantization-aware (owner decision, 7 November 2026):

| Loaded GGUF | Unset / empty | `=0`/`false`/`off`/`no` | Any other value |
|---|---|---|---|
| F16/F32 (no quantized tensor) | **ON** (8/8 identical, run 41251475795) | basic route | ON |
| Quantized (any tensor `ggml_is_quantized`, e.g. Q8_0/Q4_K) | basic route (opt-in only; Q8/Q4 match 6/8 with layout differences) | basic route | ON |

Quantization is detected once at `crispembed_mineru_init` from the GGUF tensor
header types (metadata only, no weights read); `crispembed_mineru_is_quantized`
and `crispembed_mineru_full_doc_enabled` report it. With the route resolved off,
`crispembed_mineru_extract_document` returns an error and the orchestrator uses
the basic route. Frozen panels that must measure the basic path pin `=0`.

### MinerU 2605 checkpoint

`CRISPEMBED_MINERU25_PRO_2605=1` is an additional **default-off** admission gate
for the exact 2605 checkpoint profile. `CRISPEMBED_MINERU25_PRO=1` is also required.
Unset, empty or `0` keeps the new profile disabled. The runtime also verifies the
exact checkpoint repository/revision metadata; neither gate selects weights or
qualifies the new document helpers. See [the 2605 protocol](mineru25-pro-2605.md).

### Benchmark candidate profiles

`CRISPEMBED_LIGHTONOCR3_KV_F32=1` opts the admitted LightOn3-1B CPU path
into F32 persistent key/value storage; unset/empty/0, legacy profiles and GPU
backends retain F16. This doubles the cache allocation for the same token
capacity, without changing GGUF weight bytes. The first-only retained-original
cache A/B holds the corrected Pixtral epsilon gate at1. It is an experiment,
not a new default or completed model/publication qualification.

`CRISPEMBED_LIGHTONOCR3_PIXTRAL_EPS=1` opts the admitted LightOn3-1B profile
into the pinned Pixtral vision RMSNorm epsilon (1e-5 at ln_pre and both block
norms). Unset, empty or `0` preserves historical 1e-6. The gate never changes
legacy LightOn profiles, the projector or text norms. This experiment remains
default-off until retained-reference A/B review; it does not qualify publication.

`CRISPEMBED_LIGHTONOCR2_HF_PARITY=1` opts the legacy LightOnOCR-2 path into the
pinned Transformers README processor/prompt contract: the system+image-only chat
template, floor/ceil patch-aligned torchvision uint8 antialiased bicubic resize
without forced even patch counts, and the Pixtral vision RMSNorm epsilon 1e-5.
Unset, empty or `0` preserves the legacy prompt, bounded-fit bilinear resize and
1e-6 epsilon; it never changes LightOn3 profiles. This default-off experiment is
for stage/quality attribution and does not qualify publication or become a
default. See [gap-closure receipts](vlm-gap-closure-20261220.md).

`CRISPEMBED_LIGHTONOCR3=1` admits the exact 1B LightOn3 profile; grounding also
requires `CRISPEMBED_LIGHTONOCR3_GROUNDING=1`. Xiaomi format 4 requires
`CRISPEMBED_QWEN35_OCR=1`, `CRISPEMBED_XIAOMI_OCR0_FRONTEND=1`, and
`CRISPEMBED_XIAOMI_OCR0_INFERENCE=1`. Each candidate gate is default-off.
`CRISPEMBED_NEMOTRON_PARSE_GEOMETRY=1` enables only the bounded processor
geometry/patch prototype; it is a default-off Boolean even though the inventory
scanner sees its constant declaration as a value. It does not select an OCR
engine. Unset, empty and `0` leave these candidate paths disabled.

### VLM generation bounds

| Variable | Default | Effect |
|---|---|---|
| `CRISPEMBED_VLM_REPEAT_STOP` | 200 | Greedy VLM decode loops stop once the generated tail repeats one token or a cycle of up to 32 tokens for this many tokens (and at least eight cycles). The guard never changes a token, so output that does not loop is unaffected. `0` disables it; values below 16 are raised to 16. Requests for more new tokens than the context holds are clamped with a warning either way. |
| `CRISPEMBED_VLM_FIT_MEMORY` | on | Before encoding a page, the Qwen2-VL family (Qwen2/2.5/3-VL, PaddleOCR-VL, TeleOCR, olmOCR), LightOnOCR and InternVL2 estimate its GPU memory (vision activations, prefill activations, KV cache) from the model's sizes and lower the page's pixel budget, or InternVL2's tile count, until it fits the device's free memory, never below the reference minimum. The Qwen2-VL family also retries a page at 60% of its pixels when an allocation still fails. `0` keeps the reference budget; allocation failures then return an error. CPU backends are not fitted. |
| `CRISPEMBED_GLM_OCR_MAX_PIXELS` | 1000000 | GLM-OCR's cap on the resized page's spatial pixels. The upstream processor uses a two-frame volume budget of 9633792, equivalent to a spatial cap of 4816896. `glm_ocr_set_max_pixels()` overrides the value per context. The runtime can shrink the page further to fit the GPU's free memory. |

### PaddleOCR-VL original-fidelity gates (`qwen2vl_ocr`)

Four gates select paths that follow the upstream PaddleOCR-VL remote code
instead of the legacy native approximations. Their default depends on the GGUF:

- GGUFs whose converter recorded `paddleocr_vl.runtime_profile = "upstream-1.5"`
  (the 1.5+ family converted by the current `convert-paddleocr-vl-to-gguf.py`):
  `INTERP_POS`, `PREPROC` and `EXACT_OPS` default **on**; `=0` forces the
  legacy path for that gate. Qualified identical to the original remote code on
  all five suite cases, F32 and F16, for 1.8 (run 47174665297) and 1.6
  (run 47188544152); see [docs](paddleocr-vl.md).
  For these upstream-profile GGUFs, `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM` now
  defaults to 0 (plain greedy), preserving legitimate repeated transcription;
  set explicitly to 3 to restore the prior suppression policy.
- Every other GGUF (including the published 0.9B and 1.6 Q8_0/Q4_K files):
  position interpolation defaults on when both tables are present. Set
  `CRISPEMBED_PADDLEOCR_VL_INTERP_POS=0` for the older packing lookup.
  The other upstream settings remain opt-in.

- `CRISPEMBED_PADDLEOCR_VL_INTERP_POS` — add the 27×27 `position_embedding`
  bilinearly resized (`align_corners=False`) to the patch grid, as the original
  `interpolate_pos_encoding=True` forward does. Legacy adds
  `packing_position_embedding[0..N-1]`.
- `CRISPEMBED_PADDLEOCR_VL_PREPROC` — the original `smart_resize`
  (proportional branch for a side below 28 px, half-to-even rounding, no clamps)
  with Pillow bicubic uint8 resize and float32 normalization.
- `CRISPEMBED_PADDLEOCR_VL_EXACT_OPS` — vision MLP `gelu_pytorch_tanh`
  evaluated in F32 (CPU `ggml_gelu` uses an fp16 table) and projector
  `pre_norm` eps 1e-5 as upstream (legacy 1e-6).
- `CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15` — tri-state. Unset: use the GGUF's
  `paddleocr_vl.generation_prompt` when the converter recorded it (1.5+ record
  `"Assistant:\n"`), else legacy `"Assistant: "`. `1` forces `"Assistant:\n"`;
  `0` forces `"Assistant: "`.

- `CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH` — experimental, default off.
  Only upstream-profile PaddleOCR-VL with a successful F16 backend KV cache
  is eligible. Reuse one decode graph per 256-token attention bucket instead
  of rebuilding it per token; dynamic KV writes select each row by graph input.
  This changes graph shape and can affect arithmetic, so exact decoded parity,
  repeat stability and backend throughput remain separate, pending gates.

- `CRISPEMBED_PADDLE_BATCH=1` enables the continuous Paddle recognition API.
  A driver owns one model, with up to 16 simultaneous requests using F16 or
  F32 device KV. Existing scalar calls remain independent.
- `CRISPEMBED_SERVER_PADDLE_BATCH=1` enables the [HTTP driver](paddle-server.md)
  for a profiled Paddle model supplied with `--ocr`. It also requires
  `CRISPEMBED_PADDLE_BATCH=1`. Set `CRISPEMBED_SERVER_PADDLE_SLOTS` to
  1–16 concurrent sequences (default 4).
- `CRISPEMBED_PADDLE_ADMISSION=1` enables [active input limits](ocr-throughput-admission.md).
  The defaults are `CRISPEMBED_PADDLE_ACTIVE_PIXELS=64000000`,
  `CRISPEMBED_PADDLE_ACTIVE_BYTES=268435456`, and
  `CRISPEMBED_PADDLE_ACTIVE_TOKENS=16384` requested new tokens.
- With admission enabled, `CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES` and
  `CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES` enable the caller-reported
  [device memory feedback](ocr-throughput-admission.md#caller-supplied-device-memory-feedback)
  gate; recovery must be strictly above the reserve. Optional
  `CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES` (1–1000, default 2) sets the
  consecutive recovery samples. A setting without a reserve or a malformed
  value fails batch initialization; the engine never samples memory itself
  unless `CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE=1`, which requires the
  reserve and queries the selected backend's reported device memory on every
  step. CPU backends report total system pages as free, so they cannot measure
  real pressure; GPU backends report their own budget.
- `CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT` sets the interactive share in
  [weighted fair scheduling](ocr-throughput-admission.md#priority-classes) when
  both bulk and interactive requests wait. Range 1–64, default 3; a malformed,
  zero or out-of-range value stops batch initialization. The server selects a
  class with the optional `"priority": "bulk"|"interactive"` request field.
- `CRISPEMBED_PADDLE_RECTIFY=1` permits the experimental PaddleX-style
  page transform and masked cropper. Request it per page with
  `--rectify 1` or `paddle_document::options::rectify`. The switch alone
  leaves the original projective quad sampler active.
- `CRISPEMBED_PADDLEOCR_VL_MMAP=1` asks the existing GGUF loader to map
  upstream-profile Paddle weights directly on supported backends. Keep the
  file unchanged for the engine lifetime. Other backends copy the weights.
- `CRISPEMBED_PP_DOCLAYOUT_V4=1` enables the pinned F32 layout engine.
  [Document parsing](paddle-document.md) also needs the batch gate.

### VLM memory budgets

Each budget is also settable per context through the C API (`qwen2vl_ocr_set_max_pixels`, `qwen2vl_ocr_set_kv_type`, `qwen2vl_ocr_set_kv_on_cpu`, `glm_ocr_set_max_pixels`, and the existing `*_set_max_tokens`), which wins over the environment. Unset, every engine keeps its reference behaviour; `CRISPEMBED_VLM_MEM_REPORT=1` prints what each stage holds.

| Variable | Default | Effect |
|---|---|---|
| `CRISPEMBED_MAX_PIXELS` | model reference | Pixel cap after resizing, for every engine that reads it (Qwen2-VL family, LightOnOCR as a longest side, InternVL2 as a tile count). |
| `CRISPEMBED_QWEN2VL_MAX_PIXELS`, `CRISPEMBED_LIGHTONOCR_MAX_PIXELS`, `CRISPEMBED_INTERNVL2_MAX_PIXELS` | unset | The same cap for one engine; wins over `CRISPEMBED_MAX_PIXELS`. |
| `CRISPEMBED_VLM_MAX_NEW_TOKENS` | unset | Caps the new tokens of every engine that bounds generation by its context (Qwen2-VL family, LightOnOCR, GLM-OCR, GOT-OCR, InternVL2). The KV cache is sized for prompt + new tokens. |
| `CRISPEMBED_KV_QUANT` | f16 | KV cache dtype for the Qwen2-VL family: `f16`, `f32`, `q8_0` or `q4_0`. Flash attention reads a quantized cache directly when the backend supports its type. The F32 fallback casts the active 256-token bucket, bounded by the reserved capacity. F16 remains the default while performance and output are qualified by backend. `CRISPEMBED_KV_QUANT_QWEN2VL` overrides the global setting. TeleOCR and MinerU keep their F32 cache. The names and values match CrispASR's `CRISPASR_KV_QUANT`. |
| `CRISPEMBED_KV_ON_CPU` | 0 | `1` keeps the KV cache in host RAM (Qwen2-VL family, LightOnOCR, GLM-OCR, InternVL2); the scheduler copies it to the GPU each step. Last resort only: on a 4 GB laptop GPU a Qwen3-VL-2B page took about 50 times as long, and its text was not identical to the GPU run. Try `CRISPEMBED_KV_QUANT=q8_0` or a lower pixel cap first. |
| `CRISPEMBED_GLM_OCR_ATTN_CHUNK_MB` | 256 | GLM-OCR's vision attention runs in query chunks whose F32 score matrix stays under this many MiB per head group, so a full-page A4 scan fits a 4 GB GPU. The text matches unchunked attention. `0` uses one chunk. |
| `CRISPEMBED_QWEN2VL_WINDOW_MASK` | 0 | Qwen2.5-VL-based models run their windowed vision blocks window by window, with explicit F32 attention per window (TeleOCR keeps its flash path). `1` restores the dense path, which builds an N x N mask and score matrix per windowed block (26 GB of compute at 19.8k patches); for A/B comparisons only. |
| `CRISPEMBED_QWEN2VL_WINDOW_FLASH` | 0 | `1` runs those per-window blocks with flash attention instead of F32. Flash used less memory but moved a full A4 page's merger output to cosine 0.993 against the dense path and changed one table digit. |
| `CRISPEMBED_VLM_RELEASE_COMPUTE` | 1 | The Qwen2-VL family frees the previous page's KV cache before encoding and rebuilds its scheduler after the vision stage, so the vision-sized compute buffer is not held while the KV cache is allocated and through decode. `0` keeps both. |
| `CRISPEMBED_VLM_MEM_REPORT` | 0 | `1` prints weights, KV cache, compute buffers and the device's free memory per stage. |

### GLM-OCR page size

GLM-OCR defaults to a 1,000,000-pixel page, not the reference preprocessor's
9,633,792. Vision attention grows with the square of the patch count, and on a
4 GB RTX A1000 laptop GPU (Vulkan) full resolution cost about ten times the
time for a similar mean CER. Measured on five pages (three synthetic A4 pages,
two public-domain scans), greedy, 4096-token cap:

| Page cap | CER en / de / table / real_en / real_de | Mean CER | Time, 5 pages | Peak VRAM, card total |
|---|---|---|---|---|
| 9,633,792 (high-resolution benchmark; A4 at 19,824 patches) | 0 / .004 / .055 / .080 / .018 | .031 | 596 s | 3287 MiB |
| 2,000,000 | 0 / .004 / .341 / .066 / .024 | — | 142 s | 2761 MiB |
| 1,000,000 (default) | 0 / .006 / .081 / .062 / .025 | .035 | 62 s | 2547 MiB |

At 2,000,000 the table page ended early: the model emitted its end token with a
low score after 331 characters, so that row is not a trend. Five pages is a
small sample from one device. Full resolution reads the table page better and
the English scan worse. Revisit the default with a larger page set or on faster
GPUs. Use `CRISPEMBED_GLM_OCR_MAX_PIXELS=4816896` or
`glm_ocr_set_max_pixels(ctx, 4816896)` to match the upstream spatial cap. Use
9633792 to replay the high-resolution benchmark setting.

GLM-OCR defaults to torch-compatible bicubic RGB resize and upstream greedy
decoding. With F16 weights and the 1 MP spatial cap this reproduced the retained
upstream table after Unicode and whitespace normalization. The independent
generation bound and periodic-loop guard still apply. Set
`GLM_OCR_NO_REPEAT_NGRAM=3` for historical subtitle trigram suppression, or
`CRISPEMBED_GLM_OCR_TORCH_RESIZE=0` to replay the old bilinear resize.

For Granite Vision 3.3 files with a compatible newline vector, the default
uses the upstream image grid. Set `CRISPEMBED_GRANITE_ANYRES=0` to use
the single thumbnail and reduce context memory. On multi-tile inputs,
`CRISPEMBED_GRANITE_TORCH_RESIZE=1` selects the fast processor's uint8
bicubic arithmetic. The default retains Pillow rounding because the Q8
census form lost heading order with the exact resize. See the
[Granite source comparison](ocr-portfolio-status.md#granite-full-page-python-replay).

For Qwen-family software
Vulkan devices, CPU fallback defaults on. Set
`CRISPEMBED_QWEN2VL_SKIP_SOFTWARE_VULKAN=0` to test the software renderer.

For InternVL2.5 2B with the original InternLM token IDs, the document path
defaults to the upstream prompt, Pillow resize and greedy decoding.
Set `CRISPEMBED_INTERNVL25_2B_PROMPT=0`, `CRISPEMBED_INTERNVL2_PIL_RESIZE=0`
and `CRISPEMBED_INTERNVL2_GREEDY=0` for the former behavior. F16 on CPU
also uses exact GELU. Set `CRISPEMBED_INTERNVL2_GELU_ERF=0` for tanh.

For InternVL2-1B the default document path applies the upstream Pillow raster,
Hermes-2 OCR prompt and greedy decoding. Each of `CRISPEMBED_INTERNVL2_PIL_RESIZE`,
`CRISPEMBED_INTERNVL2_HERMES2_OCR_PROMPT` and `CRISPEMBED_INTERNVL2_GREEDY` can
be set to `0` to replay its legacy behavior. `CRISPEMBED_INTERNVL2_GELU_ERF=1`
opts into exact-erf GELU in the vision MLP/projector (upstream behavior); the
legacy tanh approximation remains the default by owner decision.
`CRISPEMBED_INTERNVL2_F32_EXACT=1` opts into the strict-F32 replay path:
`GGML_PREC_F32` on matmuls and flash attention, an F32 KV cache, explicit
F32 attention on backends whose flash-attention path stages K/V as FP16
(CUDA/Metal), F32-activation dequantized-weight matmuls for CPU quantized
tensors, and dequantize-to-F32 cuBLAS for CUDA quantized tensors. It remains
default-off pending broader validation. The
`internvl2-1b` registry alias selects Q8_0. The explicit `internvl2-1b-q4_k`
alias resolves existing cached Q4_K files. `CRISPEMBED_INTERNVL2_PRECISION_MODE`
selects individual precision components without enabling full strict F32:
`default`, `attn` (F32 attention hint and F32 KV cache), `vision` (F32
vision/projector matmuls), `vision_attn`, `llm` (F32 decoder matmuls plus
attention/KV), `matmul` (F32 vision and decoder matmuls only), or `full` (all
matmuls, attention and KV; `CRISPEMBED_INTERNVL2_F32_EXACT=1` is the legacy
alias for `full`). Unset means `default` unless the legacy gate is on.
`CRISPEMBED_QUANTIZE_INTERNVL2_POLICY=internvl2_q8_lmhead_v1` (base `q8_0`,
quantize from the F32 conversion; recommended Q8 policy with F16 LM head),
`internvl2_q8_v1` (the earlier Q8-head comparison recipe) or
`internvl2_compact_v1` (requested base `q4_k`, from the pinned F16) select the
measured mixed recipes in
[InternVL2 quantization](internvl2-quantized.md).

### Other OCR engines

Per-engine gates follow the same pattern: `CRISPEMBED_<ENGINE>` enables an
experimental engine (`TELEOCR`, `MINERU25_PRO`, `OXR`, `MARKER`), `_BENCH` /
`_TIMING` / `_DEBUG` / `_DUMP*` are diagnostics, `_FORCE_CPU` / `_GPU` pick the
backend, and Tesseract-LSTM has its own recode/DAWG/page-segmentation gates
(see `CLAUDE.md`). Legacy non-prefixed `<ENGINE>_FORCE_CPU` and `*_DEBUG`
switches are listed at the end of the inventory.

### PP-OCRv6 and DB text detection

| Variable | Default | Effect |
|---|---|---|
| `CRISPEMBED_PPOCRV6_DESKEW` | on | In the stage pipeline, PP-OCRv6 skips the destructive scan cleanup but keeps a colour-preserving deskew that only rotates when the consensus detector confirms a skew. `0` runs PP-OCRv6 on the raw page. `CRISPEMBED_PPOCRV6_CLEANUP=1` still restores the full cleanup chain. |
| `CRISPEMBED_OCR_DETECT_AXIS_BOXES` | off | A/B switch: `1` restores the old fast-score DB postprocess boxes (axis-aligned extent at angle 0) instead of the minimum-area rotated rectangle of each component's boundary. |

## Image restoration

`CRISPEMBED_DAT_POSITIVE_TILE_BLEND=1` enables an experimental DAT tiled-blend
coverage correction. It preserves positive Hann interior weights, covers outer
image boundaries and degenerate overlaps, and normalizes small positive totals.
The default remains the legacy blend; unset, empty and off words preserve it.
Single-tile inference is unchanged. Model-free pixel-oracle controls pass, but
learned-model visual quality and upstream chop parity remain untested.

## Inpainting

`CRISPEMBED_MIGAN`, `CRISPEMBED_MIGAN512`, `CRISPEMBED_MOEBIUS`,
`CRISPEMBED_PIXELHACKER` gate the experimental inpainting engines;
`CRISPEMBED_INPAINT_*` and `CRISPEMBED_MIGAN_*` select graph/GPU/quantized
kernels. See [inpainting-engines.md](inpainting-engines.md).

## Full inventory

### Document extraction and model admission

The PDF Craft adoption adds independent default-off document features:

| Variable | Contract |
| --- | --- |
| `CRISPEMBED_MARKER_ARTIFACTS` | Save/reopen bounded, versioned extraction artifacts with embedded assets and provenance. |
| `CRISPEMBED_MARKER_INCREMENTAL` | Start/step/cancel/resume extraction; also requires the artifact gate. Completed pages are checkpointed individually. |
| `CRISPEMBED_MARKER_SOURCE_LINKS` | Capture immutable source text/ranges and expose explicit continuation targets and linked chunks. |
| `CRISPEMBED_MARKER_MULTILINGUAL_NORMALIZE` | Conservative prose whitespace handling with source ranges; enables source capture. |
| `CRISPEMBED_MARKER_REFERENCES` | Footnote/reference identities and physical versus printed page labels; enables source capture. |
| `CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE` | Required native acknowledgement for known Jina OCR or declared CC-BY-NC Unlimited profiles, including cached/direct files. It does not grant commercial rights. |

Use `=1` to enable/acknowledge; unset, empty, `0`, `false`, `off` and `no`
(case-insensitive) remain off. Configure artifact/runtime gates before creating
the context. See [task acceptance](pdf-craft-tasks.md),
[the lifecycle](marker-lifecycle.md), [source links](marker-source-links.md),
and [Jina admission](jina-ocr-license-gate.md).

Regenerate with `python tools/list_env_vars.py --write`.

`CRISPEMBED_LIGHTON4B_PHYSICAL_ROPE=1` opts authenticated physical LightOn4B
attention into the pinned source CPU IMROPE operator (partial64/256,
sections11/11/10). It requires the physical master and OCR gates, the exact
supported Linux CPU build profile, and BF16 alternatives off. Positions must be
finite nonnegative integers below262144 on all three explicit axes. Attention
and outer decoder caches reject mode changes. Legacy rotations remain default;
operator equality is not decoded-quality qualification. No weights are cached.

`CRISPEMBED_LIGHTON4B_PHYSICAL_SWIGLU=1` opts authenticated physical LightOn4B
FFNs into native GGML `ggml_swiglu_split(gate, up)` arithmetic. It is off by
default, unsupported on WASM, and incompatible with physical-profile BF16
alternatives. Linear, attention and decoder caches bind this mode and reject a
mid-stream toggle. The scalar/BF16 alternatives and quantized weights stay
intact. Same-input component agreement does not establish decoded quality;
observed-document A/B and unchanged same-weight OFF controls remain required.

`CRISPEMBED_LIGHTON4B_PHYSICAL_SOURCE_PREFILL_ALIGNED=1` opts the physical
source-prefill planner into source row-group alignment. It requires the existing
source-prefill gate and its supported CPU/Q6 route. Nonfinal physical chunks
preserve four-row preferred-Q4 groups while all chunks of a logical batch of
at least eight rows keep the Q6 large-batch route. Logical modality/checkpoint
boundaries and position axes are unchanged. Linear, attention and outer decoder
caches reject mixed aligned modes. The original planner remains default; this
operator candidate has no decoded-quality or release qualification.

Lector 4B v2 and 2B v1 page OCR requires `CRISPEMBED_LECTOR_OCR=1` with `CRISPEMBED_QWEN35_OCR=1`. Enable `CRISPEMBED_QWEN35_QUANT=1` for Q8_0 and Q4_K. All three are opt-in.

<!-- BEGIN GENERATED: tools/list_env_vars.py -->

627 `CRISPEMBED_*` variables and 228 non-prefixed variables. Kind: `on` = `core_env::on` (default off), `off` = `core_env::explicitly_off` (default on, `=0` opts out), `presence` = raw `getenv(X)` truth test (forbidden: `tests/test_env_vars_documented.py` fails on one), `value` = value read via getenv/os.environ, `set` = written by the CLI/orchestrator. Hint = nearest source comment (may be empty).

### CLI / server / examples

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ACCEPT_BIOMETRIC` | value | unset | string | tuning / config | `examples/cli/model_mgr.cpp`, `examples/face_verify.py`, `src/crispembed.cpp` |  |
| `CRISPEMBED_ALLOW_UNPINNED_MODEL` | value | unset | path | tuning / config | `examples/cli/model_mgr.cpp` |  |
| `CRISPEMBED_BACKEND_PATH` | value | unset | path | tuning / config | `examples/cli/main.cpp`, `examples/server/server.cpp` | Optional out-of-tree backend modules (e.g. the CUDA backend archive). |
| `CRISPEMBED_BIENCODER_ROLES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `examples/cli/main.cpp` |  |
| `CRISPEMBED_CACHE_DIR` | set/value | unset | path | tuning / config | `examples/cli/main.cpp`, `examples/cli/model_mgr.cpp` | else |
| `CRISPEMBED_HEOCR_TABLE_DET` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp` |  |
| `CRISPEMBED_INPAINT_STREAM` | on | off | bool | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp` |  |
| `CRISPEMBED_INPAINT_TEXT_MASK_SCORE_UNDILATED` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `examples/cli/inpaint_cli.cpp` | one-pixel dilation ring and drop out of the mask (issue 71 owner review, still-street-dbnet). =0 restores the shared OCR scoring. |
| `CRISPEMBED_LAYOUT_REPEAT` | value | unset | int | tuning / config | `examples/cli/main.cpp` |  |
| `CRISPEMBED_LIB` | value | unset | path | tuning / config | `examples/demo/demo.py`, `examples/face_verify.py` |  |
| `CRISPEMBED_MODEL` | value | unset | path | tuning / config | `examples/demo/demo.py`, `examples/demo/demo.rs` |  |
| `CRISPEMBED_NOMIC_V2_PREFIX` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `examples/cli/model_mgr.cpp` |  |
| `CRISPEMBED_ONESHOT_CPU` | value | unset | string | tuning / config | `examples/cli/main.cpp` | coordinator's — a default flip should come with a size/thread rule, not a blanket switch. |
| `CRISPEMBED_PPOCRV6_ONESHOT_GPU` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp` |  |
| `CRISPEMBED_SERVER_MAX_IMAGE_BYTES` | value | unset | int | tuning / config | `examples/server/server.cpp` |  |
| `CRISPEMBED_SERVER_MAX_INFLIGHT` | value | unset | int | tuning / config | `examples/server/load_control.h` |  |
| `CRISPEMBED_SERVER_METRICS` | on | off | bool | default-off experimental / opt-in | `examples/server/load_control.h` |  |
| `CRISPEMBED_SERVER_OPENAI_CHAT` | on | off | bool | default-off experimental / opt-in | `examples/server/server.cpp` | examples/server/openai_compat.h for the request contract. Uses the same scalar model or owned Paddle request driver as /ocr/model. |
| `CRISPEMBED_SERVER_PADDLE_BATCH` | on | off | bool | default-off experimental / opt-in | `examples/server/server.cpp` | The opt-in worker replaces the scalar --ocr instance for all its routes. |
| `CRISPEMBED_SERVER_PADDLE_SLOTS` | value | unset | int | tuning / config | `examples/server/paddle_worker.h` |  |
| `CRISPEMBED_SERVER_RERANK_RAW_SCORES` | on | off | bool | default-off experimental / opt-in | `examples/server/server.cpp` | Read once: a per-request getenv in a served path is pointless work. |
| `CRISPEMBED_SERVER_RETRY_AFTER` | value | unset | int | tuning / config | `examples/server/load_control.h` |  |
| `CRISPEMBED_SERVER_USAGE_TOKENS` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `examples/server/server.cpp` | API usage reports observed tokenizer counts; CRISPEMBED_SERVER_USAGE_TOKENS=0 restores the historical zeros. |
| `CRISPEMBED_UVDOC` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp` |  |

### Rust bindings

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ACCEPT_LICENSE` | value | unset | value | tuning / config | `crispembed/tests/ocr_stage_api.rs`, `examples/cli/model_mgr.cpp` |  |
| `CRISPEMBED_LFM2_ENCODER_MODEL` | value | unset | path | tuning / config | `crispembed/tests/lfm2_encoder_live.rs` |  |
| `CRISPEMBED_OFFLINE` | on/value | off | value | default-off experimental / opt-in | `crispembed/tests/ocr_stage_api.rs`, `examples/cli/model_mgr.cpp` |  |
| `CRISPEMBED_SYS_LIB_DIR` | value | unset | path | tuning / config | `crispembed-sys/build.rs` |  |

### adair

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ADAIR_BENCH` | on | off | bool | debug | `src/adair.cpp` |  |
| `CRISPEMBED_ADAIR_TILE` | value | unset | int | tuning / config | `src/adair.cpp` |  |

### arabic

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ARABIC_NLP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/nlp/arabic.cpp` | CRISPEMBED_ARABIC_NLP=0 disables document NLP for all five languages. |

### arabic_morph

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_AR_MORPH` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/arabic_morph.cpp` | Kill switch: CRISPEMBED_AR_MORPH=0 disables the Camel Morph analyzer service. |
| `CRISPEMBED_AR_MORPH_DISAMBIG` | on | off | bool | default-off experimental / opt-in | `src/arabic_morph.cpp` | Default-off gate of the context disambiguator: CRISPEMBED_AR_MORPH_DISAMBIG=1 enables it. |
| `CRISPEMBED_AR_MORPH_MMAP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/arabic_morph.cpp` | CRISPEMBED_AR_MORPH_MMAP=0 reads the binary database into one heap buffer instead of mapping it. |

### bert_ner

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_BERT_NER_BENCH` | on | off | bool | debug | `src/bert_ner.cpp` |  |

### bidirlm_audio

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_BIDIRLM_AUDIO_BENCH` | on | off | bool | debug | `src/bidirlm_audio.cpp` |  |

### bidirlm_vision

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_BIDIRLM_VISION_BENCH` | on | off | bool | debug | `src/bidirlm_vision.cpp` |  |

### bttr_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_BTTR_BENCH` | on | off | bool | debug | `src/bttr_ocr.cpp` |  |

### cc_detect

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_CC_DETECT_BENCH` | on | off | bool | debug | `src/cc_detect.cpp` |  |

### clip_text_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_CLIP_TEXT_BENCH` | on | off | bool | debug | `src/clip_text_embed.cpp` |  |
| `CRISPEMBED_CLIP_TEXT_KEEP_EOS` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/clip_text_embed.cpp` |  |
| `CRISPEMBED_IMATRIX_OUT` | value | unset | path | tuning / config | `src/clip_text_embed.cpp`, `src/crispembed.cpp`, `src/gliner_ner.cpp` +1 | The matrices of the encoder layers only ever stand first in a mul_mat. The imatrix collector works on plain buffers. |

### cnn_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_CNN_EMBED_BENCH` | on | off | bool | debug | `src/cnn_embed.cpp` |  |

### context

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_NLP_LEGACY_DECODE` | value | unset | string | tuning / config | `src/nlp/context.cpp` |  |

### core

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE` | value | unset | string | tuning / config | `crispembed/tests/ocr_stage_api.rs`, `src/core/license_gate.h` |  |
| `CRISPEMBED_ACCEPT_LFM_LICENSE` | value | unset | string | tuning / config | `crispembed/tests/ocr_stage_api.rs`, `src/core/license_gate.h` |  |
| `CRISPEMBED_ACCEPT_OPENRAIL_M_LICENSE` | value | unset | string | tuning / config | `src/core/license_gate.h` |  |
| `CRISPEMBED_ACCEPT_OXR_LICENSE` | value | unset | string | tuning / config | `crispembed/tests/ocr_stage_api.rs`, `src/core/license_gate.h` |  |
| `CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE` | on/value | off | string | default-off experimental / opt-in | `crispembed/tests/ocr_stage_api.rs`, `examples/server/server.cpp`, `src/core/license_gate.h` |  |
| `CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE` | value | unset | string | tuning / config | `crispembed/tests/ocr_stage_api.rs`, `src/core/license_gate.h` |  |
| `CRISPEMBED_ARCH_HPARAMS` | value | unset | value | tuning / config | `src/core/hparam_keys.h` |  |
| `CRISPEMBED_BPE_LEGACY_WHITESPACE` | on/value | off | value | default-off experimental / opt-in | `src/core/bpe.h`, `src/marker.cpp`, `src/qwen2vl_ocr.cpp` +1 | prompt, while newline-free text is unaffected (1.000000). CRISPEMBED_BPE_LEGACY_WHITESPACE=1 restores the old behavior. |
| `CRISPEMBED_C2PA_CERT` | value | unset | value | tuning / config | `src/core/image_out.cpp`, `src/core/image_out.h` |  |
| `CRISPEMBED_C2PA_KEY` | value | unset | value | tuning / config | `src/core/image_out.cpp`, `src/core/image_out.h` |  |
| `CRISPEMBED_CONV1X1_FAST` | on | off | bool | default-off experimental / opt-in | `src/core/cpu_ops.h` |  |
| `CRISPEMBED_CONV2D_GEMM` | value | unset | value | tuning / config | `src/core/cpu_ops.h` |  |
| `CRISPEMBED_CONV2D_MK` | value | unset | value | tuning / config | `src/core/cpu_ops.h` | consume (task 3 / R6 follow-on; NOT bitwise vs the reference — its acceptance is per-engine decoded output) and implies the GEMM path. |
| `CRISPEMBED_CONV2D_THREADS` | value | unset | value | tuning / config | `src/core/cpu_ops.h` |  |
| `CRISPEMBED_CONVDW_FAST` | on | off | bool | default-off experimental / opt-in | `src/core/cpu_ops.h` |  |
| `CRISPEMBED_CRISPEMBED_BENCH` | on | off | bool | debug | `src/crispembed.cpp` |  |
| `CRISPEMBED_DEBUG_ENCODE` | value | unset | string | debug | `src/crispembed.cpp` |  |
| `CRISPEMBED_DEBUG_TOKENS` | value | unset | string | debug | `src/crispembed.cpp` | Used by tests/parity_layers_bert.py to diff against an HF tokenizer without exposing a tokenize-only public API. |
| `CRISPEMBED_DECODER_PREFIX_CACHE` | value | unset | value | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_DOT_WIDE` | on | off | bool | default-off experimental / opt-in | `src/core/cpu_ops.h` | times per page. This is initialised once before main and reads as a plain load, so the branch is perfectly predicted. |
| `CRISPEMBED_EMBED_RAW_NORM` | on | off | bool | default-off experimental / opt-in | `src/crispembed.cpp` | uniform scale error is invisible to cosine parity. Print it on request — same lever as CRISPEMBED_DECODER_EMBED_RAW_NORM on the decoder path. |
| `CRISPEMBED_ENCODER_4D` | value | unset | string | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_ENCODER_4D_GROUP` | value | unset | int | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_ENCODER_NO_SWA` | value | unset | string | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_ENCODER_PACKED` | value | unset | string | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_ENCODER_PACK_MAXTOK` | value | unset | int | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_ENFORCE_LICENSE_GATE` | on | off | bool | default-off experimental / opt-in | `src/core/license_gate.h` |  |
| `CRISPEMBED_FOO_REF` | value | unset | path | tuning / config | `src/core/env_value.h` | if (const char * ref = core_env::value("CRISPEMBED_FOO_REF")) { ... } |
| `CRISPEMBED_GGUF_REPARSE` | value | unset | string | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_GPU_DEVICE` | value | unset | value | tuning / config | `src/core/gpu_backend_pref.h` |  |
| `CRISPEMBED_GPU_PREF_CPU_LEGACY` | value | unset | value | tuning / config | `src/core/gpu_backend_pref.h` |  |
| `CRISPEMBED_IMAGE_FORMAT` | value | unset | string | tuning / config | `src/core/image_out.h` |  |
| `CRISPEMBED_INIT_BENCH` | on | off | bool | debug | `src/core/init_bench.h` | Shared value-parsed semantics (set and not "0" => on); see core/env_gate.h. |
| `CRISPEMBED_KRAKEN_LINE_IMAGE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` |  |
| `CRISPEMBED_KV_ON_CPU` | on | off | bool | default-off experimental / opt-in | `src/core/kv_cache_opts.h` |  |
| `CRISPEMBED_KV_QUANT` | value | unset | value | tuning / config | `src/core/kv_cache_opts.h` |  |
| `CRISPEMBED_MARK_GENERATED` | value | unset | string | tuning / config | `src/core/provenance.h` |  |
| `CRISPEMBED_METAL_PIPELINE_CACHE_MAX_MB` | value | unset | value | tuning / config | `src/core/metal_pipeline_cache_policy.h` |  |
| `CRISPEMBED_METAL_RESIDENCY` | on | off | bool | default-off experimental / opt-in | `src/core/gguf_loader.cpp` |  |
| `CRISPEMBED_MOE_NO_REPEAT` | value | unset | value | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_OCR_POOL_SIZE` | value | unset | value | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_PAIR_ROBERTA_SEP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | (RoBERTa family; DeBERTa-v3 [CLS]/[SEP] and BERT keep one separator). CRISPEMBED_PAIR_ROBERTA_SEP=0 restores the single separator. |
| `CRISPEMBED_POS_EMBD_TRUNCATE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | max_position_embeddings - 2 and keeps the special tokens; so do we now. CRISPEMBED_POS_EMBD_TRUNCATE=0 restores the old (aborting) limit. |
| `CRISPEMBED_RAM_GUARD` | value | unset | value | tuning / config | `src/core/ram_guard.h` |  |
| `CRISPEMBED_RAM_GUARD_AVAILABLE_MB` | value | unset | int | tuning / config | `src/core/low_memory.h`, `src/core/ram_guard.h` |  |
| `CRISPEMBED_RERANK_POOLER_GELU_ERF` | value | unset | string | tuning / config | `src/crispembed.cpp` |  |
| `CRISPEMBED_SERVER_LEGACY_JSON` | value | unset | value | tuning / config | `src/core/json.h` |  |
| `CRISPEMBED_SHARED_GPU_BACKEND` | on | off | bool | default-off experimental / opt-in | `src/core/gpu_backend_pref.h` |  |
| `CRISPEMBED_SPARSE_KEEP_SPECIAL` | on | off | bool | default-off experimental / opt-in | `src/crispembed.cpp` | (below-bar panel: 0/77 identical term sets, min cosine 0.675 on "hello"). Default on; CRISPEMBED_SPARSE_KEEP_SPECIAL=1 restores the old output. |
| `CRISPEMBED_SPM_FUSE_UNK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | Unknown characters: one <unk> per run like HF. Every byte used to be an <unk> of its own; CRISPEMBED_SPM_FUSE_UNK=0 restores that. |
| `CRISPEMBED_STRICT_HPARAMS` | value | unset | value | tuning / config | `src/core/hparam_keys.h` |  |
| `CRISPEMBED_VERBOSE_OCR` | value | unset | value | debug | `src/crispembed.cpp` | Enable verbose logging via environment variable |
| `CRISPEMBED_VLM_FIT_MEMORY` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/core/vlm_fit.h` |  |
| `CRISPEMBED_VLM_MAX_NEW_TOKENS` | value | unset | int | tuning / config | `src/core/generation_bounds.h` |  |
| `CRISPEMBED_VLM_MEM_REPORT` | on | off | bool | default-off experimental / opt-in | `src/core/vlm_fit.h` |  |
| `CRISPEMBED_VLM_REPEAT_STOP` | value | unset | value | tuning / config | `src/core/generation_bounds.h` |  |
| `CRISPEMBED_WARN_UNK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` |  |
| `CRISPEMBED_WASM_Q8_0_ROUND` | on | off | bool | default-off experimental / opt-in | `src/crispembed.cpp` | value-parsed opt-in is enabled. Settings belong to this backend/context; changing another context's environment cannot rewrite an existing plan. |
| `CRISPEMBED_WORD_ALIGN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | CRISPEMBED_WORD_ALIGN=0 disables word alignment on every surface. |
| `CRISPEMBED_WORD_ALIGN_SENTENCES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | CRISPEMBED_WORD_ALIGN_SENTENCES=0 finds sentences that belong together by the links between their words, window by window, not by comparing all. |
| `CRISPEMBED_WORD_ALIGN_WINDOW` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/crispembed.cpp` | CRISPEMBED_WORD_ALIGN_WINDOW=0 always aligns texts as a whole, and drops what is too long for the encoder. |

### crispembed_diff

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DIFF_COS_THRESHOLD` | value | unset | value | tuning / config | `src/crispembed_diff.h` |  |
| `CRISPEMBED_DIFF_DUMP_DIR` | value | unset | path | debug | `src/crispembed_diff.h` | float32 <dir>/<name>.f32, so a summary number that looks wrong can be taken apart row by row outside the binary (row order, token count). |

### dat_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DAT_POSITIVE_TILE_BLEND` | on | off | bool | default-off experimental / opt-in | `src/dat_sr.cpp` |  |
| `CRISPEMBED_DAT_SR_BENCH` | on | off | bool | debug | `src/dat_sr.cpp` |  |

### decoder_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DECODER_EMBED_BENCH` | on | off | bool | debug | `src/decoder_embed.cpp` |  |
| `CRISPEMBED_DECODER_EMBED_RAW_NORM` | on | off | bool | default-off experimental / opt-in | `src/decoder_embed.cpp` | caller can see (the returned vector is unit-length by contract), so a uniform scale error is invisible to cosine parity. Print it on request. |
| `CRISPEMBED_DECODER_PREFIX_DEBUG` | on | off | bool | debug | `src/decoder_embed.cpp` |  |
| `CRISPEMBED_DUMP_LAYERS` | on | off | bool | debug | `src/crispembed.cpp`, `src/decoder_embed.cpp` |  |
| `CRISPEMBED_DUMP_LAYERS_GGUF` | value | unset | value | debug | `src/crispembed.cpp`, `src/decoder_embed.cpp` | tools/dump_encoder_reference.py: emb_ln_out == HF hidden_states[0], layer_i == HF hidden_states[i+1]. |
| `CRISPEMBED_SKIP_DEEPSTACK` | on | off | bool | default-off experimental / opt-in | `src/decoder_embed.cpp` | splice + 3D MRoPE. If parity improves with DEEPSTACK_OFF=1, the bug is in the deepstack hook; otherwise look at splice / MRoPE. |

### deepseek_ocr2

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DEEPSEEK_OCR2_BENCH` | on | off | bool | debug | `src/deepseek_ocr2.cpp` | ppocrv6 convention, without ppocrv6's stage-entry correction: no stage here loads anything). |
| `CRISPEMBED_DEEPSEEK_OCR2_TRACE_OUT` | value | unset | path | debug | `src/deepseek_ocr2.cpp` |  |

### dewarp

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DEWARP_BENCH` | on | off | bool | debug | `src/dewarp.cpp` |  |

### diacritizer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DIACRITIZER` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/diacritizer.cpp` | CRISPEMBED_DIACRITIZER=0 turns off the engine for Hebrew and Arabic marks. |
| `CRISPEMBED_DIACRITIZER_GREEK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/diacritizer.cpp` | CRISPEMBED_DIACRITIZER_GREEK=0 leaves out what makes Greek look as it is printed (grave, one accent, NFC). |

### doc_split

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DOC_SPLIT` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/doc_split.cpp` | CRISPEMBED_DOC_SPLIT=0 disables document splitting on every surface. |

### easyocr_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EASYOCR_ALLOWLIST` | value | unset | value | tuning / config | `src/easyocr_ocr.cpp` | EasyOCR Reader excludes characters outside its language set and renormalizes the remaining probabilities. Keep the CTC blank at 0. |
| `CRISPEMBED_EASYOCR_CONTRAST_RETRY` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/easyocr_ocr.cpp` | strictly more confident. Default on; CRISPEMBED_EASYOCR_CONTRAST_RETRY=0 keeps the single pass. |
| `CRISPEMBED_EASYOCR_FLOOR_WIDTH` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/easyocr_ocr.cpp` | matched Python on only 1/2, 6/11 and 21/36 page lines (fox, scan_strip, scan_page_pd) against 2/2, 11/11 and 36/36 with truncation. |
| `CRISPEMBED_EASYOCR_LIBPNG_GREY` | on | off | bool | default-off experimental / opt-in | `src/easyocr_ocr.cpp` | Python's readtext(<png path>); it differs by -1 on ~half the pixels of a scan and is only meaningful when the pixels came from a PNG file. |
| `CRISPEMBED_EASYOCR_LSTM_STATE_RESET` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/easyocr_ocr.cpp` | Default on; CRISPEMBED_EASYOCR_LSTM_STATE_RESET=0 restores the legacy first-match reset for A/B only. |
| `CRISPEMBED_EASYOCR_POISON_COMPUTE` | on | off | bool | default-off experimental / opt-in | `src/easyocr_ocr.cpp` | allocation (macOS, Metal, mmap-backed glibc) and stale only when glibc reuses a freed heap block — which is how the x86 CPU line drop surfaced. |

### easyocr_pipeline

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EASYOCR_DEBUG_REGIONS` | on | off | bool | debug | `src/easyocr_pipeline.cpp` | stderr line per recognized region. Added for the CUDA audit, where the x86 CPU arm dropped a line that CUDA, Metal and the M1 CPU all keep. |
| `CRISPEMBED_EASYOCR_STAGE_BENCH` | on | off | bool | debug | `src/easyocr_pipeline.cpp` | recognize call itself, and counts how many width rebuilds the page actually triggered -- the number EASYOCR_WIDTH_SORT exists to reduce. |

### esrgan_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ESRGAN_BENCH` | on | off | bool | debug | `src/esrgan_sr.cpp` |  |
| `CRISPEMBED_ESRGAN_GPU` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/esrgan_sr.cpp` |  |
| `CRISPEMBED_ESRGAN_TILE` | value | unset | int | tuning / config | `src/esrgan_sr.cpp` |  |

### eynollah_common

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EYNOLLAH_WINOGRAD` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/eynollah_common.h` |  |

### eynollah_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EYNOLLAH_OCR` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/eynollah_ocr.cpp` |  |

### eynollah_seg

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EYNOLLAH_COLUMNS` | value | unset | int | tuning / config | `src/eynollah_seg.cpp` |  |
| `CRISPEMBED_EYNOLLAH_SEG` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/eynollah_seg.cpp` |  |

### face_align

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_FACE_ALIGN_BENCH` | on | off | bool | debug | `src/face_align.cpp` |  |

### fireredpunc

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_FIREREDPUNC_HF_TOK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/fireredpunc.cpp` |  |
| `CRISPEMBED_FIREREDPUNC_SEP` | on | off | bool | default-off experimental / opt-in | `src/fireredpunc.cpp` |  CRISPEMBED_FIREREDPUNC_SEP=1 restores the old shape for bisection. |

### gemma_decision

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_GEMMA_DECISION` | on | off | bool | default-off experimental / opt-in | `src/gemma_decision.cpp` |  |
| `CRISPEMBED_GEMMA_DECISION_DUMP` | on | off | bool | debug | `src/gemma_decision.cpp` |  |
| `CRISPEMBED_GEMMA_DECISION_DUMP_PATH` | value | unset | path | debug | `src/gemma_decision.cpp` |  |
| `CRISPEMBED_GEMMA_DECISION_F32_DOT` | on | off | bool | default-off experimental / opt-in | `src/gemma_decision.cpp` |  |
| `CRISPEMBED_GEMMA_DECISION_LEGACY_GELU` | on | off | bool | default-off experimental / opt-in | `src/gemma_decision.cpp` |  |

### gliner_ner

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_FORCE_CPU` | value | unset | string | tuning / config | `src/crispembed.cpp`, `src/gliner_ner.cpp` | Init backend |
| `CRISPEMBED_GLINER_BENCH` | on | off | bool | debug | `src/gliner_ner.cpp` |  |

### glm_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_GLM_OCR_ATTN_CHUNK_MB` | value | unset | int | tuning / config | `src/glm_ocr.cpp` |  |
| `CRISPEMBED_GLM_OCR_BENCH` | on | off | bool | debug | `src/glm_ocr.cpp` |  |
| `CRISPEMBED_GLM_OCR_MAX_PIXELS` | value | unset | float | tuning / config | `src/glm_ocr.cpp` |  |
| `CRISPEMBED_GLM_OCR_SCALAR_MERGER` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` |  |
| `CRISPEMBED_GLM_OCR_TORCH_RESIZE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/glm_ocr.cpp` |  |

### got_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_GOT_OCR_BENCH` | on | off | bool | debug | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_DEBUG` | on | off | bool | debug | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_DUMP_DIR` | value | unset | path | debug | `src/got_ocr.cpp` | diagnostic: pixels + ids |
| `CRISPEMBED_GOT_OCR_FORCE_IDS` | value | unset | value | tuning / config | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_LOGITS_OUT` | value | unset | path | tuning / config | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_NO_REPEAT_NGRAM` | value | unset | int | tuning / config | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_ORIG_NGRAM` | on/off | per-gate default | bool | tuning / config | `src/got_ocr.cpp` | No-repeat-ngram rule (see the gate block above argmax_no_repeat_ngram). |
| `CRISPEMBED_GOT_OCR_ORIG_SYSTEM` | on/off | per-gate default | bool | tuning / config | `src/got_ocr.cpp` | second line keeps 8 spaces of source indentation; tiktoken splits that into 286 ("       ", 7 spaces) + 1446 (" You"). |
| `CRISPEMBED_GOT_OCR_PIL_BICUBIC` | on/off | per-gate default | bool | tuning / config | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_SCALAR_NECK` | on | off | bool | default-off experimental / opt-in | `src/got_ocr.cpp` |  |
| `CRISPEMBED_GOT_OCR_SCALAR_PATCH` | on | off | bool | default-off experimental / opt-in | `src/got_ocr.cpp` |  |

### granite_vision_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_GRANITE_ANYRES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_BICUBIC` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_CPU` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_LLM_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` | last token's per-layer hidden states — the gv_llm_decode_step scalar path does NOT exercise the graph, so this is the only way to diff it. |
| `CRISPEMBED_GRANITE_LLM_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_OCR_BENCH` | on | off | bool | debug | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_TORCH_RESIZE` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` | Exact processor pixels help the F16 parity probe but regrouped census headings on Q8. |
| `CRISPEMBED_GRANITE_VIS_DBG` | on | off | bool | debug | `src/granite_vision_ocr.cpp` |  |
| `CRISPEMBED_GRANITE_VIS_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/granite_vision_ocr.cpp` | F16-table gelu + Q8_0-quantized activations in the attn matmuls — is fixed inside gv_run_vit_graph via explicit F32 gelu + CPU F32 weight casts.) |

### hat_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_HAT_SR_BENCH` | on | off | bool | debug | `src/hat_sr.cpp` |  |

### heocr_crnn_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_HEOCR_CRNN_BENCH` | on | off | bool | debug | `src/heocr_crnn_ocr.cpp` |  |

### heocr_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_HEOCR_BENCH` | on | off | bool | debug | `src/heocr_ocr.cpp` |  |

### hmer_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_HMER_BENCH` | on | off | bool | debug | `src/hmer_ocr.cpp` |  |

### inpaint

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INPAINT_PROFILE` | on | off | bool | debug | `src/inpaint.cpp`, `src/inpaint_graph.cpp`, `src/latent_inpaint.cpp` +1 | endif |
| `CRISPEMBED_INPAINT_SHA256_ACCEL` | on | off | bool | default-off experimental / opt-in | `src/inpaint.cpp`, `src/latent_inpaint.cpp` |  |
| `CRISPEMBED_MIGAN` | on/value | off | string | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp`, `src/inpaint.cpp`, `src/migan.cpp` +1 | Both init and run require core_env::on("CRISPEMBED_MIGAN"). The expected |
| `CRISPEMBED_MIGAN512` | on | off | bool | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp`, `src/inpaint.cpp`, `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_QUANT` | on | off | bool | default-off experimental / opt-in | `src/inpaint.cpp`, `src/migan.cpp`, `src/migan.h` | core_env::on("CRISPEMBED_MIGAN_QUANT") and the reviewed F32 GGUF SHA. |

### inpaint_graph

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INPAINT_BACKEND` | value | unset | value | tuning / config | `src/inpaint_graph.cpp` |  |
| `CRISPEMBED_INPAINT_CPU_ATTENTION_TILES` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph.cpp` |  |
| `CRISPEMBED_INPAINT_CPU_DEPTHWISE` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph.cpp` |  |
| `CRISPEMBED_INPAINT_FAST` | on | off | bool | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp`, `src/inpaint_graph.cpp`, `src/migan.cpp` |  |
| `CRISPEMBED_INPAINT_GEMM_LAYOUT` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph.cpp` |  |
| `CRISPEMBED_INPAINT_REFLECT_GATHER` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph.cpp` |  |

### inpaint_graph_spectral

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INPAINT_CPU_FFT` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph_spectral.cpp` |  |
| `CRISPEMBED_INPAINT_CPU_GLA` | on | off | bool | default-off experimental / opt-in | `src/inpaint_graph_spectral.cpp` | Default-off measured CPU candidate. CUDA/Metal keep the portable graph: their native GLA support/geometry differs and is not qualified here. |

### inpaint_weights

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INPAINT_QUANT` | on | off | bool | default-off experimental / opt-in | `src/inpaint_weights.cpp` |  |
| `CRISPEMBED_INPAINT_QUANT_MATMUL` | on | off | bool | default-off experimental / opt-in | `src/inpaint_weights.cpp` |  |

### instructir

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INSTRUCTIR_BENCH` | on | off | bool | debug | `src/instructir.cpp` |  |
| `CRISPEMBED_INSTRUCTIR_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/instructir.cpp` |  |
| `CRISPEMBED_INSTRUCTIR_TILE` | value | unset | int | tuning / config | `src/instructir.cpp` |  |

### internvl2_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INTERNVL25_2B_PROMPT` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_ADD_BOS` | value | unset | int | tuning / config | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_BENCH` | on | off | bool | debug | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_F32_EXACT` | on | off | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_GELU_ERF` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_GREEDY` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_HERMES2_OCR_PROMPT` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_MAX_PIXELS` | value | unset | value | tuning / config | `src/internvl2_ocr.cpp` | Allow runtime override for CPU-friendly inference (fewer tiles = faster) |
| `CRISPEMBED_INTERNVL2_PIL_RESIZE` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_PRECISION_MODE` | value | unset | value | tuning / config | `src/internvl2_ocr.cpp` |  |
| `CRISPEMBED_INTERNVL2_PROMPT` | value | unset | value | tuning / config | `src/internvl2_ocr.cpp` | description, a verbatim transcription, or an immediate <\|end\|> depending only on the instruction, and that is only findable by trying. |
| `CRISPEMBED_MAX_PIXELS` | value | unset | int | tuning / config | `src/internvl2_ocr.cpp`, `src/lightonocr.cpp`, `src/marker.cpp` +1 | A max-pixel override would change the pinned processor and is rejected for this bounded qualification lane rather than silently approximated. |

### josev2b_answer_serializer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_JOSEV_ANSWER_SERIALIZER` | on | off | bool | default-off experimental / opt-in | `src/josev2b_answer_serializer.cpp` |  |

### josev2b_backbone

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_JOSEV_BACKBONE` | on | off | bool | default-off experimental / opt-in | `src/josev2b_backbone.cpp`, `src/josev2b_composed.cpp`, `src/qwen35_decoder.cpp` |  |
| `CRISPEMBED_JOSEV_QUANT` | on | off | bool | default-off experimental / opt-in | `src/josev2b_backbone.cpp`, `src/josev2b_composed.cpp`, `src/josev2b_text_frontend.cpp` |  |
| `CRISPEMBED_QWEN35_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/josev2b_backbone.cpp` +27 | else |
| `CRISPEMBED_QWEN35_QUANT` | on | off | bool | default-off experimental / opt-in | `src/josev2b_backbone.cpp`, `src/lighton4b_bf16_dequant_weights.h`, `src/lighton4b_native_context.h` +4 |  |

### josev2b_composed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_JOSEV_COMPOSED` | on | off | bool | default-off experimental / opt-in | `src/josev2b_composed.cpp` |  |
| `CRISPEMBED_JOSEV_HEAD` | on | off | bool | default-off experimental / opt-in | `src/josev2b_composed.cpp`, `src/josev2b_head.cpp`, `src/josev2b_head.h` | No backend fallback. Both init/run require core_env::on("CRISPEMBED_JOSEV_HEAD"). |
| `CRISPEMBED_JOSEV_PACKED` | on | off | bool | default-off experimental / opt-in | `src/josev2b_composed.cpp`, `src/josev2b_head.cpp`, `src/josev2b_text_frontend.cpp` |  |

### josev2b_text_frontend

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_JOSEV_TEXT_FRONTEND` | on | off | bool | default-off experimental / opt-in | `src/josev2b_text_frontend.cpp` |  |

### kie_pipeline

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_KIE_PIPELINE_BENCH` | on | off | bool | debug | `src/kie_pipeline.cpp` |  |

### kraken_blla

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_BLLA_KRAKEN_ORDER` | on | off | bool | default-off experimental / opt-in | `src/kraken_blla.cpp` | The column order above stays the default for left-to-right pages. |
| `CRISPEMBED_BLLA_MAX_HEIGHT` | value | unset | int | tuning / config | `src/kraken_blla.cpp` |  |
| `CRISPEMBED_KRAKEN_BLLA` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/kraken_blla.cpp` |  |

### latent_inpaint

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_INPAINT_GRAPH` | on | off | bool | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp`, `src/latent_inpaint.cpp`, `src/migan.cpp` |  |
| `CRISPEMBED_MOEBIUS` | value | unset | string | tuning / config | `examples/cli/inpaint_cli.cpp`, `src/latent_inpaint.cpp`, `src/latent_inpaint_unet.cpp` |  |
| `CRISPEMBED_PIXELHACKER` | value | unset | string | tuning / config | `examples/cli/inpaint_cli.cpp`, `src/latent_inpaint.cpp`, `src/latent_inpaint_unet.cpp` |  |

### latent_inpaint_graph_unet

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEBIUS_LOCAL_PAD_GEMM` | on | off | bool | default-off experimental / opt-in | `src/latent_inpaint_graph_unet.cpp` |  |
| `CRISPEMBED_MOEBIUS_LOCAL_REASSOC` | on | off | bool | default-off experimental / opt-in | `src/latent_inpaint_graph_unet.cpp` |  |
| `CRISPEMBED_MOEBIUS_RELATIVE_REASSOC` | on | off | bool | default-off experimental / opt-in | `src/latent_inpaint_graph_unet.cpp` |  |

### layout_detect

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LAYOUT_DEBUG` | on | off | bool | debug | `src/layout_detect.cpp` | Backbone Verify stem weight is the folded version |
| `CRISPEMBED_LAYOUT_DETECT_BENCH` | on | off | bool | debug | `src/layout_detect.cpp` |  |
| `CRISPEMBED_LAYOUT_GPU_HP_MM` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/layout_detect.cpp` |  |
| `CRISPEMBED_LAYOUT_GPU_PREC_F32` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/layout_detect.cpp` | heron/: regions equal CPU on 5/5 pages, the half-tile default added a German region); CRISPEMBED_LAYOUT_GPU_PREC_F32=0 / CRISPEMBED_LAYOUT_GPU_HP_MM=0 opt out. |
| `CRISPEMBED_LAYOUT_VALPROJ_GPU` | value | unset | value | tuning / config | `src/layout_detect.cpp` |  |
| `CRISPEMBED_OXR` | on/value | off | value | default-off experimental / opt-in | `crispembed/tests/ocr_stage_api.rs`, `examples/cli/main.cpp`, `examples/server/server.cpp` +5 | OXR License gate (Apache-2.0 plus additional terms, licenses/oxr-LICENSE), identical to src/oxr_ocr.cpp: every surface loading these weights. |
| `CRISPEMBED_OXR_LAYOUT_DW_DIRECT` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/layout_detect.cpp` | GPU forwards default to the direct kernel (region-exact on Metal, faster); CRISPEMBED_OXR_LAYOUT_DW_DIRECT=0 restores im2col there. CPU default unchanged. |
| `CRISPEMBED_OXR_LAYOUT_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/layout_detect.cpp` |  |
| `CRISPEMBED_OXR_LAYOUT_GPU_HP_MM` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/layout_detect.cpp` | process-wide; an explicit GGML_METAL_PREC_F32_MM wins). Opt out with CRISPEMBED_OXR_LAYOUT_GPU_HP_MM=0 (mat-vec PREC_F32 route, ~2.5x slower). |
| `CRISPEMBED_OXR_LAYOUT_GPU_PREC_F32` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/layout_detect.cpp` |  |
| `CRISPEMBED_OXR_LAYOUT_GPU_SPLIT_F16` | on | off | bool | default-off experimental / opt-in | `src/layout_detect.cpp` |  |
| `CRISPEMBED_OXR_LAYOUT_MM_SHAPES` | on | off | bool | default-off experimental / opt-in | `src/layout_detect.cpp` | diagnostic: GEMM shapes and FLOPs |
| `CRISPEMBED_OXR_LAYOUT_TRACE` | on | off | bool | debug | `src/layout_detect.cpp` |  |

### lfm2_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LFM2_EMBED_BENCH` | on | off | bool | debug | `src/lfm2_embed.cpp` |  |
| `CRISPEMBED_LFM2_ENCODER` | off/on/set | mixed (see code) | bool | default-off experimental / opt-in | `crispembed/tests/lfm2_encoder_live.rs`, `src/lfm2_embed.cpp` | Added special tokens bypass byte-level pre-tokenization, exactly as in HF tokenizer.json. Split ordinary spans before BPE, preserving spaces. |
| `CRISPEMBED_LFM2_F32_DOT` | on | off | bool | default-off experimental / opt-in | `src/lfm2_embed.cpp` |  |
| `CRISPEMBED_LFM2_F32_MATMUL` | on | off | bool | default-off experimental / opt-in | `src/lfm2_embed.cpp` |  |

### lighton4b_attention_block

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_ATTENTION_BLOCK` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_attention_block.h`, `src/lighton4b_decoder_compose.h` |  |

### lighton4b_bf16_dequant_weights

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_BF16_QUANT_WEIGHTS` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_bf16_dequant_weights.h`, `src/lighton4b_physical_f16_attention.h`, `src/lighton4b_physical_rope.h` +1 | else |
| `CRISPEMBED_LIGHTON4B_NATIVE_CONTEXT` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_bf16_dequant_weights.h`, `src/lighton4b_native_context.h`, `src/lighton4b_physical_native_ops.h` +1 |  |
| `CRISPEMBED_LIGHTON4B_QUANT` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_bf16_dequant_weights.h`, `src/lighton4b_model_owner.h`, `src/lighton4b_native_context.h` +4 | Converter stores all norms/biases in F32 in both F16 recipes. Frozen Q8/Q4 candidates protect every vision tensor as F32. |

### lighton4b_bf16_linear

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_BF16_LINEAR` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_bf16_linear.h`, `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_physical_f16_attention.h` +3 |  |

### lighton4b_decoder_compose

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_DECODER_COMPOSE` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_decoder_compose.h` |  |
| `CRISPEMBED_LIGHTON4B_LINEAR_BLOCK` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_decoder_compose.h`, `src/lighton4b_linear_block.h` |  |
| `CRISPEMBED_QWEN35_GDN_GROUPED_HEADS` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_decoder_compose.h`, `src/lighton4b_linear_block.h`, `src/nuqta_ocr_native.cpp` +2 |  |

### lighton4b_gdn_out_q6_recipe

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_MIXED_GDN_OUT_Q6` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_gdn_out_q6_recipe.h`, `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_native_context.h` |  |

### lighton4b_gguf_inspection

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_GGUF_INSPECTION` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_gguf_inspection.h` |  |
| `CRISPEMBED_LIGHTON4B_VISION_OWNER` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_gguf_inspection.h`, `src/lighton4b_image_compose.h`, `src/lighton4b_physical_f16_vision.h` +1 |  |
| `CRISPEMBED_QWEN35_LIGHTON4B_MODEL_OWNER` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_gguf_inspection.h`, `src/lighton4b_model_owner.h` |  |
| `CRISPEMBED_QWEN35_LIGHTON4B_TEXT_OWNER` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_gguf_inspection.h`, `src/qwen35_lighton4b_text.h` | Experimental, default off; borrowed tensor metadata only, never inference admission. |

### lighton4b_head_bf16

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_HEAD_BF16` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_head_bf16.h`, `src/lighton4b_physical_f16_attention.h`, `src/lighton4b_physical_rope.h` +1 |  |

### lighton4b_hf_tiled_out

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_HF_TILED_OUT` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h` | else |
| `CRISPEMBED_LIGHTON4B_IMATRIX_Q4KM_Q6HEAD` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_native_context.h`, `src/lighton4b_q6_policy.h` |  |
| `CRISPEMBED_LIGHTON4B_MIXED_ATTN_Q8_FFN_Q4` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_native_context.h` |  |
| `CRISPEMBED_LIGHTON4B_MIXED_GDN_OUT_Q8` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_native_context.h` |  |
| `CRISPEMBED_LIGHTON4B_Q6_K` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_physical_native_ops.h`, `src/lighton4b_q6_policy.h` | else |
| `CRISPEMBED_LIGHTON4B_UPSTREAM_PHYSICAL` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_hf_tiled_out.h`, `src/lighton4b_physical_f16_attention.h`, `src/lighton4b_physical_f16_vision.cpp` +3 | else |

### lighton4b_image_compose

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_IMAGE_COMPOSE` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_image_compose.h`, `src/lighton4b_physical_f16_vision.cpp`, `src/lighton4b_physical_f16_vision.h` +1 |  |
| `CRISPEMBED_LIGHTON4B_PHYSICAL_PILLOW_RESIZE` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_image_compose.h`, `src/lighton4b_physical_f16_vision.cpp`, `src/lighton4b_physical_f16_vision.h` +1 |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_image_compose.h`, `src/lighton4b_vision_bf16.cpp` |  |

### lighton4b_native_context

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_UPSTREAM_PHYSICAL_Q6` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_native_context.h`, `src/lighton4b_upstream_physical_semantics.h` |  |

### lighton4b_parallel_dequant

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PARALLEL_DEQUANT` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_parallel_dequant.h` |  |

### lighton4b_physical_f16_attention

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_F16_ATTENTION` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_f16_attention.h` |  |

### lighton4b_physical_f16_vision

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_F16_VISION` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_f16_vision.h` |  |

### lighton4b_physical_gdn_source_ops

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_GDN_SOURCE_OPS` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_gdn_source_ops.h` | else |

### lighton4b_physical_native_ops

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_NATIVE_OPS` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_native_ops.h` |  |
| `CRISPEMBED_LIGHTON4B_PHYSICAL_NATIVE_OPS_ABLATION` | value | unset | string | tuning / config | `src/lighton4b_physical_native_ops.h` |  |
| `CRISPEMBED_LIGHTON4B_PHYSICAL_Q4_REPACK` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_native_ops.h` |  |

### lighton4b_physical_q6_tiled

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_Q6_TILED` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_q6_tiled.h` | else |

### lighton4b_physical_rope

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_ROPE` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_rope.h` |  |

### lighton4b_physical_swiglu

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_SWIGLU` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_physical_swiglu.h` | else |

### lighton4b_rotary_table

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_VISION_BF16_ROTARY_TABLE` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_rotary_table.h` |  |

### lighton4b_source_prefill_chunks

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_PHYSICAL_SOURCE_PREFILL` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_source_prefill_chunks.h` | else |
| `CRISPEMBED_LIGHTON4B_PHYSICAL_SOURCE_PREFILL_ALIGNED` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_source_prefill_chunks.h` | else |

### lighton4b_tokenizer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_FRONTEND` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_tokenizer.cpp` |  |

### lighton4b_vision_bf16

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTON4B_VISION_BF16_ATTENTION` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_CONV` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_FMA_NORM` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_GELU_AVX2` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_LINEAR` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_MERGER_ERF_AVX2` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_NORM` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_PATCH_LINEAR` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_ROTARY_AVX2` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |
| `CRISPEMBED_LIGHTON4B_VISION_BF16_SOFTMAX_AVX2` | on | off | bool | default-off experimental / opt-in | `src/lighton4b_vision_bf16.cpp` |  |

### lightonocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTONOCR2_HF_PARITY` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp`, `src/lightonocr3_profile.h` |  |
| `CRISPEMBED_LIGHTONOCR3` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR3_GROUNDING` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_BENCH` | on | off | bool | debug | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_DEBUG` | on | off | bool | debug | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` | --gpu-backend); CRISPEMBED_LIGHTONOCR_FORCE_CPU=1 overrides it, matching the *_FORCE_CPU convention of every sibling engine. |
| `CRISPEMBED_LIGHTONOCR_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_MAX_PIXELS` | value | unset | value | tuning / config | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_NO_FLASH` | value | unset | value | tuning / config | `src/lightonocr.cpp` |  |
| `CRISPEMBED_LIGHTONOCR_NO_KV` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` | define LOCR_DEBUG env_flag("CRISPEMBED_LIGHTONOCR_DEBUG") |
| `CRISPEMBED_LIGHTONOCR_SCALAR_PATCH` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` | Scalar fallback gated by env var |
| `CRISPEMBED_LIGHTON_DUMP` | value | unset | value | debug | `src/lightonocr.cpp` |  |

### lightonocr3_profile

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LIGHTONOCR3_KV_F32` | on | off | bool | default-off experimental / opt-in | `src/lightonocr3_profile.h` |  |
| `CRISPEMBED_LIGHTONOCR3_PIXTRAL_EPS` | on | off | bool | default-off experimental / opt-in | `src/lightonocr3_profile.h` | Pinned Pixtral uses 1e-5 for ln_pre and both norms in every vision block. Preserve the historical path and every legacy profile unless opted in. |

### lilt_kie

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_LILT_KIE_BENCH` | on | off | bool | debug | `src/lilt_kie.cpp` |  |

### marker

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MARKER` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp` |  |
| `CRISPEMBED_MARKER_ARTIFACTS` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_backend.cpp` |  |
| `CRISPEMBED_MARKER_GLYPHLESS_TEXT` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_backend.cpp` |  |
| `CRISPEMBED_MARKER_INCREMENTAL` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp` |  |
| `CRISPEMBED_MARKER_MULTILINGUAL_NORMALIZE` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_document.cpp` |  |
| `CRISPEMBED_MARKER_REFERENCES` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_backend.cpp`, `src/marker_document.cpp` |  |
| `CRISPEMBED_MARKER_REPETITION_CHECK` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_document.cpp` | Values are parsed identically to their production paths; passwords and absolute paths are deliberately absent from the serialized identity. |
| `CRISPEMBED_MARKER_SOURCE_LINKS` | on | off | bool | default-off experimental / opt-in | `src/marker.cpp`, `src/marker_document.cpp` |  |
| `CRISPEMBED_NO_KV_CACHE` | on/value | off | value | default-off experimental / opt-in | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_FORCE_FROM_CALL` | value | unset | int | tuning / config | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_FORCE_IDS` | value | unset | value | tuning / config | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_METAL_FA` | off/value | ON (opt-out `=0`) | value | production default (opt-out) | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_METAL_SPLIT_K` | on/value | off | value | default-off experimental / opt-in | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` | tiles keep it at 0.9996 (tests/results/mineru25/metal-m1). =0 restores ggml-metal's default kernels for either profile. |
| `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM` | value | unset | value | tuning / config | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_REF` | value | unset | path | tuning / config | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_TELEOCR` | on/value | off | string | default-off experimental / opt-in | `crispembed/tests/ocr_stage_api.rs`, `examples/cli/main.cpp`, `examples/server/server.cpp` +4 |  |
| `CRISPEMBED_TELEOCR_GPU` | off/on/value | mixed (see code) | value | default-off experimental / opt-in | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_TELEOCR_METAL_F32_MATMUL` | off/value | ON (opt-out `=0`) | value | production default (opt-out) | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_TELEOCR_REUSE_DECODE_GRAPH` | on/value | off | value | default-off experimental / opt-in | `src/marker.cpp`, `src/qwen2vl_ocr.cpp` |  |

### math_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MATH_OCR_BENCH` | on | off | bool | debug | `src/math_ocr.cpp` |  |
| `CRISPEMBED_TROCR_BYTE_LEVEL_BPE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/math_ocr.cpp` |  |
| `CRISPEMBED_TROCR_PILLOW` | on | off | bool | default-off experimental / opt-in | `src/math_ocr.cpp` |  |
| `CRISPEMBED_TROCR_RGB` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/math_ocr.cpp` |  |

### migan

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MIGAN_BATCH` | value | unset | int | tuning / config | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_CPU_KERNELS` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_DEQUANT_WEIGHTS` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_FAST_MATMUL` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` | Default keeps the F32 precision hint (Metal: F32 mul_mv_ext/_hp kernels). |
| `CRISPEMBED_MIGAN_GPU` | on | off | bool | default-off experimental / opt-in | `examples/cli/inpaint_cli.cpp`, `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_GPU_PAD_K` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_GPU_PAD_REWRITE` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_GPU_ROLL_PAD` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_GPU_SWAP_POINTWISE` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |
| `CRISPEMBED_MIGAN_GPU_TRANSPOSE_POINTWISE` | on | off | bool | default-off experimental / opt-in | `src/migan.cpp` |  |

### mineru_model_profile

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MINERU25_PRO` | on/value | off | value | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/mineru_model_profile.h` +1 |  |
| `CRISPEMBED_MINERU25_PRO_2605` | value | unset | value | tuning / config | `src/mineru_model_profile.h` |  |

### mineru_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MINERU25_PRO_FULL_DOC` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/mineru_ocr.cpp` |  |

### minicpm_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MINICPM_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/minicpm_ocr.cpp` +1 | 'minicpm-ocr' registry alias (same default as the HTTP server). The decoder reuses the qwen35 kernels, so both gates are still required. |
| `CRISPEMBED_MINICPM_OCR_DUMP` | value | unset | string | debug | `src/minicpm_ocr.cpp` |  |
| `CRISPEMBED_MINICPM_OCR_FORCE_IDS` | value | unset | string | tuning / config | `src/minicpm_ocr.cpp` |  |
| `CRISPEMBED_MINICPM_OCR_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/minicpm_ocr.cpp`, `src/qwen35_graph_decoder.cpp` | Snapshot once for the entire request. Never silently fall back after a candidate failure, which would mix arithmetic within one decode. |
| `CRISPEMBED_MINICPM_OCR_LOGITS_OUT` | value | unset | path | tuning / config | `src/minicpm_ocr.cpp` |  |
| `CRISPEMBED_MINICPM_OCR_LOW_MEMORY` | value | unset | value | tuning / config | `src/minicpm_ocr.cpp` |  |
| `CRISPEMBED_MINICPM_OCR_TIMING` | on | off | bool | debug | `src/minicpm_ocr.cpp` |  |
| `CRISPEMBED_MINICPM_OCR_VISION_BATCH` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/minicpm_ocr.cpp`, `src/minicpm_ocr_vision.cpp` | CRISPEMBED_MINICPM_OCR_VISION_BATCH (default on since 2026-11-02, =0 opts out): equally sized consecutive parts (the slices) run as one graph of independent ... |
| `CRISPEMBED_MINICPM_OCR_VISION_F32` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/minicpm_ocr.cpp`, `src/minicpm_ocr_vision.cpp` | copies: F16 vision products and the "exact" decoder matmul, both token-identical on the measured panels. CRISPEMBED_MINICPM_OCR_LOW_MEMORY=1 forces this, =0 ... |
| `CRISPEMBED_QWEN35_GRAPH_DECODER` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/minicpm_ocr.cpp`, `src/qwen35_graph_kv_decoder.cpp` | Graph decoder default on for MiniCPM since 2026-11-02 (=0 opts out); it yields to the exclusive stateless CRISPEMBED_MINICPM_OCR_GRAPH candidate unless force... |
| `CRISPEMBED_QWEN35_WEIGHT_CACHE` | on | off | bool | default-off experimental / opt-in | `src/minicpm_ocr.cpp`, `src/qwen35_linear.cpp`, `src/qwen35_ocr.cpp` |  |

### minicpm_ocr_vision

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MINICPM_OCR_VISION_FLASH` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/minicpm_ocr_vision.cpp` | explicit softmax(QK^T)V. Default on since the 2026-11-02 A/B (5 parity cases + 20 real scans, IDs identical); CRISPEMBED_MINICPM_OCR_VISION_FLASH=0 opts out. |

### mixtex_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MIXTEX_BENCH` | on | off | bool | debug | `src/mixtex_ocr.cpp` |  |
| `CRISPEMBED_MIXTEX_DEBUG` | on | off | bool | debug | `src/mixtex_ocr.cpp` | Diff: after self-attention (step 0, layer 0) |
| `CRISPEMBED_MIXTEX_TRACE` | on | off | bool | debug | `src/mixtex_ocr.cpp` |  |

### moedern_colbert

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEDERN_COLBERT` | on | off | bool | default-off experimental / opt-in | `src/moedern_colbert.cpp`, `src/moedern_family_engine.cpp`, `src/moedern_text.cpp` +1 |  |

### moedern_family_engine

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEDERN_FAMILY` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text.cpp`, `src/moedern_text_frontend.cpp` | else |
| `CRISPEMBED_MOEDERN_FAST` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text.cpp`, `src/moedern_text_frontend.cpp` | CRISPEMBED_MOEDERN_FAST lifts the one/two-thread bound for the family fast path only. |
| `CRISPEMBED_MOEDERN_Q4_K_MIXED` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text_frontend.cpp` | Default-off mixed recipe variant of the padded Q4_K profile. |
| `CRISPEMBED_MOEDERN_Q4_K_PADDED` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text.cpp`, `src/moedern_text_frontend.cpp` |  |
| `CRISPEMBED_MOEDERN_Q8_0` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text.cpp`, `src/moedern_text_frontend.cpp` |  |
| `CRISPEMBED_MOEDERN_QUANT` | on | off | bool | default-off experimental / opt-in | `src/moedern_family_engine.cpp`, `src/moedern_text_frontend.cpp` | Quantized weights are opt-in and only for the fast graph path. |

### moedern_text

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEDERN_PACKED` | on | off | bool | default-off experimental / opt-in | `src/moedern_text.cpp`, `src/moedern_text_frontend.cpp` |  |
| `CRISPEMBED_MOEDERN_TEXT_COMPOSED` | on | off | bool | default-off experimental / opt-in | `src/moedern_text.cpp` |  |

### moedern_text_api

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEDERN_PUBLIC_TEXT` | on | off | bool | default-off experimental / opt-in | `src/moedern_text_api.cpp` |  |

### moedern_text_frontend

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MOEDERN_TEXT_FRONTEND` | on | off | bool | default-off experimental / opt-in | `src/moedern_text_frontend.cpp` |  |

### muharaf_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MUHARAF_BENCH` | on | off | bool | debug | `src/muharaf_ocr.cpp` |  |
| `CRISPEMBED_MUHARAF_LM` | set/value | unset | value | tuning / config | `examples/cli/main.cpp`, `src/muharaf_ocr.cpp` | else |

### nafnet_denoise

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_NAFNET_BENCH` | on | off | bool | debug | `src/nafnet_denoise.cpp` |  |
| `CRISPEMBED_NAFNET_TILE` | value | unset | int | tuning / config | `src/nafnet_denoise.cpp` |  |

### nemotron_parse_geometry

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_NEMOTRON_PARSE_GEOMETRY` | value | unset | value | tuning / config | `src/nemotron_parse_geometry.h` |  |

### ocr_crop

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_OCR_CROP_PROJECTIVE` | on | off | bool | default-off experimental / opt-in | `src/ocr_crop.cpp` |  |

### ocr_detect

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DBNET_DECONV_MATMUL` | on | off | bool | default-off experimental / opt-in | `src/ocr_detect.cpp` | (issue #25); mul_mat is the GEMM it is good at. Same math, so the default path is untouched and both stay selectable for A/B. |
| `CRISPEMBED_OCR_DETECT_AXIS_BOXES` | on | off | bool | default-off experimental / opt-in | `src/ocr_detect.cpp` | CRISPEMBED_OCR_DETECT_AXIS_BOXES=1 restores the old axis-aligned boxes for A/B runs. |
| `CRISPEMBED_OCR_DETECT_BENCH` | on | off | bool | debug | `src/ocr_detect.cpp` |  |
| `CRISPEMBED_OCR_DET_MAX_UPSCALE` | value | unset | float | tuning / config | `src/ocr_detect.cpp` |  |
| `CRISPEMBED_OCR_DET_UPSCALE_FLOOR` | value | unset | int | tuning / config | `src/ocr_detect.cpp` |  |

### ocr_orchestrator

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_EASYOCR_BENCH` | on | off | bool | debug | `src/ocr_orchestrator.cpp` | easyocr_pipeline already validates against the Python reference. 'model_a' is therefore the DBNet GGUF, not a CRAFT one. |
| `CRISPEMBED_EASYOCR_CLEANUP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_HEOCR_CRNN_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` | recognition (model_b). Each detected region is cropped (RGB) and recognized in turn; greedy CTC with the upstream clean-up. |
| `CRISPEMBED_HEOCR_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` | (model_b). HeOCR recognizes one cropped handwritten or printed line; each detected region is cropped (RGB) and recognized in turn. |
| `CRISPEMBED_LECTOR_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` +6 |  |
| `CRISPEMBED_MUHARAF_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` | DBNet detection (model_a) + Muharaf Arabic handwriting line recognition (model_b). One cropped line per detected region, RGB crop. |
| `CRISPEMBED_OCR_ORCH_BENCH` | on | off | bool | debug | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_OCR_READING_ORDER_ROWS` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_OVISOCR2_FRONTEND` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` +3 |  |
| `CRISPEMBED_OVISOCR2_INFERENCE` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` +2 |  |
| `CRISPEMBED_OVISOCR3_FRONTEND` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` +2 |  |
| `CRISPEMBED_OVISOCR3_INFERENCE` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` +1 |  |
| `CRISPEMBED_PPOCRV6_BENCH` | on | off | bool | debug | `src/ocr_orchestrator.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_CLEANUP` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_PPOCRV6_DESKEW` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ocr_orchestrator.cpp` | detector confirms a skew (unskewed pages pass through untouched). CRISPEMBED_PPOCRV6_DESKEW=0 runs on the raw page. |
| `CRISPEMBED_PPOCRV6_FIXED_WIDTH` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_FORCE_CPU` | on/set | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `src/ocr_orchestrator.cpp`, `src/ppocrv6_det.cpp` +1 | while user+sys stayed stable. An earlier cross-run wall comparison reported the opposite result.) |
| `CRISPEMBED_PPOCRV6_GRAPH_ACCEPT` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `src/ocr_orchestrator.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_GRAPH_MAX_REGIONS` | value | unset | int | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_PPOCRV6_ONESHOT` | on/set | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `src/ocr_orchestrator.cpp` | the environment wins. MSVC has no setenv, and _putenv_s always overwrites, so the presence check carries that. |
| `CRISPEMBED_PPOCRV6_ONESHOT_CPU_MAX_REGIONS` | value | unset | int | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_PPOCRV6_REC_CONFIDENCE` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_PPOCRV6_WIDTH_BUCKET` | value | unset | int | tuning / config | `src/ocr_orchestrator.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PYLAIA_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` | recognition (model_b). Each detected region is cropped (RGB) and recognized in turn; the decoder is greedy CTC (no external LM). |
| `CRISPEMBED_TESSERACT_BENCH` | on | off | bool | debug | `src/ocr_orchestrator.cpp`, `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_COMPONENT_PAGESEG` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp`, `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_CROP_DUMP_DIR` | value | unset | path | debug | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_CROP_PAD` | value | unset | value | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_CROP_TRIM_INK` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_CROP_TRIM_THRESHOLD` | value | unset | int | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_DBNET_GUTTERS` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_MIN_REC_CONFIDENCE` | value | unset | float | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_CLEANUP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_DEBUG` | on/value | off | value | debug | `src/ocr_orchestrator.cpp`, `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_PROJECTION` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_PARALLEL_LOAD` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_SEG_COVERAGE` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_SEG_GUTTER_BALANCE` | on | off | bool | default-off experimental / opt-in | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_TESSERACT_SEG_ROUTER` | value | unset | string | tuning / config | `src/ocr_orchestrator.cpp` | CRISPEMBED_TESSERACT_SEG_ROUTER=0 restores the dbnet-first default. Value-parsed (the UOCR =0 lesson). |
| `CRISPEMBED_TESSERACT_WORKERS` | value | unset | int | tuning / config | `src/ocr_orchestrator.cpp` |  |
| `CRISPEMBED_WARAQA_OCR` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `examples/server/server.cpp`, `src/ocr_orchestrator.cpp` | engine_name()/CLI kept engine 28 reachable, so --ocr-engine waraqa failed with "engine 28 not wired"; restored for the page pipeline. |

### ocr_pipeline

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DEBUG_ALLOW_OCR_Q4` | value | unset | string | debug | `src/ocr_pipeline.cpp` |  |
| `CRISPEMBED_OCR_DET_SCORE_UNDILATED` | on | off | bool | default-off experimental / opt-in | `src/ocr_pipeline.cpp` | Score DB components without the dilation ring, whose low probabilities pull small text under box_threshold. Default off: it also admits more fragments. |
| `CRISPEMBED_OCR_PIPELINE_BENCH` | on | off | bool | debug | `src/ocr_pipeline.cpp` |  |

### ocr_render

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PDF_PACK_BINARY` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ocr_render.cpp` |  |

### oxr_document_api

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_OXR_NATIVE_DOC` | on | off | bool | default-off experimental / opt-in | `examples/server/server.cpp`, `src/oxr_document_api.cpp` |  |

### oxr_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_OXR_DECODE_F32_ACT` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_DEQUANT_VISION` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_FLASH_ATTN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` | the CPU. Unset = auto: Metal for the qualified F16 recipe (token-exact on the five reference cases, tests/results/oxr/metal-m1/), CPU otherwise. |
| `CRISPEMBED_OXR_GPU_F16_HALF_ACT` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_GPU_FLASH` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_GPU_FLASH_CPU` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_GPU_HP_MM` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/oxr_ocr.cpp` | contexts; CRISPEMBED_OXR_GPU_HP_MM=0 keeps the mat-vec route. Process-wide: the ggml knob is read once; an explicit GGML_METAL_PREC_F32_MM wins. |
| `CRISPEMBED_OXR_GPU_SPLIT_F16` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_GPU_VISION_FLASH` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` | The unmasked vision tower may choose separately: CRISPEMBED_OXR_GPU_VISION_FLASH=1 native flash, =0 dense F32. |
| `CRISPEMBED_OXR_REUSE_DECODE_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_TIMING` | on | off | bool | debug | `src/oxr_ocr.cpp` |  |
| `CRISPEMBED_OXR_VTE_Q8` | on | off | bool | default-off experimental / opt-in | `src/oxr_ocr.cpp` |  |

### paddle_batch

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PADDLE_ACTIVE_BYTES` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_ACTIVE_PIXELS` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_ACTIVE_TOKENS` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_ADMISSION` | on | off | bool | default-off experimental / opt-in | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_BATCH` | on | off | bool | default-off experimental / opt-in | `src/paddle_batch.cpp`, `src/paddle_document_api.cpp` |  |
| `CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_MEMORY_RECOVER_BYTES` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_MEMORY_RECOVER_SAMPLES` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES` | value | unset | value | tuning / config | `src/paddle_batch.cpp` |  |
| `CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE` | on | off | bool | default-off experimental / opt-in | `src/paddle_batch.cpp` |  |

### paddle_document

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PADDLE_RECTIFY` | on | off | bool | default-off experimental / opt-in | `src/paddle_document.cpp`, `src/paddle_document_api.cpp` |  |

### paddle_document_api

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PP_DOCLAYOUT_V4` | on | off | bool | default-off experimental / opt-in | `src/paddle_document_api.cpp`, `src/pp_doclayout_v4.cpp` |  |

### pan_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PAN_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/pan_sr.cpp` | PSNR 102 dB vs the CPU graph; receipts under tests/results/gpu-audit/cuda-kaggle/), OFF on Metal (not measured there). |
| `CRISPEMBED_PAN_SR_BENCH` | on | off | bool | debug | `src/pan_sr.cpp` |  |

### parseq_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PARSEQ_BENCH` | on | off | bool | debug | `src/parseq_ocr.cpp` |  |

### pix2struct

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PIX2STRUCT_BENCH` | on | off | bool | debug | `src/pix2struct.cpp` |  |
| `CRISPEMBED_PIX2STRUCT_ENC_GPU` | value | unset | value | tuning / config | `src/pix2struct.cpp` |  |
| `CRISPEMBED_PIX2STRUCT_GGML_DECODE` | value | unset | value | tuning / config | `src/pix2struct.cpp` |  |

### posformer_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_POSFORMER_BENCH` | on | off | bool | debug | `src/posformer_ocr.cpp` |  |
| `CRISPEMBED_POSFORMER_TRAINED_FORWARD` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/posformer_ocr.cpp` |  |

### ppformulanet_l_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PPFN_L_BENCH` | on | off | bool | debug | `src/ppformulanet_l_ocr.cpp` |  |

### ppformulanet_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PPFN_BENCH` | on | off | bool | debug | `src/ppformulanet_ocr.cpp` |  |

### pplx_decider

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PPLX_DECIDER` | on | off | bool | default-off experimental / opt-in | `src/pplx_decider.cpp` |  |
| `CRISPEMBED_PPLX_DECIDER_MAX_QUESTIONS` | value | unset | value | tuning / config | `src/pplx_decider.cpp` |  |
| `CRISPEMBED_PPLX_DECIDER_MAX_TOKENS` | value | unset | value | tuning / config | `src/pplx_decider.cpp` |  |

### ppocrv6_det

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PPOCRV6_ADAPTIVE_BOXES` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_CONV_DIRECT` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_ACCEPT_EMPTY` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` | Accept an empty detection only for a complete, finite probability map. |
| `CRISPEMBED_PPOCRV6_DET_BENCH` | on | off | bool | debug | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_F32_WEIGHTS` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` | resident half weights. Keep CPU graph parity in F32 and provide an explicit F32 override for backend-diff debugging. |
| `CRISPEMBED_PPOCRV6_DET_GPU` | value | unset | value | tuning / config | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_GPU_LOAD` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_GRAPH_COMPARE` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_GRAPH_REBUILD` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` | Rebuild the single retained detector graph when input dimensions change. |
| `CRISPEMBED_PPOCRV6_DET_PROFILE` | on | off | bool | debug | `src/ppocrv6_det.cpp` |  |
| `CRISPEMBED_PPOCRV6_DET_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_det.cpp` | (the CPU-scalar medium detector was why the medium tier timed out in every benchmark). German CER graph 0.04856 vs scalar 0.04955. |

### ppocrv6_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PPOCRV6_BATCH_CPU_DECODER` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` | (attention over [120,320]) take ~250 ms of GPU-serial kernel launches — that arithmetic is microseconds of NEON work per item. |
| `CRISPEMBED_PPOCRV6_BATCH_GRAPH` | on/value | off | string | default-off experimental / opt-in | `examples/cli/main.cpp`, `src/ppocrv6_ocr.cpp` | An explicit accept-override of 0 (diagnostic runs demanding the scalar reference) also disables the fused lane. |
| `CRISPEMBED_PPOCRV6_BATCH_GRAPH_CPU_ONLY` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_BATCH_MAX` | value | unset | int | tuning / config | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_FAST_CPU` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_GRAPH_BENCH` | on | off | bool | debug | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_GRAPH_DEBUG` | on | off | bool | debug | `src/ppocrv6_ocr.cpp` | recognizer pools [H,W] with a 3x2 kernel and 3x2 stride. Swap the arguments here so graph pooling matches the CPU sequence contract. |
| `CRISPEMBED_PPOCRV6_GRAPH_DEQUANT` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_GRAPH_F16` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_GRAPH_STOP` | value | unset | string | tuning / config | `src/ppocrv6_ocr.cpp` | graph after the backbone so [ppocrv6-graph-bench] attributes compute to backbone vs neck/decoder/head. CRISPEMBED_PPOCRV6_GRAPH_STOP=backbone. |
| `CRISPEMBED_PPOCRV6_KRAKEN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_KRAKEN_LANCZOS` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_KRAKEN_PAD_X` | value | unset | int | tuning / config | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_NO_BATCH_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_NO_GRAPH` | on | off | bool | default-off experimental / opt-in | `examples/cli/main.cpp`, `src/ppocrv6_ocr.cpp` |  |
| `CRISPEMBED_PPOCRV6_RGB` | on | off | bool | default-off experimental / opt-in | `src/ppocrv6_ocr.cpp` | explicit diagnostic switch so the two source formats can be compared without rebuilding the runtime. |
| `CRISPEMBED_PPOCRV6_WIDTH_FLOOR` | value | unset | int | tuning / config | `src/ppocrv6_ocr.cpp` |  |

### pylaia_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_PYLAIA_BENCH` | on | off | bool | debug | `src/pylaia_ocr.cpp` |  |

### qwen2vl_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_DUMP_MERGER` | value | unset | value | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_DUMP_PATCHES` | value | unset | value | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_MINERU25_PRO_EXACT_GELU` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_MINERU25_PRO_METAL_F32_MATMUL` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_MINERU25_PRO_REUSE_DECODE_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_OLMOCR_LONGEST` | value | unset | int | tuning / config | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_OLMOCR_RAW` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` | document text is what OCR callers want, so strip the block by default; CRISPEMBED_OLMOCR_RAW=1 keeps the full model output. |
| `CRISPEMBED_PADDLEOCR_STD_PROMPT` | on | off | bool | default-off experimental / opt-in | `examples/server/paddle_worker.h`, `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_EXACT_OPS` | value | unset | value | tuning / config | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_INTERP_POS` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_MMAP` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_NO_DUMMY_PREFIX` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_PREPROC` | value | unset | value | tuning / config | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_REUSE_DECODE_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_PADDLEOCR_VL_TEMPLATE_V15` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QARI_NO_SYSTEM` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QARI_STD_PROMPT` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` | preamble. Set CRISPEMBED_QARI_STD_PROMPT=1 for the generic "Describe this image." fallback instead. |
| `CRISPEMBED_QWEN2VL_BENCH` | on | off | bool | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_FINE_STAGES` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` | Opt-in only: emit per-layer norm/QKV/attention/post-attn/MLP boundaries for reference diffs; default-off leaves the production graph unchanged. |
| `CRISPEMBED_QWEN2VL_MAX_PIXELS` | value | unset | int | tuning / config | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_SKIP_SOFTWARE_VULKAN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen2vl_ocr.cpp` | Some CPU rasterizers advertise discrete Vulkan devices and pass the buffer-size checks below. Keep this policy separate from hardware routing. |
| `CRISPEMBED_QWEN2VL_STAGE_DUMP` | value | unset | value | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_STAGE_DUMP_CALL` | value | unset | int | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS` | value | unset | int | debug | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN2VL_WINDOW_FLASH` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` | TeleOCR keeps its qualified flash path; other windowed models use F32 attention per window unless CRISPEMBED_QWEN2VL_WINDOW_FLASH=1. |
| `CRISPEMBED_QWEN2VL_WINDOW_MASK` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `CRISPEMBED_QWEN3VL_SYSTEM` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` | Includes Uni-MuMER: its processor uses the same template (stage diff vs phxember/Uni-MuMER-Qwen3-VL-2B: 11 extra leading tokens). |
| `CRISPEMBED_VLM_RELEASE_COMPUTE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen2vl_ocr.cpp` | run_pipeline |

### qwen35_delta

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_MEDUSA_HTR` | on | off | bool | default-off experimental / opt-in | `src/qwen35_delta.cpp`, `src/qwen35_linear.cpp`, `src/qwen35_ocr.cpp` +1 |  |

### qwen35_graph_decoder

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_IMATRIX` | on | off | bool | default-off experimental / opt-in | `src/qwen35_graph_decoder.cpp`, `src/qwen35_linear.cpp` | Preserve calibration identity: observe the original named matrix once, then suppress tile callbacks while retaining all old-path behavior. |

### qwen35_graph_kv_decoder

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_GRAPH_MATMUL` | value | unset | value | tuning / config | `src/qwen35_graph_kv_decoder.cpp` |  |

### qwen35_image_bounds

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_OVISOCR2_LARGE_IMAGES` | on | off | bool | default-off experimental / opt-in | `src/qwen35_image_bounds.h` |  |

### qwen35_linear

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_PARALLEL_F16` | on | off | bool | default-off experimental / opt-in | `src/qwen35_linear.cpp` |  |
| `CRISPEMBED_QWEN35_STREAM_PROJECTION` | on | off | bool | default-off experimental / opt-in | `src/qwen35_linear.cpp` |  |
| `CRISPEMBED_QWEN35_WEIGHT_CACHE_BYTES` | value | unset | value | tuning / config | `src/qwen35_linear.cpp` |  |

### qwen35_math

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_PRECISE_RMS` | on | off | bool | default-off experimental / opt-in | `src/qwen35_math.h` |  |

### qwen35_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_OVISOCR2_NO_FIT` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr.cpp` | processor's smart-resize at the bound (a measured fit, reported here) unless CRISPEMBED_OVISOCR2_NO_FIT=1 asks for the rejection instead. |
| `CRISPEMBED_QWEN35_OCR_GRAPH_DECODER` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen35_ocr.cpp` | Matmul precision: CRISPEMBED_QWEN35_GRAPH_MATMUL, "native" when unset (stored F16 matrices, no F32 copies). Capacity follows the greedy loop (4096 except in ... |
| `CRISPEMBED_XIAOMI_OCR0_FRONTEND` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr.cpp`, `src/qwen35_tokenizer.cpp` |  |
| `CRISPEMBED_XIAOMI_OCR0_INFERENCE` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr.cpp` |  |

### qwen35_ocr_gpu

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_OCR_GPU` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr_gpu.cpp`, `src/qwen35_ocr_gpu.h` | core_env::on("CRISPEMBED_QWEN35_OCR_GPU"). |
| `CRISPEMBED_QWEN35_OCR_GPU_F32_DECODER` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr_gpu.cpp` |  |
| `CRISPEMBED_QWEN35_OCR_GPU_F32_VISION` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr_gpu.cpp` |  |
| `CRISPEMBED_QWEN35_OCR_GPU_LOG` | on | off | bool | debug | `src/qwen35_ocr_gpu.cpp` |  |
| `CRISPEMBED_QWEN35_OCR_GPU_STRICT` | on | off | bool | default-off experimental / opt-in | `src/qwen35_ocr_gpu.cpp` |  |

### qwen35_profile

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_PROFILE` | on | off | bool | debug | `src/qwen35_profile.cpp` |  |

### qwen35_tokenizer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_TOKENIZER_MARKS` | on | off | bool | default-off experimental / opt-in | `src/qwen35_tokenizer.cpp` |  |

### qwen35_vision

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_QWEN35_VISION_CASCADE_NORM` | on | off | bool | default-off experimental / opt-in | `src/qwen35_vision.cpp` |  |
| `CRISPEMBED_QWEN35_VISION_PRECISE_ATTN` | on | off | bool | default-off experimental / opt-in | `src/qwen35_vision.cpp` |  |
| `CRISPEMBED_QWEN35_VISION_PRECISE_NORM` | on | off | bool | default-off experimental / opt-in | `src/qwen35_vision.cpp` |  |
| `CRISPEMBED_QWEN35_VISION_SOURCE_INTERPOLATION` | on | off | bool | default-off experimental / opt-in | `src/qwen35_vision.cpp` |  |
| `CRISPEMBED_QWEN35_VISION_THREADED_ATTN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/qwen35_vision.cpp` |  |

### restormer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_RESTORMER_BENCH` | on | off | bool | debug | `src/restormer.cpp` |  |
| `CRISPEMBED_RESTORMER_DEBUG` | on | off | bool | debug | `src/restormer.cpp` | Manual check: output[0,0,0] should be sum of 3x3 weighted patches |
| `CRISPEMBED_RESTORMER_GPU` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/restormer.cpp` |  |

### safmn_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SAFMN_SR_BENCH` | on | off | bool | debug | `src/safmn_sr.cpp` |  |
| `CRISPEMBED_SAFMN_TILE` | value | unset | int | tuning / config | `src/safmn_sr.cpp` |  |

### salamanca_canine

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ENCODER_REPACK` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/crispembed.cpp`, `src/salamanca_canine.cpp` | else |

### sam2

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SAM2_BENCH` | on | off | bool | debug | `src/sam2.cpp` |  |

### scan_cleanup

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SCAN_BOUNDED_DESKEW` | on | off | bool | default-off experimental / opt-in | `src/scan_cleanup.cpp` | Avoid materializing a full-resolution float grayscale copy on the camera RGB path: the analysis buffer itself is bounded, not just Hough. |
| `CRISPEMBED_SCAN_CENTERED_WHITEN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/scan_cleanup.cpp` |  |
| `CRISPEMBED_SCAN_CLEANUP_BENCH` | on | off | bool | debug | `src/scan_cleanup.cpp` |  |
| `CRISPEMBED_SCAN_PRESERVE_RULES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/scan_cleanup.cpp` |  |
| `CRISPEMBED_SCAN_RULE_GEOMETRY` | on | off | bool | default-off experimental / opt-in | `src/scan_cleanup.cpp` |  |

### scunet_denoise

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SCUNET_BENCH` | on | off | bool | debug | `src/scunet_denoise.cpp` |  |
| `CRISPEMBED_SCUNET_TILE` | value | unset | int | tuning / config | `src/scunet_denoise.cpp` |  |

### smoldocling_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SMOLDOCLING_BENCH` | on | off | bool | debug | `src/smoldocling_ocr.cpp` |  |
| `CRISPEMBED_SMOLDOCLING_HF455_POS` | on | off | bool | default-off experimental / opt-in | `src/smoldocling_ocr.cpp` | positive index lands in the preceding bucket. 4.51.3 and the newer clamped implementation keep the identity mapping. |
| `CRISPEMBED_SMOLDOCLING_PILLOW` | on | off | bool | default-off experimental / opt-in | `src/smoldocling_ocr.cpp` |  |
| `CRISPEMBED_SMOLDOCLING_SCALAR_PATCH` | on | off | bool | default-off experimental / opt-in | `src/smoldocling_ocr.cpp` |  |

### spacy_pipeline

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SPACY` | on | off | bool | default-off experimental / opt-in | `src/spacy_pipeline.cpp` |  |
| `CRISPEMBED_SPACY_GGML` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/spacy_pipeline.cpp` |  |
| `CRISPEMBED_SPACY_GGML_UPCAST` | on | off | bool | default-off experimental / opt-in | `src/spacy_pipeline.cpp` | weight values but runs the F32 (SGEMM) kernels without activation rounding. Decoded output then equals the scalar engine on that file. |
| `CRISPEMBED_SPACY_NER` | on | off | bool | default-off experimental / opt-in | `src/spacy_pipeline.cpp` |  |
| `CRISPEMBED_SPACY_QUANT` | on | off | bool | default-off experimental / opt-in | `src/spacy_pipeline.cpp` |  |
| `CRISPEMBED_SPACY_THREADS` | value | unset | value | tuning / config | `src/spacy_pipeline.cpp` |  |

### spacy_transformer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SPACY_TRF_BLAS` | on | off | bool | default-off experimental / opt-in | `src/spacy_transformer.cpp` |  |
| `CRISPEMBED_SPACY_TRF_FUSED` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/spacy_transformer.cpp` | Linux arm64 and macOS arm64); CRISPEMBED_SPACY_TRF_FUSED=0 keeps the reference per-span graph. |

### surya_det

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SURYA_DET_BENCH` | on | off | bool | debug | `src/surya_det.cpp` |  |

### swinir_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SWINIR_DEBUG` | on | off | bool | debug | `src/swinir_sr.cpp` |  |
| `CRISPEMBED_SWINIR_SR_BENCH` | on | off | bool | debug | `src/swinir_sr.cpp` |  |

### table_parse

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TABLE_DEBUG` | on | off | bool | debug | `src/table_parse.cpp` |  |
| `CRISPEMBED_TABLE_PARSE_BENCH` | on | off | bool | debug | `src/table_parse.cpp` |  |

### tbsrn_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TBSRN_SR_BENCH` | on | off | bool | debug | `src/tbsrn_sr.cpp` |  |

### tesseract_lstm

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TESSERACT_ARABIC_ORDER` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` | The LSTM emits visual order. Restrict this diagnostic to unmarked basic Arabic letters and spaces. Mixed runs need a bidi implementation. |
| `CRISPEMBED_TESSERACT_BEAM_WIDTH` | value | unset | int | tuning / config | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_DAWG_LOAD` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` | DAWG payloads are opt-in. Existing GGUFs do not contain them, and loading them must not alter the default recognition path. |
| `CRISPEMBED_TESSERACT_DAWG_PREFIX_SCORE` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_DAWG_SCORE` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_DISABLE_INT_CACHE` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_GPU_LOAD` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_RECODE_BEAM_WIDTH` | value | unset | int | tuning / config | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_RECODE_COMPOSE` | value | unset | value | tuning / config | `src/tesseract_lstm.cpp` | opt-in, preserved for Latin A/Bs). The old presence test treated ...COMPOSE=0 as ON — value-parse instead. |
| `CRISPEMBED_TESSERACT_REUSE_SCRATCH` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |
| `CRISPEMBED_TESSERACT_RTL_ORDER` | on | off | bool | default-off experimental / opt-in | `src/tesseract_lstm.cpp` |  |

### tesseract_pageseg

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TESSERACT_COMPONENT_BASELINE` | on | off | bool | default-off experimental / opt-in | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_COMPONENT_DEBUG` | on | off | bool | debug | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_LEGACY_BAND_PROFILE` | on | off | bool | debug | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_LEGACY_BAND_ROWS` | value | unset | value | tuning / config | `src/tesseract_pageseg.cpp` | 24-image arms gate (synthetic 20 + CC0) at equal stage time and takes the Fraktur page CER 0.271 -> 0.218; =0 restores the greedy chain. |
| `CRISPEMBED_TESSERACT_LEGACY_ROW_DEBUG` | on | off | bool | debug | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_BASELINE_TOLERANCE` | value | unset | value | tuning / config | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_BOX_PAD` | value | unset | value | tuning / config | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_KEEP_RULES` | on | off | bool | default-off experimental / opt-in | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_ROW_BLOB_BOUNDS` | on | off | bool | default-off experimental / opt-in | `src/tesseract_pageseg.cpp` |  |
| `CRISPEMBED_TESSERACT_PAGESEG_ROW_GAP` | value | unset | value | tuning / config | `src/tesseract_pageseg.cpp` |  |

### text_sr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TEXT_SR_BENCH` | on | off | bool | debug | `src/text_sr.cpp` |  |

### tokenizer

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_WORDPIECE_HF_NORM` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/tokenizer.cpp` | 'CRISPEMBED_WORDPIECE_HF_NORM=0' restores the historical per-byte lowercase for bit-exact comparison against pre-fix output. |
| `CRISPEMBED_WORDPIECE_HF_PRETOK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/tokenizer.cpp` | 'CRISPEMBED_WORDPIECE_HF_PRETOK=0' restores the historical splitter. 'tokenizer.ggml.pre = "bert"' still forces it on regardless. |
| `CRISPEMBED_WORDPIECE_HF_UNK` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/tokenizer.cpp` |  |

### tokenizer_spm

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_SPM_COLLAPSE_SPACES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/tokenizer_spm.cpp` | vectors whose direction quantization flips (BGE-M3 Q8_0 ColBERT 0.45-0.59). Default on; CRISPEMBED_SPM_COLLAPSE_SPACES=0 restores the old ids. |
| `CRISPEMBED_SPM_HF_NORM` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/tokenizer_spm.cpp` |  |

### tps_locnet

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_TPS_LOCNET_BENCH` | on | off | bool | debug | `src/tps_locnet.cpp` |  |

### ultrabert_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ULTRABERT` | on | off | bool | default-off experimental / opt-in | `src/ultrabert_embed.cpp` |  |
| `CRISPEMBED_ULTRABERT_QUANT` | on | off | bool | default-off experimental / opt-in | `src/ultrabert_embed.cpp` |  |

### ultrabert_profile

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ULTRABERT_TRUNCATE` | on | off | bool | default-off experimental / opt-in | `src/ultrabert_profile.h` | Explicit, UltraBERT-only single-text right truncation. Keep BOS attended and count it inside the 512-token bound, matching the original wrapper. |

### ultrabert_tokenizer_mode

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_ULTRABERT_UNICODE_PRETOKEN` | on | off | bool | default-off experimental / opt-in | `src/ultrabert_tokenizer_mode.h` |  |

### unlimited_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_UNLIMITED_OCR2` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | Unlimited-OCR-2 must not silently run v1 attention: its own gate is required. |
| `CRISPEMBED_UNLIMITED_OCR2_FAST` | off/on | mixed (see code) | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_FORCE_IDS` | value | unset | value | tuning / config | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_FUSED_STEP` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/unlimited_ocr.cpp` | and ops run in the same order; only graph boundaries move. DASH routing stays on the host between A(l) and B(l), exactly as in forward(). Prefill (T > 1) is ... |
| `CRISPEMBED_UNLIMITED_OCR2_LOGITS_OUT` | value | unset | path | tuning / config | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY` | value | unset | value | tuning / config | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_OUTPUT` | value | unset | value | tuning / config | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_TILES` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_TILES_LEGACY_PREP` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_TILES_LEGACY_UPSAMPLE` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_TILE_BATCH` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_TILE_BATCH_MAX` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` |  |
| `CRISPEMBED_UNLIMITED_OCR2_VISION_CACHE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/unlimited_ocr.cpp` | Only the separately measured second-generation path opts into this cache and row-parallel projector. Keep the first-generation route intact. |
| `CRISPEMBED_UNLIMITED_OCR2_VISION_F32` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/unlimited_ocr.cpp` | room for the copies (core/low_memory.h; CRISPEMBED_UNLIMITED_OCR2_LOW_MEMORY=1 forces, =0 disables the check) the F16 path runs instead. |
| `CRISPEMBED_UNLIMITED_OCR_BENCH` | on | off | bool | debug | `src/unlimited_ocr.cpp` |  |

### vit_embed

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_VIT_EMBED_BENCH` | on | off | bool | debug | `src/vit_embed.cpp` |  |

### waraqa_ocr

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_WARAQA_BENCH` | on | off | bool | debug | `src/waraqa_ocr.cpp` |  |

### wasm_matmul

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `CRISPEMBED_WASM_MATMUL` | on | off | bool | default-off experimental / opt-in | `src/wasm_matmul.cpp` | Four rows at a time for Q8_0 and F32 matrix products in browser builds. |

### non-prefixed (legacy / third-party)

| Variable | Kind | Default | Type | Status | Where | Hint |
|---|---|---|---|---|---|---|
| `ADAIR_FORCE_CPU` | value | unset | int | tuning / config | `src/adair.cpp` |  |
| `ADAIR_LEGACY_NE3_DIMS` | value | unset | int | tuning / config | `src/adair.cpp` |  |
| `ADAIR_SCALAR` | value | unset | int | tuning / config | `src/adair.cpp` | heavy), so the convs dominate the forward — default ON, opt out with ADAIR_SCALAR=1. The 2D FFT (AFLB) and attention softmax stay SIMD-scalar. |
| `BERT_NER_FORCE_CPU` | value | unset | int | tuning / config | `src/bert_ner.cpp` | purely to pull the GGUF -- the same waste CRISPEMBED_TESSERACT_GPU_LOAD was added to remove. BERT_NER_GPU_LOAD=1 restores it for bisection. |
| `BERT_NER_GPU_LOAD` | on | off | bool | default-off experimental / opt-in | `src/bert_ner.cpp` |  |
| `BTTR_OCR_SCALAR_ENCODER` | on | off | bool | default-off experimental / opt-in | `src/bttr_ocr.cpp` |  |
| `CARGO_CFG_TARGET_OS` | value | unset | value | tuning / config | `crispembed-sys/build.rs` |  |
| `CLIP_TEXT_FORCE_CPU` | value | unset | int | tuning / config | `src/clip_text_embed.cpp` | Load weights — prefer GPU backend when available |
| `CNN_DEBUG` | on | off | bool | debug | `src/cnn_embed.cpp` | Debug: compare output tensors with ONNX reference (CNN_DEBUG=1) |
| `CNN_EMBED_FORCE_CPU` | value | unset | int | tuning / config | `src/cnn_embed.cpp` | Load weights — prefer GPU backend when available |
| `CNN_REF_DIR` | value | unset | path | tuning / config | `src/cnn_embed.cpp` |  |
| `CUDA` | value | unset | value | tuning / config | `src/instructir.cpp`, `src/pan_sr.cpp`, `src/restormer.cpp` |  |
| `DAT_DUMP_DIR` | value | unset | path | debug | `src/dat_sr.cpp` |  |
| `DAT_SR_GGML_CONV` | value | unset | int | tuning / config | `src/dat_sr.cpp` | and gate the ggml path behind DAT_SR_GGML_CONV=1 (opt-in for benchmarking / a future batched-graph rewrite). Contrast swinir/scunet (conv-heavy → wins). |
| `DS2_CROP_MODE` | value | unset | string | tuning / config | `src/deepseek_ocr2.cpp` |  |
| `DS2_KV_BUCKET` | value | unset | int | tuning / config | `src/deepseek_ocr2.cpp` |  |
| `DS2_KV_F16` | value | unset | string | tuning / config | `src/deepseek_ocr2.cpp` |  |
| `DS2_LEGACY_DECODE` | value | unset | string | tuning / config | `src/deepseek_ocr2.cpp` | Value-parsed (G2b, same audit class as the DS2_KV_F16 fix 73beea9f): DS2_LEGACY_DECODE=0 must NOT select the legacy path. |
| `DS2_NO_REPEAT_NGRAM` | value | unset | int | tuning / config | `src/deepseek_ocr2.cpp` |  |
| `DS_REF` | value | unset | path | tuning / config | `src/deepseek_ocr2.cpp` | compared against the reference and a cos_min/max_abs line is printed. See tools/dump_deepseek_ocr2_reference.py. |
| `DS_TEXT_TEST` | value | unset | value | tuning / config | `src/deepseek_ocr2.cpp` | Isolation test: DS_TEXT_TEST runs the LLM decoder as a pure language model (no vision) to verify the decoder/MoE/rope in isolation. |
| `EASYOCR_BENCH` | on | off | bool | debug | `src/easyocr_ocr.cpp` |  |
| `EASYOCR_CRAFT_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/easyocr_craft.cpp` |  |
| `EASYOCR_DIFF_DEBUG` | on | off | bool | debug | `src/easyocr_ocr.cpp` |  |
| `EASYOCR_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/easyocr_ocr.cpp` |  |
| `EASYOCR_WIDTH_SORT` | on | off | bool | default-off experimental / opt-in | `src/easyocr_pipeline.cpp` |  |
| `ESRGAN_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/esrgan_sr.cpp` | Use ggml graph path if available |
| `FIREREDPUNC_BACKEND` | value | unset | string | tuning / config | `src/fireredpunc.cpp` | local workaround, 'FIREREDPUNC_BACKEND=cpu' forces CPU and 'FIREREDPUNC_BACKEND=gpu' forces 'init_best()'. |
| `FIREREDPUNC_BENCH` | on | off | bool | debug | `src/fireredpunc.cpp` |  |
| `FIREREDPUNC_DEBUG` | on | off | bool | debug | `src/fireredpunc.cpp` | Dump embedding output for diff-testing |
| `FIREREDPUNC_DUMP_LOGITS` | value | unset | value | debug | `src/fireredpunc.cpp` | the pre-argmax distribution — where quantization/imatrix effects actually live — instead of the thresholded restored-string exact-match. |
| `GGML_METAL_NO_RESIDENCY` | set | set internally | value | internal | `src/core/gguf_loader.cpp` |  |
| `GGML_METAL_PIPELINE_CACHE` | value | unset | value | tuning / config | `src/core/metal_pipeline_cache_policy.h` |  |
| `GGML_METAL_PIPELINE_CACHE_DISABLE` | set/value | unset | value | tuning / config | `src/core/metal_pipeline_cache_policy.h` | Respect an explicit caller decision either way. |
| `GGML_METAL_PREC_F32_MM` | set | set internally | value | internal | `src/layout_detect.cpp`, `src/oxr_ocr.cpp` | else |
| `GLINER_DEBUG` | on | off | bool | debug | `src/gliner_ner.cpp` |  |
| `GLINER_DIFF_REF` | value | unset | path | tuning / config | `src/gliner_ner.cpp` |  |
| `GLM_OCR_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` | Cache DECODE steps only (n_past > 0). Prefill (n_past == 0) has a different graph shape (image splice, full-sequence mRoPE) and stays on the sched. |
| `GLM_OCR_DUMP_EMBEDS` | on | off | bool | debug | `src/glm_ocr.cpp` |  |
| `GLM_OCR_DUMP_LLM_LAYERS` | value | unset | value | debug | `src/glm_ocr.cpp` | Divergence tracing: dump every layer's hidden states (T x D each). |
| `GLM_OCR_DUMP_LOGITS` | value | unset | value | debug | `src/glm_ocr.cpp` | Divergence tracing: append each step's last-token logits row. |
| `GLM_OCR_DUMP_VIS_OUTPUT` | value | unset | value | debug | `src/glm_ocr.cpp` | output (honours GLM_OCR_VISION_MAX_LAYERS). The bisection axis: run the same N on CPU and on Metal and diff the two files. |
| `GLM_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/glm_ocr.cpp` | Prefer GPU backend when available |
| `GLM_OCR_INJECT_MERGER` | value | unset | value | debug | `src/glm_ocr.cpp` | Debug: inject Python reference merger output if GLM_OCR_INJECT_MERGER is set |
| `GLM_OCR_INJECT_VIS` | value | unset | value | debug | `src/glm_ocr.cpp` | Vision encoder output is now in layer_data (vis_D × n_patches) Debug: inject Python reference vision output if GLM_OCR_INJECT_VIS is set |
| `GLM_OCR_NO_REPEAT_NGRAM` | value | unset | int | tuning / config | `src/glm_ocr.cpp` |  |
| `GLM_OCR_NO_ROPE_PERMUTE` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` | artifact works unchanged. GLM_OCR_NO_ROPE_PERMUTE=1 restores the old (mis-paired) behavior for A/B. |
| `GLM_OCR_ROPE_DEBUG` | on | off | bool | debug | `src/glm_ocr.cpp` |  |
| `GLM_OCR_ROPE_MERGE_ORDER` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` |  |
| `GLM_OCR_VISION_BAKE_F32` | value | unset | value | tuning / config | `src/glm_ocr.cpp` | exact, q8_0 dequant is deterministic), the per-image cast nodes become no-ops, and the price is ~4x tower-weight RAM — hence opt-in. |
| `GLM_OCR_VISION_F16MM` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` | cosine collapses. Cast quantized/F16 weights to F32 so matmuls stay F32. GLM_OCR_VISION_F16MM=1 restores the old (lossy) behavior for A/B testing. |
| `GLM_OCR_VISION_FLASH` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` | Explicit F32 attention by default (flash-attn's F16 K/V loses precision on this ViT's massive activations); GLM_OCR_VISION_FLASH=1 to A/B the flash path. |
| `GLM_OCR_VISION_MAX_LAYERS` | value | unset | int | tuning / config | `src/glm_ocr.cpp` |  |
| `GLM_OCR_VISION_PIN_INPUT` | on | off | bool | default-off experimental / opt-in | `src/glm_ocr.cpp` | nothing measured, so the default stays as-is per the A/B rule. GLM_OCR_VISION_PIN_INPUT=1 enables. |
| `GLM_OCR_VISION_ROPE` | value | unset | int | tuning / config | `src/glm_ocr.cpp` | do NOT validate the rope path — regenerate refs with rope before using per-layer diff as a gate. |
| `GOT_OCR_ATTN_CONT` | on | off | bool | default-off experimental / opt-in | `src/got_ocr.cpp` | GOT_OCR_ATTN_CONT=1 restores the copy for regression bisection. (Same removal proven byte-identical for math_ocr, MATH_OCR_ATTN_CONT.) |
| `GOT_OCR_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/got_ocr.cpp` | grow with n_past), so once reserved for the longest graph every subsequent ggml_gallocr_alloc_graph takes the no-realloc fast path. Output-identical. |
| `GOT_OCR_DUMP_VIS` | value | unset | value | debug | `src/got_ocr.cpp` | Diagnostic: dump final vision features (n_vis_tokens x vis_D) for HF diff. |
| `GOT_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/got_ocr.cpp` | Useful to sidestep Metal op gaps and to A/B Metal-vs-CPU outputs while debugging vision-encoder correctness (issue #25). |
| `GOT_OCR_NC_MAX` | value | unset | int | tuning / config | `src/got_ocr.cpp` |  |
| `GOT_OCR_NO_KV_CACHE` | value | unset | int | tuning / config | `src/got_ocr.cpp` | the SAME graph the per-layer parity diff validates — isolates whether the KV-cache path (write/read views, cached RoPE/mask) is what corrupts output. |
| `GOT_OCR_STEP_PROFILE` | on | off | bool | debug | `src/got_ocr.cpp` |  |
| `HAT_SR_FORCE_CPU` | value | unset | int | tuning / config | `src/hat_sr.cpp` |  |
| `HAT_SR_SCALAR` | value | unset | int | tuning / config | `src/hat_sr.cpp` | upsample/conv_last convs run at the 4×-upsampled resolution, so unlike attention-bound DAT the convs are a meaningful fraction of the forward. |
| `HF_HUB_OFFLINE` | value | unset | value | tuning / config | `examples/cli/model_mgr.cpp` |  |
| `HMER_OCR_SCALAR_ENCODER` | on | off | bool | default-off experimental / opt-in | `src/hmer_ocr.cpp` | Value-parsed: HMER_OCR_SCALAR_ENCODER=0 must mean "no", not "yes". The presence test this replaces turned the documented off-switch on. |
| `HOME` | value | unset | value | tuning / config | `examples/cli/model_mgr.cpp`, `src/core/metal_pipeline_cache_policy.h` | else |
| `HOST` | value | unset | value | tuning / config | `crispembed-sys/build.rs` |  |
| `INSTRUCTIR_LEGACY` | on | off | bool | default-off experimental / opt-in | `src/instructir.cpp` |  |
| `INTERNVL2_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/internvl2_ocr.cpp` | Cache DECODE steps only (n_past > 0). Prefill (n_past == 0) has a different graph shape (image splice) and stays on the sched. |
| `INTERNVL2_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/internvl2_ocr.cpp` | Init backend — prefer GPU when available |
| `LAYOUT_CONV_DIRECT` | on | off | bool | default-off experimental / opt-in | `src/layout_detect.cpp` |  |
| `LAYOUT_CONV_F16` | on | off | bool | default-off experimental / opt-in | `src/layout_detect.cpp` |  |
| `LAYOUT_DEBUG` | on | off | bool | debug | `src/layout_detect.cpp` | Dump encoder intermediates for diff comparison (ggml raw byte order) |
| `LAYOUT_DETECT_FLASH` | on | off | bool | default-off experimental / opt-in | `src/layout_detect.cpp` |  |
| `LAYOUT_DETECT_FORCE_CPU` | value | unset | int | tuning / config | `src/layout_detect.cpp` | Load weights — prefer GPU backend when available |
| `LAYOUT_INJECT_MEMORY` | value | unset | value | debug | `src/layout_detect.cpp` | Debug: also inject HF reference memory (raw encoder features for cross-attn) |
| `LAYOUT_INJECT_REF` | value | unset | path | debug | `src/layout_detect.cpp` | Debug: inject HF reference enc_output for decoder parity testing |
| `LFM2_COLBERT_DIFF_REF` | value | unset | path | tuning / config | `src/lfm2_embed.cpp` | hidden_states PASSES here but colbert_output FAILs, the discrepancy is the ColBERT projection head, not the backbone. |
| `LFM2_VL_ATTN_PREC_F32` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_BILINEAR_RESIZE` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_CPU_PROJECTOR` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | Two spellings because two sessions found this independently and shipped different gate names; both are honoured so either set of notes works. |
| `LFM2_VL_DBG` | on | off | bool | debug | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_DECODE_PROFILE` | on | off | bool | debug | `src/lfm2_vl_ocr.cpp` | — because "decode is slow" is not a finding, and the four are fixed by completely different changes. |
| `LFM2_VL_DIFF_REF` | value | unset | path | tuning / config | `src/lfm2_vl_ocr.cpp` | Diff reference (parity loop) |
| `LFM2_VL_FLASH_ATTN` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | Init backend |
| `LFM2_VL_KV_CACHE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/lfm2_vl_ocr.cpp` | prefill per token. Keep it: it is the independent cross-check that caught both decode bugs, and it needs no KV cache allocation. |
| `LFM2_VL_KV_VIEW` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_LEGACY_RESIZE` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | pinning min = max upscaled small images to the full budget. LFM2_VL_LEGACY_RESIZE=1 restores the old parameters. |
| `LFM2_VL_LEGACY_TILE_LABELS` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | non-square grid; >= 5.0 is geometric, and that is what the shipped model is prompted with. LFM2_VL_LEGACY_TILE_LABELS=1 reproduces the old form. |
| `LFM2_VL_MULTI_TILE` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/lfm2_vl_ocr.cpp` | splits (7-9 vision encodes and a ~2000-token prefill instead of one and 273), so LFM2_VL_MULTI_TILE=0 keeps the fast single-tile path. |
| `LFM2_VL_NO_REPEAT_NGRAM` | value | unset | int | tuning / config | `src/lfm2_vl_ocr.cpp` |  |
| `LFM2_VL_PER_LAYER_MASK` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | See the causal-mask comment in the attention branch below. |
| `LFM2_VL_PROJ_GELU_TANH` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | made the tanh approximation look right here. LFM2_VL_PROJ_GELU_TANH=1 restores the tanh form for A/B. |
| `LFM2_VL_PROJ_GGML` | off | ON (opt-out `=0`) | bool | production default (opt-out) | `src/lfm2_vl_ocr.cpp` | Two spellings because two sessions found this independently and shipped different gate names; both are honoured so either set of notes works. |
| `LFM2_VL_TV_RESIZE` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | by at most 1/255 on ~100 pixels of 750k elsewhere. LFM2_VL_TV_RESIZE=1 selects the torchvision resampler for A/B. |
| `LFM2_VL_ZERO_CONV_STATE` | on | off | bool | default-off experimental / opt-in | `src/lfm2_vl_ocr.cpp` | Optionally skip conv state extraction (for debugging decode issues) |
| `LILT_KIE_FORCE_CPU` | value | unset | int | tuning / config | `src/lilt_kie.cpp` | Init backend — prefer GPU when available |
| `LOCR_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/lightonocr.cpp` |  |
| `MATH_OCR_ATTN_CONT` | on | off | bool | default-off experimental / opt-in | `src/math_ocr.cpp` | Default is now cont-off; MATH_OCR_ATTN_CONT=1 restores the old copies for regression bisection. |
| `MATH_OCR_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/math_ocr.cpp` | with n_kv), so every per-step alloc takes the no-realloc fast path and the sched's split_graph is skipped. Output-identical. Same trick as got_ocr. |
| `MATH_OCR_DEC_CPU` | value | unset | int | tuning / config | `src/math_ocr.cpp` | Decoder-on-CPU split (opt-in, requires a GPU primary backend). |
| `MATH_OCR_DIFF_REF` | value | unset | path | tuning / config | `src/math_ocr.cpp` | back and compare it to the Python reference — the doc's "first layer < 0.999 = the bug" recipe. Off by default (no perturbation of the normal forward). |
| `MATH_OCR_DUMP_ENC` | value | unset | value | debug | `src/math_ocr.cpp` | DEBUG: dump encoder memory [T,H] |
| `MATH_OCR_FFN_GELU` | value | unset | int | tuning / config | `src/math_ocr.cpp` |  |
| `MATH_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/math_ocr.cpp` |  |
| `MATH_OCR_MEAN` | value | unset | float | tuning / config | `src/math_ocr.cpp` |  |
| `MATH_OCR_NODES` | on | off | bool | default-off experimental / opt-in | `src/math_ocr.cpp` |  |
| `MATH_OCR_PAD` | value | unset | int | tuning / config | `src/math_ocr.cpp` |  |
| `MATH_OCR_PV_BIN` | value | unset | value | tuning / config | `src/math_ocr.cpp` | DEBUG: inject a raw normalized pixel_values buffer (S*S f32, replicated to n_channels) to isolate the graph from native preprocessing (see LEARNINGS). |
| `MATH_OCR_STD` | value | unset | float | tuning / config | `src/math_ocr.cpp` |  |
| `MIXTEX_BILINEAR` | on | off | bool | default-off experimental / opt-in | `src/mixtex_ocr.cpp` | ViTImageProcessor uses bicubic (resample=3), so this diverges from HF at borderline greedy steps; the default below matches HF. |
| `MIXTEX_DEC_DEQUANT_PER_STEP` | on | off | bool | default-off experimental / opt-in | `src/mixtex_ocr.cpp` | Decoder layers |
| `MIXTEX_DEC_REF` | value | unset | path | tuning / config | `src/mixtex_ocr.cpp` | Decoder diff harness |
| `MIXTEX_DIFF_REF` | value | unset | path | tuning / config | `src/mixtex_ocr.cpp` | Diff harness: compare with Python reference |
| `MIXTEX_DUMP` | on | off | bool | debug | `src/mixtex_ocr.cpp` |  |
| `MIXTEX_ENC_STAGE_REF` | value | unset | path | tuning / config | `src/mixtex_ocr.cpp` | Diff: per-stage encoder output |
| `MIXTEX_WMSA_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/mixtex_ocr.cpp` |  |
| `NAFNET_CPU` | on | off | bool | default-off experimental / opt-in | `src/nafnet_denoise.cpp` | the Metal device (idempotent; usually already applied by the crispasr_init_gpu_backend() call above, but NAFNET_FORCE_CPU=1 skips it). |
| `NAFNET_FORCE_CPU` | value | unset | int | tuning / config | `src/nafnet_denoise.cpp` | Forward pass is scalar CPU but weights can reside on GPU (read via ggml_backend_tensor_get). Backend kept alive for tensor access. |
| `NAFNET_LEGACY` | on | off | bool | default-off experimental / opt-in | `src/nafnet_denoise.cpp` | Fused single-graph block (default). Replaces the per-conv mini-graphs + scalar glue. Legacy path via NAFNET_LEGACY=1. |
| `NAFNET_SCALAR` | value | unset | int | tuning / config | `src/nafnet_denoise.cpp` |  |
| `OCR_DETECT_CAPTURE_TAPS` | on | off | bool | default-off experimental / opt-in | `src/ocr_detect.cpp` |  |
| `OCR_DETECT_DEBUG` | on | off | bool | debug | `src/ocr_detect.cpp` |  |
| `OCR_DETECT_DIRECT_CONV` | on | off | bool | default-off experimental / opt-in | `src/ocr_detect.cpp` |  |
| `OCR_DETECT_FORCE_CPU` | value | unset | int | tuning / config | `src/ocr_detect.cpp` | detector matched the CPU text (mean CER 0.197 both) but was slower (median 3.17 vs 2.69 s/page) and took 804 MB VRAM. |
| `OCR_DETECT_SCALAR_SCORE` | on | off | bool | default-off experimental / opt-in | `src/ocr_detect.cpp` | box output is byte-identical. OCR_DETECT_SCALAR_SCORE=1 restores the old per-pixel path for bisection. |
| `OCR_DETECT_USE_GPU` | value | unset | int | tuning / config | `src/ocr_detect.cpp` |  |
| `OCR_WRITER_ARTIFACTS` | value | unset | value | tuning / config | `crispembed/tests/ocr_writer_contract.rs` |  |
| `OCR_WRITER_LARGE` | value | unset | value | tuning / config | `crispembed/tests/ocr_writer_contract.rs` |  |
| `OUT_DIR` | value | unset | path | tuning / config | `crispembed-sys/build.rs` |  |
| `PAN_SR_FORCE_CPU` | value | unset | int | tuning / config | `src/pan_sr.cpp` |  |
| `PAN_SR_SCALAR` | value | unset | int | tuning / config | `src/pan_sr.cpp` |  |
| `PARSEQ_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/parseq_ocr.cpp` |  |
| `PATH` | value | unset | value | tuning / config | `python/crispembed/_binding.py` |  |
| `PCS_DEBUG` | on | off | bool | debug | `src/pcs.cpp` | Diff-harness dump: PCS_DEBUG=1 prints tokenization + per-token head predictions so they can be compared against the ONNX reference (tools/dump_pcs_reference.... |
| `PCS_DUMP_HIDDEN` | value | unset | value | debug | `src/pcs.cpp` | Diff-harness: dump encoder hidden (row-major [N, d]) for cosine parity vs ONNX. With PCS_DUMP_LAYER set, dump that layer's full [seq_len, d] output instead. |
| `PCS_DUMP_LAYER` | value | unset | int | debug | `src/pcs.cpp` |  |
| `PCS_DUMP_LOGITS` | value | unset | value | debug | `src/pcs.cpp` | just the thresholded restored string. Plain fprintf — no imatrix dep, so it stays identical in the CrispASR copy. |
| `PCS_FLASH_ATTN` | on | off | bool | default-off experimental / opt-in | `src/pcs.cpp` |  |
| `PCS_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/pcs.cpp` | Load weights. PCS_FORCE_CPU pins the CPU backend (diff-harness parity: match the ONNX/onnxruntime CPU reference without GPU float-noise on borderline logits). |
| `PIX2STRUCT_DUMP_ENC` | value | unset | value | debug | `src/pix2struct.cpp` | Parity tracing: dump the encoder output cache ([n_enc, hidden]) |
| `PIX2STRUCT_DUMP_PATCHES` | value | unset | value | debug | `src/pix2struct.cpp` | Parity tracing: dump the packed patch tensor ([max_patches, 2+patch_flat]) |
| `PIX2STRUCT_RAW_IDS` | on | off | bool | default-off experimental / opt-in | `src/pix2struct.cpp` |  |
| `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` | value | unset | path | tuning / config | `examples/wasm-nlp/smoke.py` |  |
| `POSFORMER_DUMP` | value | unset | value | debug | `src/posformer_ocr.cpp` | Dump encoder output if requested |
| `POSFORMER_SCALAR_ENCODER` | on | off | bool | default-off experimental / opt-in | `src/posformer_ocr.cpp` |  |
| `PPFNL_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/ppformulanet_l_ocr.cpp` | Prefer GPU backend when available |
| `PPFN_DEBUG` | on | off | bool | debug | `src/ppformulanet_ocr.cpp` | Embedding LayerNorm |
| `PPFN_SCALAR_ENCODER` | on | off | bool | default-off experimental / opt-in | `src/ppformulanet_ocr.cpp` | Input is already preprocessed CHW [3, S, S] normalized data |
| `PPLCNET_ORIENTATION_GRAPH` | on | off | bool | default-off experimental / opt-in | `src/pplcnet_orientation.cpp` |  |
| `PPLCNET_ORIENTATION_GRAPH_ACCEPT` | on | off | bool | default-off experimental / opt-in | `src/pplcnet_orientation.cpp` |  |
| `PPLCNET_ORIENTATION_GRAPH_CPU` | on | off | bool | default-off experimental / opt-in | `src/pplcnet_orientation.cpp` |  |
| `PPLCNET_ORIENTATION_GRAPH_DEBUG` | on | off | bool | debug | `src/pplcnet_orientation.cpp` |  |
| `PPLCNET_ORIENTATION_GRAPH_PIPELINE` | on | off | bool | default-off experimental / opt-in | `src/pplcnet_orientation.cpp` |  |
| `PPOCRV6_REF` | value | unset | path | tuning / config | `src/ppocrv6_ocr.cpp` |  |
| `QWEN2VL_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/qwen2vl_ocr.cpp` | CRISPEMBED_TELEOCR_GPU=1; CRISPEMBED_TELEOCR_GPU=0 or QWEN2VL_OCR_FORCE_CPU=1 force the CPU path everywhere. |
| `QWEN2VL_OCR_NO_WINDOW` | on | off | bool | default-off experimental / opt-in | `src/qwen2vl_ocr.cpp` |  |
| `QWEN_DBG` | on | off | bool | debug | `src/qwen2vl_ocr.cpp` |  |
| `RESTORMER_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/restormer.cpp` |  |
| `SAFMN_SR_LEGACY` | on | off | bool | default-off experimental / opt-in | `src/safmn_sr.cpp` | Fused single-graph forward (default). The per-conv legacy path below is kept for A/B via SAFMN_SR_LEGACY=1. |
| `SAFMN_SR_METAL` | on | off | bool | default-off experimental / opt-in | `src/safmn_sr.cpp` | G4: this opt-in Metal path bypasses crispasr_init_gpu_backend(), so cap the MTLBinaryArchive open here too (idempotent, no-op on CPU default). |
| `SAM2_FORCE_CPU` | on | off | bool | default-off experimental / opt-in | `src/sam2.cpp` |  |
| `SCUNET_FORCE_CPU` | value | unset | int | tuning / config | `src/scunet_denoise.cpp` |  |
| `SCUNET_SCALAR` | value | unset | int | tuning / config | `src/scunet_denoise.cpp` | POINTERS held in the context — not by shape, which can't tell a 1×1 conv (ne=[1,1,IC,OC]) from a 2D linear. |
| `SCUNET_WMSA_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/scunet_denoise.cpp` |  |
| `SMOLDOCLING_DEBUG_PROMPT` | value | unset | value | debug | `src/smoldocling_ocr.cpp` | Prompt-contract debug: dump the prefill ids for parity checks against the reference processor (one id per line). |
| `SMOLDOCLING_FORCE_CPU` | value | unset | int | tuning / config | `src/smoldocling_ocr.cpp` |  |
| `SMOLDOCLING_LEGACY_PREPROC` | value | unset | value | tuning / config | `src/smoldocling_ocr.cpp` | 512x512 input (regression-bisection gate; known to hallucinate duplicated regions on non-square pages). |
| `SMT_OCR_DEBUG` | on/value | off | value | debug | `src/smt_ocr.cpp` |  |
| `SMT_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/smt_ocr.cpp` |  |
| `SMT_OCR_FULL_DECODE` | on | off | bool | default-off experimental / opt-in | `src/smt_ocr.cpp` | SMT_OCR_HOSTKV=1 = the host-round-trip KV path; SMT_OCR_FULL_DECODE=1 = the no-cache teacher-forced full graph. The three are output-identical. |
| `SMT_OCR_HOSTKV` | on | off | bool | default-off experimental / opt-in | `src/smt_ocr.cpp` |  |
| `SMT_OCR_NO_DECODE_CACHE` | on | off | bool | default-off experimental / opt-in | `src/smt_ocr.cpp` | is the win for the ~thousands-of-steps full-page decode. Gated so the sched path stays available (SMT_OCR_NO_DECODE_CACHE=1); output-identical. |
| `SMT_OCR_REDUCE_RATIO` | value | unset | float | tuning / config | `src/smt_ocr.cpp` | test-only scale override |
| `SURYA_DET_DUMP` | on | off | bool | debug | `src/surya_det.cpp` |  |
| `SURYA_DET_FORCE_CPU` | value | unset | string | tuning / config | `src/surya_det.cpp` | Silicon, CUDA elsewhere) so the stage 0-2 / decode-head graph runs on GPU; set SURYA_DET_FORCE_CPU=1 to pin to CPU for parity debugging. |
| `SURYA_DET_SCALAR` | on | off | bool | default-off experimental / opt-in | `src/surya_det.cpp` | Use graph-accelerated path unless SURYA_DET_SCALAR is set |
| `SWINIR_DUMP_DIR` | value | unset | path | debug | `src/swinir_sr.cpp` |  |
| `SWINIR_SR_FORCE_CPU` | value | unset | int | tuning / config | `src/swinir_sr.cpp` |  |
| `SWINIR_SR_SCALAR` | value | unset | int | tuning / config | `src/swinir_sr.cpp` | conv_after_body, upsample) with ggml_conv_2d on a dedicated CPU sched. The Swin window attention / norms / pixel-shuffle stay scalar. |
| `TARGET` | value | unset | value | tuning / config | `crispembed-sys/build.rs` |  |
| `TBSRN_SR_FORCE_CPU` | value | unset | int | tuning / config | `src/tbsrn_sr.cpp` |  |
| `TBSRN_SR_SCALAR` | value | unset | int | tuning / config | `src/tbsrn_sr.cpp` | fused data where present). Kernels are custom-writer PyTorch [OC,IC,KH,KW]; reverse the 4 ne axes to ggml [KW,KH,IC,OC] over the same bytes. |
| `TEMP` | value | unset | value | tuning / config | `src/core/temp_file.h` |  |
| `TESSERACT_DIFF_DEBUG` | on | off | bool | debug | `src/tesseract_lstm.cpp` |  |
| `TEXT_SR_FORCE_CPU` | value | unset | int | tuning / config | `src/text_sr.cpp` | to remove (measured there at ~85% of a one-shot invocation). TEXT_SR_GPU_LOAD=1 restores the old behaviour for bisection. |
| `TEXT_SR_GPU_LOAD` | on | off | bool | default-off experimental / opt-in | `src/text_sr.cpp` |  |
| `TMPDIR` | value | unset | value | tuning / config | `src/core/temp_file.h` |  |
| `TPS_LOCNET_FORCE_CPU` | value | unset | int | tuning / config | `src/tps_locnet.cpp` | nothing -- the waste CRISPEMBED_TESSERACT_GPU_LOAD was introduced to remove. TPS_LOCNET_GPU_LOAD=1 restores the old behaviour for bisection. |
| `TPS_LOCNET_GPU_LOAD` | on | off | bool | default-off experimental / opt-in | `src/tps_locnet.cpp` |  |
| `TRANSCODA_OCR_DUMP_PX` | value | unset | value | debug | `src/transcoda_ocr.cpp` |  |
| `TRANSCODA_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/transcoda_ocr.cpp` |  |
| `TRANSCODA_OCR_FULL_DECODE` | on | off | bool | default-off experimental / opt-in | `src/transcoda_ocr.cpp` |  |
| `TRANSCODA_OCR_HOST_KV` | on | off | bool | default-off experimental / opt-in | `src/transcoda_ocr.cpp` |  |
| `TROMR_OCR_FORCE_CPU` | value | unset | int | tuning / config | `src/tromr_ocr.cpp` |  |
| `UOCR2_DUMP_VISION` | value | unset | value | debug | `src/unlimited_ocr.cpp` | view_separator; untiled: global + view_separator. Diagnostics only; the decode is unchanged. Tile pixels (if tiled) go to <path>.tiles.f32. |
| `UOCR2_FAST_CHUNK` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_CLIP_DBG` | on | off | bool | debug | `src/unlimited_ocr.cpp` | Pre-LN output check |
| `UOCR_DBG` | on | off | bool | debug | `src/unlimited_ocr.cpp` |  |
| `UOCR_DECODE_REBUILD` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_DECODE_TIMING` | on | off | bool | debug | `src/unlimited_ocr.cpp` |  |
| `UOCR_DUMP_PIXELS` | value | unset | value | debug | `src/unlimited_ocr.cpp` | (float32), so a reference can be run on exactly these pixels - separates preprocessing rounding from model differences. |
| `UOCR_FA_F32` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | debug |
| `UOCR_INJECT_REF` | on | off | bool | debug | `src/unlimited_ocr.cpp` | UOCR_INJECT_REF: replace C++ SAM output with Python reference SAM output to isolate CLIP encoder bugs from SAM quantization noise. |
| `UOCR_INJECT_VIS` | on | off | bool | debug | `src/unlimited_ocr.cpp` | (perfect, HF-equal vision input) AND avoids the vision Metal buffers so f16/q8_0 fit in memory. Used to prove decode bugs are not "quantization". |
| `UOCR_INSTR` | value | unset | value | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_LMHEAD_CPU` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_MAX_NEW` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_MMAP` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_MOE_CPU` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | otherwise deref a raw device pointer (Metal segfault); ggml_backend_tensor_get then reads via view_src->buffer. |
| `UOCR_NGRAM_WINDOW` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_NO_KV` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_NO_REPEAT_NGRAM` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_OPT_FUSED_DECODE` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_OPT_GRAPH_LN` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | UOCR_OPT_GRAPH_LN: do LN inside the ggml graph (no CPU LN + separate residual) |
| `UOCR_OPT_PD_F32` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | Use F32 for PD KV cache when UOCR_OPT_PD_F32=1 to avoid F16 precision issues |
| `UOCR_OPT_SAM_RES` | value | unset | int | tuning / config | `src/unlimited_ocr.cpp` | UOCR_OPT_SAM_RES=N: process SAM at reduced resolution for speedup Must be a multiple of patch_size (16). Examples: 512 (~5x), 768 (~2.5x) |
| `UOCR_PD` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_PD_DBG` | on | off | bool | debug | `src/unlimited_ocr.cpp` | Debug: mark per-layer output for comparison |
| `UOCR_PD_REPLAY` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` | winning mode (and its decode still diverges, see the gate comment above); it remains an opt-in research path. |
| `UOCR_REF` | value | unset | path | tuning / config | `src/unlimited_ocr.cpp` |  |
| `UOCR_SAM_CONV_CPU` | on | off | bool | default-off experimental / opt-in | `src/unlimited_ocr.cpp` |  |
| `UOCR_TEXT_TEST` | value | unset | value | tuning / config | `src/unlimited_ocr.cpp` | Isolation test: UOCR_TEXT_TEST runs the LLM decoder as a pure language model |
| `USERPROFILE` | value | unset | value | debug | `examples/cli/model_mgr.cpp` |  |
| `VIT_DEBUG` | on | off | bool | debug | `src/vit_embed.cpp` | Debug: mark intermediates for per-layer comparison (VIT_DEBUG=1) |
| `VIT_EMBED_FORCE_CPU` | value | unset | int | tuning / config | `src/vit_embed.cpp` | Load weights — prefer GPU backend when available |

<!-- END GENERATED: tools/list_env_vars.py -->

`PCS_GATE_F32_MATMUL` is a default-off, test-driver-only same-weight matrix
attribution control in `punct-ab-matmul-control`. It materializes quantized PCS
matrix operands as F32 before multiplication to isolate additional activation
rounding; it does not modify the stored model or production PCS.
