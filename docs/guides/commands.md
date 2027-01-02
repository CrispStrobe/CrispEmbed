# Command examples and supported tasks

[Project overview](../../README.md) · [Guide index](README.md)

For a small Arabic vowel model, try `crispembed --diacritize crisp-tashkeel --skip-marked-words "قَال محمد"`. The [experimental GGUF](../../docs/validation/nlp/vowels/README.md) runs offline. Ichkil led on the paired sample.

The [v3 dependency parser](../../docs/validation/nlp/trees/README.md) now chooses the highest-scoring tree for each predicted root. Hebrew entity detection favors recall.

For Latin charters and chronicles, try the optional [Latin editions model](../../docs/validation/nlp/latin-editions/README.md) with `crispembed --nlp la nlp-la-v3-editions "Fredericus rex Sicilie litteras misit."`

Try the [CrispNLP sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/) or [download all thirteen model choices](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3-hebrew-clitics) for Arabic, Ancient Greek, Hebrew, Persian and Latin. Select a word to inspect its part of speech, segments and grammatical head. Choose [Biblical Hebrew (clitics)](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-clitics) to inspect component tags. The [CrispNLP C++ library and CLI](https://github.com/CrispStrobe/CrispNLP) use the same five default model files. The [Crisp Diacritics playground](https://crispstrobe.github.io/crisp-diacritics/) adds Hebrew points, Ancient Greek accents and [Arabic vowels](https://crispstrobe.github.io/crisp-diacritics/arabic.html). Both demos run locally in your browser. [Crisp Diacritics source](https://github.com/CrispStrobe/crisp-diacritics).

---

## Capabilities at a glance

| Domain | What it does | Highlights |
|---|---|---|
| **Text embeddings** | Dense vectors from 10 encoder/decoder architectures | BERT, XLM-R, MPNet, NomicBERT (+MoE), ModernBERT, GTE-v1.5, DeBERTa-v2, Qwen3, Gemma3. Matryoshka truncation, prompt prefixes. cos ≥ 0.965 vs HF |
| **Retrieval** | Sparse + multi-vector + reranking | SPLADE / BGE-M3 sparse term weights, ColBERT per-token + MaxSim, cross-encoder & bi-encoder rerankers |
| **Typed decisions** | State + question schemas → choices, integer scores or booleans | [EmbeddingGemma 2 fine-tune](../../docs/embeddinggemma2-typed-decision.md), complete encoder/head and fitted calibration; opt-in CPU. Python-reference parity checked; independent task accuracy unmeasured |
| **OCR** | 15+ engines, image → text/LaTeX/notation | Printed pages, scene text, formulas, music scores, document VLMs and 12-language Tesseract-LSTM |
| **Document AI** | Understand page structure | RT-DETRv2 layout (17 classes), Surya text detection, LiLT layout-aware KIE, hOCR/ALTO/searchable-PDF output; [native Marker-style PDF/image conversion](../../docs/marker.md) to Markdown/HTML/JSON/chunks (experimental, opt-in, TeleOCR backend); [splitting a scanned stack into documents](../../docs/doc-split.md) |
| **[CrispNLP v3](../../docs/multilingual-corpora.md)** | Arabic, Ancient Greek, Hebrew, Persian, Latin | Enabled on desktop by default · Offline POS, clitic splitting, dependency trees and entities · [continued Arabic training](../../docs/validation/nlp/followup/README.md) · [GGUF downloads](https://huggingface.co/cstr/CrispNLP-GGUF) · [distilled taggers](../../docs/validation/nlp/distilled/README.md) · [experimental Greek and Hebrew variants](../../docs/validation/nlp/refinement/README.md) |
| **[CrispArabic](../../docs/arabic-nlp.md)** | Arabic documents | Camel Morph, Ichkil, corpus-trained GGUF tagging, entity labeling and parsing |
| **[Shared document pipeline](../../docs/multilingual-corpora.md)** | Latin, Hebrew, Ancient Greek, Persian | Local ggml checkpoints for POS, dependencies and token entities, with script-specific normalization and Latin enclitics |
| **NER / KIE / LID** | Extract structured info | Zero-shot (GLiNER) + fixed-label (BERT/XLM-R) NER, receipt/form KIE, CLD3/GlotLID language ID |
| **Diacritics** | Add vowel points, vowel signs or accents to text | Hebrew (modern, Bible and Mishnah), Arabic and Ancient Greek. The letters never change, and each word says how sure the model is; [guide](../../docs/diacritics.md) |
| **Word alignment** | Link the words of a sentence to its translation | awesome-align and SimAlign on mBERT / XLM-R; [guide](../../docs/word-alignment.md). `awesome-align-co`, `philberta-word-alignment`, `ugarit-grc-alignment` |
| **Vision & face** | Cross-modal + biometrics | CLIP/SigLIP text-image search, YuNet/SCRFD detect, ArcFace/SFace/AuraFace recognize |
| **Preprocessing** | Clean & upscale before OCR | Classical deskew/binarize/dewarp, NAFNet denoise, TPS dewarp, 8 super-resolution engines, PDF-DPI auto-tuning |
| **Inpainting** (experimental) | Remove masked regions, e.g. burned-in subtitles | MI-GAN256/512, Moebius and PixelHacker (+ SDXL VAE), DBNet text masks, `--inpaint-stream` video mode; default-off |

Everything ships in one library with a unified C ABI. Over **100 models** (200+
GGUF variants) are in the auto-download registry — run `crispembed --list-models`
for the authoritative, always-current list with per-model license tags.

## Quick start

```bash
# Clone (with the ggml submodule) and build
git clone --recursive https://github.com/CrispStrobe/CrispEmbed
cd CrispEmbed
cmake -S . -B build && cmake --build build -j        # macOS: ./build-macos.sh (Metal)

# Text embedding (auto-downloads the model by name, or pass a local .gguf)
./build/crispembed -m all-MiniLM-L6-v2 "Hello world"
./build/crispembed -m model.gguf -d 128 "Hello world"          # Matryoshka: 128 dims
./build/crispembed -m model.gguf --prefix "query: " "Hello"    # prompt prefix
./build/crispembed -m multilingual-e5-small --role passage "Hello"  # the model's own passage prefix

# Retrieval modalities (BGE-M3)
./build/crispembed -m bge-m3 --sparse  "Hello world"
./build/crispembed -m bge-m3 --colbert "Hello world"
./build/crispembed -m bge-reranker-v2-m3 --rerank "capital of france" \
    "Paris is the capital of France." "Bicycles have two wheels."

# OCR / document AI (engine auto-detected from GGUF metadata)
./build/crispembed -m ppformulanet-l  --ocr formula.png       # math → LaTeX
./build/crispembed -m paddleocr-vl-1.8 --ocr document.png     # general page VLM (published F16)
./build/crispembed -m flova           --ocr score.png         # music → LilyPond
./build/crispembed -m transcoda       --ocr page.png          # full-page score → **kern
./build/crispembed -m qwen3vl-2b      --ocr document.png      # VLM document OCR
./build/crispembed -m qwen3vl-2b      --ocr ui.png --ocr-prompt "Extract only the menu text."

# Experimental document VLMs (gated; the alias auto-downloads when --ocr-rec is omitted)
CRISPEMBED_UNLIMITED_OCR2=1 ./build/crispembed --ocr-pipeline page.png --ocr-engine unlimited-ocr2
CRISPEMBED_MINICPM_OCR=1 CRISPEMBED_QWEN35_OCR=1 \
  ./build/crispembed --ocr-pipeline page.png --ocr-engine minicpm-ocr
CRISPEMBED_MINERU25_PRO=1 \
  ./build/crispembed --ocr-pipeline page.png --ocr-engine mineru25-pro --ocr-rec mineru25-pro-f16

# Vowel points and accents: Hebrew, Arabic, Ancient Greek
./build/crispembed --auto-download --diacritize nakdimon "שלום עולם"    # שְׁלוֹם עוֹלָם

# Which word of a translation belongs to which word of the source
./build/crispembed -m awesome-align-co --auto-download \
    --align "Das ist ein gutes Haus . ||| This is a good house ."

# Cross-modal & face
./build/crispembed -m clip-vit-base-patch16 --image photo.jpg
./build/crispembed -m yunet --detect photo.jpg --json

# HTTP server (text + vision + face + CLIP + OCR + NER in one process)
./build/crispembed-server -m all-MiniLM-L6-v2 --ocr ppformulanet-l-q8_0.gguf --port 8080
curl -X POST http://localhost:8080/embed -d '{"texts": ["Hello world"]}'
```

For modular document parsing, start the orchestrator with independent layout,
table, and formula modules:

```bash
./build/crispembed-server --ocr-pipeline \
  --ocr-det dbnet-ic15-q4_k.gguf --ocr-rec trocr-small-printed-q8_0.gguf \
  --layout layout-heron-f32.gguf \
  --table tesseract-eng-f16.gguf --tables \
  --formula ppformulanet-l-q4_k.gguf --formulas
curl http://localhost:8080/capabilities
```

The server also provides `/health/live` and `/health/ready`. `/health` doubles as
a capability probe (`reranker`, `sparse`, `colbert`, `ocr_pipeline`, `layout`, …),
but those keys are **present-when-active**: an inactive capability is omitted
rather than reported as `false`, so test for the key's presence, not its value.
Text recognition can be swapped independently for TrOCR, Tesseract-LSTM,
PP-OCRv6, EasyOCR, PARSeq, or a VLM.

With a cross-encoder loaded the server exposes reranking on two routes. `POST
/rerank` is the native shape (raw classifier logits). `POST /v1/rerank` speaks
the de-facto Cohere / Jina schema, so `crispembed-server` drops into LiteLLM,
LlamaIndex, LangChain or llama-swap without an adapter:

```bash
crispembed-server -m bge-reranker-v2-m3-q4_k.gguf
curl http://localhost:8080/v1/rerank -H 'Content-Type: application/json' -d '{
  "model": "bge-reranker-v2-m3",
  "query": "What is the capital of France?",
  "documents": ["Paris is the capital of France.", "Berlin is in Germany."],
  "top_n": 2, "return_documents": true }'
```

`documents` accepts both `["text", …]` and `[{"text": "…"}, …]`.
`relevance_score` is `sigmoid(logit)`, i.e. the 0..1 range those clients
threshold against — the transform is monotonic, so the ranking matches
`/rerank`'s exactly; `CRISPEMBED_SERVER_RERANK_RAW_SCORES=1` emits the raw logit
instead. `document` is echoed only when `"return_documents": true`, matching
Cohere's default.

**Matryoshka truncation over HTTP.** Models trained for it (jina-v5, EmbeddingGemma,
Qwen3-Embedding, …) keep most of their retrieval quality at a fraction of their
native width. The server truncates *and* L2-renormalizes, so clients receive
unit vectors of the requested length and never download the discarded tail:

```bash
crispembed-server -m jina-v5-nano --dim 256          # default for every request
curl http://localhost:8080/v1/embeddings -d '{"input": ["hi"], "dimensions": 128}'
```

`"dimensions"` (the OpenAI / Ollama field name) is accepted on `/embed`,
`/v1/embeddings`, `/api/embed` and `/api/embeddings` and overrides `--dim` for
that request only; a value outside 1..native returns 400. `/health` keeps `dim`
as the native size and adds `output_dim` when `--dim` is active.

**Offline operation.** `--offline` (CLI and server), `CRISPEMBED_OFFLINE=1`,
`HF_HUB_OFFLINE=1`, or `crispembed.set_offline(True)` in Python forbid every
download: model names resolve only to already-cached files (see `--cache-dir`)
and explicit paths, and a missing model fails with the path it was expected at
instead of reaching out to the network. Stage the cache ahead of time on a
connected machine, then deploy.

**Custom VLM OCR prompts.** `--ocr-prompt TEXT` (CLI and server; per-request
`"prompt"` on `POST /ocr/model`; `CrispOcrModel.set_prompt()` in Python) replaces
the instruction sent to prompt-following VLMs: Qwen2/2.5/3-VL (incl.
PaddleOCR-VL, olmOCR), InternVL2, LFM2-VL and Granite-Vision. Formula/line
recognizers and fixed-task document VLMs (GOT, GLM-OCR, LightOnOCR,
DeepSeek-OCR2, …) run the task prompt they were trained on and warn that the
option is ignored. Unknown command-line options now warn instead of being
silently swallowed as input text.

**Token usage, load control and OpenAI-shaped OCR.**

- `/v1/embeddings` `usage.prompt_tokens` (and `/api/embed`'s
  `prompt_eval_count`) report the tokenizer ids the model actually saw,
  specials included and padding excluded. The C API exposes the same count as
  `crispembed_last_prompt_tokens()`. Families whose tokenizer count isn't
  observed (LFM2, typed decision, UltraBERT) report 0.
  `CRISPEMBED_SERVER_USAGE_TOKENS=0` restores the old zeros.
- `CRISPEMBED_SERVER_METRICS=1` adds `GET /metrics` (Prometheus text):
  `crispembed_requests_running` (holding a model lock), `_waiting`, `_inflight`,
  admitted/rejected/completed counters, request seconds and reported tokens.
- `CRISPEMBED_SERVER_MAX_INFLIGHT=N` answers POSTs beyond N in flight with
  `429` before any model is touched, instead of queueing them invisibly behind
  the model lock. GET probes are never capped. `CRISPEMBED_SERVER_RETRY_AFTER=S`
  adds a `Retry-After` header to those 429s.
- `CRISPEMBED_SERVER_OPENAI_CHAT=1` adds `POST /v1/chat/completions` and
  `GET /v1/models` for the `--ocr` model. Each request needs the last user
  message to carry exactly one `image_url` as a base64 data URL; its text
  parts become the per-request prompt. Remote/file URLs, streaming, `n>1` and
  tools are rejected rather than ignored. `usage.completion_tokens` is the
  observed decode steps, and `prompt_tokens` is 0 because the OCR ABI doesn't
  expose it. The scalar route estimates `finish_reason` from the cap and
  reports `crispembed.eos_verified=false`. Encoded image files are limited to
  `CRISPEMBED_SERVER_MAX_IMAGE_BYTES` (default 64 MiB).
- [PaddleOCR-VL continuous batching](../../docs/paddle-server.md) is opt-in. Set
  `CRISPEMBED_SERVER_PADDLE_BATCH=1` and `CRISPEMBED_PADDLE_BATCH=1` with a
  supported `--ocr` model for shared decoding, request-local prompts and
  verified terminal IDs. The OpenAI-shaped endpoint stays separately gated.
- Send `Content-Type: application/json`. Without it, curl's `-d` default
  (`application/x-www-form-urlencoded`) is capped at 8 KiB and returns 413,
  which a page image or a large batch will hit.

```bash
CRISPEMBED_SERVER_OPENAI_CHAT=1 CRISPEMBED_SERVER_METRICS=1 CRISPEMBED_SERVER_MAX_INFLIGHT=4 \
  crispembed-server --ocr qwen2-vl-ocr.gguf   # any --ocr model
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "max_tokens": 1024, "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Read the page."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 page.png)"'"}}]}]}'
```
