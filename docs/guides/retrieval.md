# Retrieval, alignment and linguistic analysis

[Project overview](../../README.md) · [Guide index](README.md)

## Text embeddings & retrieval

Ten architectures, auto-detected from GGUF tensor names. Dense, sparse, and
multi-vector heads all run through ggml graphs with GPU dispatch.

### Verified parity (cos vs HuggingFace)

30 embedding models validated at cos ≥ 0.965; a representative slice:

| Model | Type | Dim | F32 | Q8_0 | Q4_K |
|-------|------|-----|-----|------|------|
| all-MiniLM-L6-v2 | BERT | 384 | 0.999999 | 0.9995 | 0.97 |
| multilingual-e5-large | XLM-R | 1024 | 0.999997 | 0.9999 | 0.99 |
| gte-modernbert-base | ModernBERT | 768 | 0.999991 | 0.9999 | — |
| granite-embedding-311m-r2 | ModernBERT | 768 | 1.000000 | 0.9998 | — |
| granite-embedding-97m-r2 | ModernBERT | 384 | 1.000000 | 0.9996 | — |
| nomic-embed-text-v2-moe | NomicBERT MoE | 768 | 1.000000 | 0.9996 | 0.966 |
| EmbeddingGemma-300m | Gemma3 | 768 | 1.000000 | 0.9998 | 0.98 |
| Qwen3-Embedding-0.6B | Qwen3 | 1024 | 0.999895 | 0.9996 | 0.97 |
| Octen-Embedding-8B | Qwen3 | 4096 | — | — | 0.965 |

Q8_0 = all PASS (cos ≥ 0.995). `—` in Q4_K = SwiGLU/GeGLU too sensitive for
aggressive quants (defaults to Q8_0). The full table lives in
[PERFORMANCE.md](../../PERFORMANCE.md).

CrispEmbed also loads the **official/community `gemma-embedding` GGUFs** directly
(llama.cpp SPM exports, e.g. `ggml-org/embeddinggemma-300m-*-GGUF`). These ship
without the SentenceTransformers Dense head — llama.cpp applies it from an
external file — so their raw output is the backbone mean-pool. Bake the Dense
head in with `models/add-st-dense-to-gguf.py` for HF-compatible embeddings
(cos 0.984 vs HF), or just pull the ready-made `embeddinggemma-300m-qat`.

### MoEdernColBERT and Josev SystemOne (experimental, default-off)

| Model | Registry alias | What | Gates | License |
|---|---|---|---|---|
| SauerkrautLM-MoEdernColBERT 1.5M / 27M / 115M | `moedern-1.5m`, `moedern-27m`, `moedern-115m` | Raw-text query/document multivectors and MaxSim scores (`CrispMoEdern`, `crispembed_moedern_*`) | `CRISPEMBED_MOEDERN_*` (27M/115M also `_FAMILY`) | Apache-2.0 |
| Josev-2B SystemOne | `josev2b-systemone` | Joint-schema text decisions (`--systemone`, `POST /systemone`, `CrispSystemOne`) | `CRISPEMBED_JOSEV_*` + `CRISPEMBED_QWEN35_OCR` | Apache-2.0 |

Gate details: [environment variables](../../docs/environment-variables.md).

### Word alignment

`crispembed -m awesome-align-co --align "der Hund schläft ||| the dog sleeps"` or
`model.align_words(words_a, words_b)` links the words of two sentences with
awesome-align, SimAlign, PhilBerta-WordAlignment or Ugarit's Greek model. Names and
conversion are described in [word alignment](../../docs/word-alignment.md); on CPU they give
the links of the original PyTorch models.

### Sparse, ColBERT & reranking (BGE-M3)

```python
from crispembed import CrispEmbed
model = CrispEmbed("bge-m3.gguf")

vec    = model.encode("Hello world")                 # dense, L2-normalized (1024,)
sparse = model.encode_sparse("Hello world")          # {token_id: weight}   (SPLADE-style)
multi  = model.encode_multivec("Hello world")        # (n_tokens, 128)      (ColBERT)

reranker = CrispEmbed("bge-reranker-v2-m3.gguf")
score = reranker.rerank("query", "document")         # cross-encoder logit
ranked = model.rerank_biencoder("query", ["d1","d2"], top_n=2)   # cosine
```

LFM2.5-ColBERT (128-d per token) and thirteen cross-encoder rerankers are
supported — including the full Ettin family (17M–1B, ModernBERT-based).
Sparse/ColBERT heads are written into the GGUF by the converter and detected
via `has_sparse` / `has_colbert`.

**LFM2.5-Encoder-230M** loads LiquidAI's official GGUFs and exposes raw or
normalized token features plus tied masked-LM predictions. Use
`crispembed -m lfm2-encoder-230m --fill-mask "The capital of France is [MASK]."`
or Python `model.fill_mask(...)` / `model.encode_tokens(..., normalize=False)`.
F16 is the default; CPU inference is validated against the official Python
model. GPU encoder APIs require `CRISPEMBED_LFM2_ENCODER=1` pending GPU parity.
Calibrated downloads are available as `lfm2-encoder-230m-mixed330`,
`lfm2-encoder-230m-mixed210` and `lfm2-encoder-230m-q4k` from
[cstr/LFM2.5-Encoder-230M-GGUF](https://huggingface.co/cstr/LFM2.5-Encoder-230M-GGUF).
For mixed profiles, use `CRISPEMBED_LFM2_F32_DOT=1` for the measured precision mode.
The HTTP server exposes `/tokens`, `/masked-logits` and `/fill-mask`;
`/health` reports `masked_lm` when available.

This is a general-purpose masked encoder; retrieval needs task-specific
fine-tuning. See [usage and parity results](../../docs/lfm2-encoder.md).

**Byte-level BPE tokenizers transcribe the pre-tokenizer regex the checkpoint
declares** (`src/core/bpe.h`), one per family — Qwen2/Qwen3, LFM2.5, and the
DeepSeek-OCR-2 / Unlimited-OCR Split sequence — validated against HuggingFace's
own `pre_tokenize_str()` in model-free CI. Older builds used a whitespace-split
approximation that collapsed whitespace runs and dropped newlines, so multi-line
documents and non-ASCII punctuation (German typographic quotes, dashes,
currency) tokenized differently from the reference. Set
`CRISPEMBED_BPE_LEGACY_WHITESPACE=1` to restore the old ids for bisection.

---

## Diacritics

`--diacritize` adds the marks that Hebrew, Arabic and Ancient Greek texts often leave
out. A model only chooses marks for each letter, so the text itself cannot change. Marks
that are there already stay.

| Name | For | Size | License |
|---|---|---:|---|
| `nakdimon` | modern Hebrew | 16 MB | MIT |
| `older-hebrew-points` | the Hebrew of the Bible and the Mishnah | 12 MB | MIT |
| `rabbinic-hebrew-points` | the Hebrew and Aramaic of the Talmud and rabbinic texts | 12 MB | CC BY 4.0 |
| `ichkil` | Arabic | 8 MB | MIT |
| `ancient-greek-accents` | accents and breathings of Ancient Greek | 12 MB | CC BY-SA 4.0 |

```bash
./build/crispembed --auto-download --diacritize ichkil "ذهب الولد إلى المدرسة"
# ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ
./build/crispembed --auto-download --diacritize nakdimon -f text.txt --skip-marked-words
```

In our tests about nine of ten words were right in modern Hebrew (90.5–91.3 %), Arabic
news (88.2–88.9 %) and Ancient Greek (91.0 % as printed); texts from the Bible and the
Mishnah are harder. So check the result where it matters: `--json` gives each letter its
probability, and the [library](../../docs/diacritizer-format.md) also the certainty of
each word and other readings. The [guide](../../docs/diacritics.md) has the test texts, a
comparison with a rule-based tool and the limits.

## NER, KIE & language ID

- **NER** — zero-shot **GLiNER** (LFM2.5-350M bidirectional backbone; arbitrary
  entity types at inference, all 16 layers cos = 1.0 vs HF) and fixed-label
  **BERT/XLM-R** (`bert-base-ner` EN, `xlmr-ner-hrl` 10 languages). One `--ner`
  API, backend auto-detected.
- **KIE** — chains OCR + GLiNER to pull key-value fields from receipts/invoices/
  forms, no new model. `--kie`, `POST /kie/extract`, `CrispKIE`.
- **LiLT** — layout-aware document understanding (RoBERTa + layout transformer
  via BiACM), 130M, MIT, FUNSD token classification. 25/25 layers cos = 1.0.
- **LID** — CLD3 (109 langs) / GlotLID (2102 ISO 639-3) text language ID, used to
  auto-select the Tesseract model in the OCR pipeline.

```bash
./build/crispembed -m gliner-lfm --ner "Maria Schmidt arbeitet bei Siemens in München"
# Maria Schmidt → person, Siemens → organization, München → location
```
