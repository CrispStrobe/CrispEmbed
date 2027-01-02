# Bindings, model conversion and architecture

[Project overview](../../README.md) · [Guide index](README.md)

## Language bindings

Python, Rust, Dart, and the CLI expose the same core inference features from the
shared C ABI (dense/batch encode, Matryoshka, prefix, sparse, ColBERT, rerank).

| | Python | Rust | Dart | C |
|---|---|---|---|---|
| Word alignment | `CrispEmbed.align_words` | `CrispEmbed::align_words` | `CrispEmbed.alignWords` | `crispembed_word_align` |
| Diacritics | `CrispDiacritizer` | `Diacritizer` | `CrispDiacritizer` | `crispembed_diacritizer_*` |
| Splitting scans into documents | `CrispDocSplit` | `DocSplitter` | `CrispDocSplit` | `crispembed_doc_split_*` |

These three are newer than the latest release (v0.17.21) and the published Rust and Dart
packages (0.16.1): build them from this repository.

```python
# Python  (needs the shared lib: --shared or -DCRISPEMBED_BUILD_SHARED=ON)
from crispembed import CrispEmbed
model = CrispEmbed("all-MiniLM-L6-v2.gguf")
vecs = model.encode(["Hello world", "Goodbye world"])   # (2, 384), one batched GPU call
model.set_dim(128); model.set_prefix("query: ")
```

The Python package is not on PyPI. Use it from a clone:

```bash
cmake -S . -B build -DCRISPEMBED_BUILD_SHARED=ON && cmake --build build -j
pip install numpy
export PYTHONPATH=$PWD/python        # finds the library in build/
```

```rust
// Rust  —  crispembed = "0.16"          (crates.io; see "Rust crate" below)
let mut model = crispembed::CrispEmbed::new("model.gguf", 0)?;
let vec = model.encode("Hello world");
```

```dart
// Dart / Flutter  (iOS Metal, Android Vulkan/NEON, desktop)
final model = CrispEmbed('model.gguf');
final vec = model.encode('Hello world');   // Float32List(384)
```

```c
/* C ABI */
void *ctx = crispembed_ocr_model_init("ppformulanet-l-q8_0.gguf", 4);
const char *latex = crispembed_ocr_model_recognize(ctx, pixels, w, h, ch, &len);
```

The experimental engines have their own Python wrappers (`CrispMinerU`, `CrispOXR`,
`CrispOXRLayout`, `CrispMarker`, `CrispMoEdern`, `CrispSystemOne`). Their gates apply
to every binding. The C API `crispembed_last_prompt_tokens()` does not have Rust/Dart
wrappers yet. The HTTP server's routes are covered above: embeddings in four dialects,
`/rerank` and `/v1/rerank`, `/ocr/model`, the OCR pipeline, `/systemone`, and the gated
`/metrics` and `/v1/chat/completions`.

Per-language parity scripts (`tests/feature_parity.py`, the Rust/Dart
`feature_parity` examples) verify the wrappers against the CLI. Embedding
models also export as **Ollama-compatible** GGUFs (`--ollama` converter flag).

### Rust crate

```toml
[dependencies]
crispembed = "0.16"          # safe wrapper; crispembed-sys is the raw FFI layer
```

`crispembed-sys` vendors the C/C++ sources and builds them with cmake, so the
crate needs **cmake and a C++17 compiler** but nothing preinstalled — and it
works offline, on docs.rs, and on any target. ggml is linked statically into a
single `libcrispembed`, so there is one library to ship. A cold build takes a
few minutes.

To skip that compile, point the crate at a prebuilt library from the
[releases](https://github.com/CrispStrobe/CrispEmbed/releases) — matching the
crate version — and build.rs links it instead of invoking cmake:

```bash
gh release download v0.16.1 -R CrispStrobe/CrispEmbed -p 'crispembed-macos-arm64.tar.gz'
mkdir -p lib && tar xzf crispembed-macos-arm64.tar.gz -C lib
export CRISPEMBED_SYS_LIB_DIR=$PWD/lib
cargo build       # links the prebuilt; no cmake, no source build
```

No C/C++ sources are needed on this path — not the repository, not the ggml
submodule, not the vendored copy. `build.rs` looks for a prebuilt library
first and only resolves sources if it actually has to compile them. (Between
`a3156a2a` and v0.17.0 it resolved sources unconditionally, so this documented
workflow failed with *"crispembed sources not found"* even with a valid
`CRISPEMBED_SYS_LIB_DIR`; `rust-crates.yml` now regression-tests it.) On native
desktop targets, an unusable directory emits a `cargo:warning` and falls back.
Mobile and other cross targets require an explicit target prebuilt directory
and fail before host discovery or CMake. iOS uses a complete merged static
archive; Android uses a verified shared-library closure. See the
[mobile Rust link contract](../../docs/rust-mobile-prebuilt.md).

The release tarballs ship `libcrispembed` alongside separate `libggml*`
libraries, so with this path all of them have to travel with your binary — the
from-source default produces just the one. Release assets exist for linux
x86_64/arm64, macOS arm64, Windows x86_64 (plus CUDA/Vulkan variants), Android
and iOS; other native desktop targets (including x86_64 macOS) can use the
source build. Cross builds require a separately prepared target library.

GPU backends are cargo features: `metal`, `cuda`, `vulkan`.

For what is newer than 0.16.1, use a clone with the ggml submodule:
`crispembed = { path = "../CrispEmbed/crispembed" }`.

---

## Converting & quantizing models

```bash
# Encoders (BERT / XLM-R) and decoders (Qwen3 / Gemma3)
pip install torch transformers gguf
python models/convert-bert-to-gguf.py --model sentence-transformers/all-MiniLM-L6-v2 --output out.gguf --crisp
python models/convert-decoder-embed-to-gguf.py --model Octen/Octen-Embedding-0.6B --output octen.gguf

# Quantize (Q8_0 recommended; Q4_K for max compression)
./build/crispembed-quantize model.gguf model-q8_0.gguf q8_0
./build/crispembed-quantize model.gguf model-q4_k.gguf q4_k --threads 8   # same file, sooner

# Import a stock llama.cpp VL model (LLM GGUF + mmproj) byte-for-byte, no re-quant
python models/merge-llamacpp-gguf.py --llm InternVL2_5-1B-Q8_0.gguf \
    --mmproj mmproj-InternVL2_5-1B-f16.gguf --output internvl2_5-1b-crispembed.gguf
```

GGUFs are quantized with an **importance matrix** (imatrix, activation-weighted),
A/B-validated per model class with a task-appropriate metric (mean cosine for
embedders, Kendall-τ for rerankers, span-F1 for NER, etc.). `-m <model>`
auto-downloads each model's best-tested small flavor; `-q8` / `-q4k` / `-iq4xs`
suffixes pick a specific variant.

| Type | Compression | Quality (cos vs F32) |
|------|-------------|----------------------|
| Q8_0 | ~3.8× | > 0.995 (recommended) |
| Q6_K | ~4.5× | > 0.99 |
| Q5_K | ~5× | > 0.98 |
| Q4_K | ~5.5× | > 0.95 (max compression) |

Pre-converted models: **[huggingface.co/cstr](https://huggingface.co/cstr)**.

## Architecture

Model type is auto-detected from GGUF metadata at load:

- **Encoders** (BERT/XLM-R/MPNet/NomicBERT/ModernBERT/GTE-v1.5/DeBERTa-v2/SPLADE)
  → `src/crispembed.cpp`. Variants detected from tensor names (RoPE vs learned
  positions, rel-attn-bias, pre-LN, fused GeGLU).
- **Decoders** (Qwen3/Gemma3/BidirLM-Omni) → `src/decoder_embed.cpp`.
- **Vision / audio** (BidirLM-Omni) → `src/bidirlm_vision.cpp` /
  `src/bidirlm_audio.cpp`, opened lazily.

The HTTP server exposes four embedding dialects (native, OpenAI, Ollama batch &
legacy) plus face, ViT/CLIP, OCR, NER, LID, KIE, document-OCR, and preprocessing
endpoints. See [PLAN.md](../../PLAN.md) (roadmap), [HISTORY.md](../../HISTORY.md) (milestones),
and [LEARNINGS.md](../../LEARNINGS.md) (deep dives) for detail. Every runtime
`CRISPEMBED_*` switch is listed in [docs/environment-variables.md](../../docs/environment-variables.md).
