# Performance, platforms and quantisation

[Project overview](../../README.md) · [Guide index](README.md)

## Performance

Apple M1, Metal, all-MiniLM-L6-v2:

| Engine | Single text | Batch (10) |
|--------|-------------|------------|
| **CrispEmbed** (Python ctypes) | **3.6 ms** / 280 t/s | **12.7 ms** / **787 t/s** |
| fastembed-rs (Rust ONNX) | 3.8 ms / 263 t/s | 18.9 ms / 528 t/s |
| HuggingFace (PyTorch) | 12.2 ms / 82 t/s | 29.8 ms / 335 t/s |

Full multi-model and Ollama Q8_0/Q4_K numbers in [PERFORMANCE.md](../../PERFORMANCE.md).
Benchmark with `./benchmark.sh [--multi]`.

Recent OCR highlights (details and hosts in PERFORMANCE.md):

- MiniCPM-OCR default path: 506 s for the five-case bench vs 3264 s for the old path and 439 s
  for Transformers; token-identical on 20 real pages.
- Unlimited-OCR-2 F32 vision: about 1.44x faster, IDs and text exact vs the original on the
  trial pages.
- PP-OCRv6 native: CER 0.0031 on the synthetic corpus (table above).

### One-shot CLI startup

Those are *warm* numbers. A one-shot `crispembed -m model.gguf --json "text"`
also pays a fixed init, which used to be ~0.9 s on an M1 and dominated
short-text CLI/scripting use. Measured 2026-08-05, multilingual-e5-small q8_0,
same binary, output byte-identical:

| | one-shot total | Metal device init |
|---|--:|--:|
| before | 895 ms | 683 ms |
| after | **186 ms** (4.8x) | 29 ms |

Almost all of it was ggml-metal's persistent `MTLBinaryArchive` pipeline cache
(`~/Library/Caches/ggml-metal/*.archive`): it is append-only across every
engine and binary on the machine, had grown to 683 MB, and cost ~1 ms/MB to
open — while a one-shot CLI can never write an entry back to it (the archive is
serialised from a static destructor, which `_exit()` skips). CrispEmbed now
skips an archive larger than 64 MB. Env gates:

| Variable | Effect |
|---|---|
| `CRISPEMBED_METAL_PIPELINE_CACHE_MAX_MB=N` | archive size cap in MB (default 64). `0` = uncapped = pre-2026-08-05 behaviour |
| `CRISPEMBED_INIT_BENCH=1` | print the per-component init profile (gguf parse / vocab / tokenizer / backend / weights) to stderr |
| `CRISPEMBED_GGUF_REPARSE=1` | restore the second GGUF metadata parse the loader used to do (~29 ms on a 250k-token vocab) |
| `CRISPEMBED_GPU_PREF_CPU_LEGACY=1` | restore the old behaviour where `--gpu-backend cpu` fell through to the GPU |
| `CRISPEMBED_ONESHOT_CPU=1` | opt in to the CPU backend for a CLI run that did not pass `--gpu-backend` |
| `CRISPEMBED_FORCE_CPU=1` | force the CPU backend for the embedding engine (pre-existing) |

`--gpu-backend cpu` now genuinely skips GPU device init (0.14 s one-shot); it
previously matched no GPU device, warned, and fell back to Metal anyway.
Delete the archive to reclaim the disk — nothing depends on it.

---

## Platform and backend status

| Backend | Status | Caveats |
|---|---|---|
| CPU (x86-64, arm64) | Reference path for every engine | Hosted qualification receipts use the portable build (`GGML_NATIVE=OFF`); `-march=native` can move cosines by ~1e-2 on some VLMs |
| CUDA | Encoders and many OCR/VLM graphs; audited on a T4 | Several engines are CPU-only graphs (UltraBERT, MoEdern, Josev, Ovis/MiniCPM decoders, PP-FormulaNet, …); some quantized VLM recipes qualify on CPU but not CUDA (e.g. Unlimited-OCR-2 Q8_0). See [GPU support matrix](../../docs/gpu-support-matrix.md) |
| Metal | Encoders, OXR/D-FINE, TeleOCR/MinerU, MI-GAN and others audited on M1 | macOS desktop vectors differ from Linux by up to 2.6e-3 because the Metal backend is selected; `CRISPEMBED_FORCE_CPU=1` matches Linux arm64 within 5e-7 |
| Vulkan | Android and Windows. [A1000 OCR checks](documents.md#ocr-reference-and-gpu-checks) cover PP-OCRv6 and LightOnOCR-2 | Other engines and devices need separate measurements |
| WASM | Small OCR engines, SIMD / threads / WebGPU tiers | Large VLM engines excluded; packaged embedding vectors differ from native within a documented tolerance (max_abs ≤ 0.0101) |

## Quantized and experimental variants

An alias ending in `-experimental` flags a variant with known differences
from its reference. Other aliases can also lose accuracy on particular
tasks. Use the [per-model comparisons](../../docs/quantized-models.md) to check
token agreement, retrieval scores and OCR errors for the exact file.

For retrieval, keep the same model and precision when building and querying
an index. Rebuild the index when changing precision. For OCR, check
numbers, line order and the end of long pages against known text.

The OXR mixed variant `f16layers_q8head_lmhead_f16` and the Unlimited-OCR-2
variant `unlimited_ocr2_q8_shared16_vision16_v1` are unpublished experiments.
The [quantization notes](../../docs/quantized-models.md) describe their results
and the limitations of the published Q4_K_MIX weights.
