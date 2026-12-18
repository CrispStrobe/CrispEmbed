---
license: mit
language:
  - en
  - de
  - zh
  - ja
  - ko
tags:
  - ocr
  - document-understanding
  - vision-language-model
  - gguf
  - crispembed
base_model: OpenGVLab/InternVL2-1B
library_name: gguf
pipeline_tag: image-text-to-text
---

# InternVL2-1B — CrispEmbed GGUF

GGUF conversions of [OpenGVLab/InternVL2-1B](https://huggingface.co/OpenGVLab/InternVL2-1B) for use with [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed).

Smallest competitive VLM for OCR — ideal for edge, mobile, and WASM deployment.

## Model Details

| Property | Value |
|----------|-------|
| Architecture | InternVL2 (InternViT-300M + Qwen2-0.5B) |
| Total Parameters | ~0.9B |
| Vision Encoder | InternViT-300M-448px (24L, 1024d, identical to InternVL2.5-2B) |
| Projector | Pixel unshuffle (4:1) + LayerNorm + Linear + GELU + Linear |
| LLM Decoder | Qwen2-0.5B-Instruct (24L, 896d, GQA 14/2, SwiGLU, RMSNorm) |
| Input Resolution | 448x448 per tile, dynamic tiling (1-12 tiles) |
| License | MIT |
| OCRBench | 779 |

## Available Quantizations

| File | Size | Compression | Notes |
|------|------|-------------|-------|
| `internvl2-1b-f16.gguf` | 2.3 GB | 1x | Full precision |
| `internvl2-1b-q8_0.gguf` | 1.005 GB | 2.3x | Default CrispEmbed alias |
| `internvl2-1b-q4_k.gguf` | 758 MB | 3.0x | Explicit compact alias, lower OCR accuracy on the matched German prose and table controls |

## Parity Verification

All components verified against Python reference (cos=1.000000):
- Vision encoder: 4/4 layers PASS
- Projector: PASS
- LLM decoder (Qwen2): 2/2 layers PASS

## Precision and quantization notes (18 December 2026)

The three files above are unchanged. Their precision limits and two opt-in source-side
quantization policies are documented in CrispEmbed `docs/internvl2-quantized.md`; the
source-side files are not uploaded to this repository.

- InternVL2-1B decoder hidden width is 896, which is not divisible by the 256-column K-quant
  super-block. The published `q4_k` file therefore stores 896-wide attention, gate/up and
  LM-head rows as Q4_0 and only `ffn_down` as Q4_K.
- The opt-in `internvl2_q8_lmhead_v1` recipe (requested `q8_0` from the F32 conversion,
  vision/projector F16, decoder/embedding Q8_0, **F16 LM head**, 1.420 GB) decoded both bounded
  fresh pages exactly under strict `full` on CPU, CUDA and Vulkan (final-logit cosine min
  0.999686 / 0.999714) and under CUDA `legacy`; CPU/Vulkan `legacy` changed `simple_table`
  token 67. The F16 LM head removes the `simple_form` token-34 near-tie of the earlier Q8-head
  policy `internvl2_q8_v1` (1.293 GB, still available for comparison).
- The opt-in `internvl2_compact_v1` recipe (requested `q4_k` from F16, vision/projector F16,
  Q8_0 attention/embedding/head/gate/up, Q6_K `ffn_down`, 1.267 GB) contains no Q4_K tensor;
  strict `full` decoded both pages exactly on CPU, CUDA and Vulkan (final-logit cosine min
  0.999149 / 0.998906, worst decoder-layer 0.986023), but legacy and `vision_attn` failed decoded
  output (legacy `simple_table` early EOS; `vision_attn` failed CUDA both pages). True Q4_K
  `ffn_down` recipes (0.901–1.253 GB) failed decoded tests (early EOS on `simple_table`, text
  loss on `simple_form`). See
  [docs/internvl2-quantized.md](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/internvl2-quantized.md).
- Six-page CUDA T4 CLI panel (`--ocr --ocr-max-tokens 4096`, strict `full`, erf) scored mean CER
  0.1132 (Q8) and 0.1066 (compact) against page ground truth, versus 0.1241 for the recovered
  upstream reference and 0.3995 for the old Q4_K baseline; both matched the recovered upstream
  text exactly on `en_prose.png` and `table.png` (Q8 also on the English form). Each page decoded
  in 8–21 s on T4; details and receipts are in
  [docs/internvl2-quantized.md](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/internvl2-quantized.md).
- Exact-erf GELU and strict F32 precision remain opt-in (`CRISPEMBED_INTERNVL2_GELU_ERF`,
  `CRISPEMBED_INTERNVL2_PRECISION_MODE=full`; `CRISPEMBED_INTERNVL2_F32_EXACT=1` is its legacy
  alias). No file, alias or default in this repository is repinned by these diagnostics.

## Credits

- Original model: [OpenGVLab/InternVL2-1B](https://huggingface.co/OpenGVLab/InternVL2-1B) (MIT)
- GGUF conversion: [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed)
