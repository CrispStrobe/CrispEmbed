# InternVL2-1B quantization and precision modes

Status: diagnostic evidence and opt-in recipes. The published Q8_0/Q4_K files,
aliases, defaults and app pins remain unchanged. This document records the
measured recipes, backend precision findings, resource costs and limits for
[OpenGVLab/InternVL2-1B](https://huggingface.co/OpenGVLab/InternVL2-1B).

## Artifact census

The pinned GGUF revision `cstr/internvl2-1b-crispembed-GGUF@3c5ec35f4d92`
contains:

- `internvl2-1b-f16.gguf` (2,426,080,032 bytes): matrix weights F16 except
  `l.embed_tokens.weight` and `l.lm_head.weight` in F32, norms/biases F32.
- `internvl2-1b-q8_0.gguf` (1,004,997,024 bytes): every decoder and vision
  matrix Q8_0 (including `v.blk.*` and `v.proj.*`); this predates the quantizer's
  vision/projector F16 rule.
- `internvl2-1b-q4_k.gguf` (758,142,304 bytes): 896-wide attention, gate/up and
  LM-head rows are Q4_0, not Q4_K; only 24 `l.blk.*.ffn_down.weight` tensors
  are Q4_K. Q4_K requires a 256-column super-block and cannot apply to the
  896-wide InternVL2-1B decoder.

## Measured recipes

`tools/internvl2_quant_recipes.json` and
`CRISPEMBED_QUANTIZE_INTERNVL2_POLICY` record the measured recipes:

| Policy | Requested base / source | Actual stored types | Size |
|---|---|---|---:|
| `internvl2_q8_v1` | `q8_0` from pinned F32 conversion | vision/projector F16; all decoder matrices + embeddings/LM head Q8_0; norms F32 | see final receipt |
| `internvl2_compact_v1` | `q4_k` from pinned F16 | vision/projector F16; attention/embeddings/LM head/gate/up Q8_0; `ffn_down` Q6_K; norms F32 | see final receipt |

`internvl2_compact_v1` intentionally records that it contains **no Q4_K
tensor**: the 896-wide decoder rows force the Q4_K target to fall back, and a
true Q4_K `ffn_down` was not accurate enough. In the bounded fresh pages, the
common Q4_K `ffn_down` recipes reached the owner's logit-cosine floor (>0.94)
but stopped early on `simple_table` (EOS at token 27–28) and lost
`simple_form` text. Q5_K `ffn_down` improved the table but still changed
decoded output; Q6_K `ffn_down` with Q8_0 gate/up and attention was the
smallest tested recipe that decoded both fresh pages exactly under the strict
CUDA path.

## Precision findings

The original strict stage-parity failures had several independent causes:

1. All backends used tanh GELU while upstream `InternViT`/projector use exact
   erf GELU. The default-off `CRISPEMBED_INTERNVL2_GELU_ERF=1` arm isolates
   this port mismatch.
2. CPU quantized matmuls quantized F32 activations to Q8_0/Q8_K inside
   `vec_dot`. The strict path now uses the shared per-row dequantize/F32-dot
   custom op for CPU quantized weights.
3. CUDA default quantized kernels (MMVF/MMVQ/MMQ/fusions) and flash attention
   staged operands/accumulators in reduced precision. `GGML_PREC_F32` now
   routes quantized products to dequantize-to-F32 cuBLAS and disables
   quantized fusion; CUDA/Metal attention uses explicit F32 matmul+softmax.
4. Vulkan's fp16-capable shader family compiles F32 and dequant matmuls with
   `FLOAT_TYPE=float16_t`, and quantized matmuls default to the f16-accumulator
   pipeline; flash attention also stages in FP16. Under `GGML_PREC_F32`, the
   Vulkan backend now selects the existing `_fp32` shader family
   (`FLOAT_TYPE=float`, `ACC_TYPE=float`), disables Q8_1/integer-dot
   activation quantization, and uses the fp32 scalar flash-attention shader.

### Vulkan precision scopes

`CRISPEMBED_INTERNVL2_PRECISION_MODE` selects components independently:
`default`, `attn`, `vision`, `vision_attn`, `llm`, `matmul`, `full`; the legacy
`CRISPEMBED_INTERNVL2_F32_EXACT=1` is the `full` alias. On the physical Vulkan
T4 sweep (`simple_form`, `simple_table`, erf arm):

- `legacy` failed strict `cos_min < 0.999` and decoded `simple_table` wrongly
  for F32.
- `attn`, `vision`, `llm` and `matmul` each left a strict cosine failure or a
  decoded failure.
- **`vision_attn`** (vision/projector F32 matmuls + F32 attention/KV, decoder
  matmuls left at default precision) cleared every `cos_min < 0.999` stage and
  decoded both pages exactly for both F16 and F32. Its final-logit cosine was
  1.000000 (F32) and 0.999894–0.999913 (F16). The remaining F32 hidden-state
  absolute drift (worst 0.928 vs 0.042 for `full`) comes from default-precision
  decoder matmuls.
- `full` gives the smallest hidden-state absolute error but is slower and
  raises host RSS/GPU memory slightly; it stays the strict reference.

## Resources and limits

- Vulkan generate-only probes: F16 `legacy` used about 2.6 GB host RSS / 2.5 GB
  GPU delta and ~9 decode ms/token; `full` raised prefill from ~0.34 s to
  ~0.85 s, host RSS to ~3.0 GB and GPU delta to ~2.6 GB, with decode ~9.2
  ms/token on `simple_form`. F32 conversion uses ~3.9–4.3 GB host RSS and
  ~3.8–3.9 GB GPU delta.
- CUDA full-precision quantized products are slower than legacy MMQ: on T4,
  generate-only Q8 `simple_form` took ~0.6 s legacy vs ~2.2–2.4 s full, and
  decode ~5 ms/token legacy vs ~20–25 ms/token full; F16 `full` was only
  ~1.25× legacy prefill with matching decode. Full strict mode also adds a
  temporary F32 matrix copy on CUDA (largest LM head ~544 MB); F16 LM head
  avoids that temporary.
- The old graph computed `lm_head` over every prefill token, allocating a
  `[vocab, T]` F32 logits buffer (~1.1 GB for `simple_form`, ~2.06 GB for
  13-tile pages). Generation now applies `lm_head` to the last token only; the
  parity harness keeps full-sequence logits for teacher forcing.
- Peak RSS/VRAM in the fresh-comparison receipts includes the teacher-forced
  parity pass and reference arrays. The generate-only resource probes are the
  inference profile.
- No Metal hardware run is included; Metal precision gates remain separate.
- No artifact, alias, quantizer default, or app pin is changed by these
  receipts.

Receipts: [Vulkan precision modes](../tests/results/vlm-runtime-internvl2-precision-modes-vulkan-20261218.json),
[Vulkan generate resources](../tests/results/vlm-runtime-internvl2-generate-resources-vulkan-20261218.json).
