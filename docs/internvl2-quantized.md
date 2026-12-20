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
| `internvl2_q8_lmhead_v1` (selected) | `q8_0` from pinned F32 conversion | vision/projector matrices F16 (4-D `v.patch_embed` kept F32 for host conv); decoder matrices + embeddings Q8_0; **LM head F16**; norms/biases F32 | 1,420,293,824 B (1.420 GB) |
| `internvl2_q8_v1` (earlier Q8-head candidate) | `q8_0` from pinned F32 conversion | vision/projector matrices F16 (4-D `v.patch_embed` kept F32 for host conv); all decoder matrices + embeddings/LM head Q8_0; norms/biases F32 | 1,292,903,616 B (1.293 GB) |
| `internvl2_compact_v1` (selected compact) | `q4_k` from pinned F16 | vision/projector matrices F16 (source `v.patch_embed` F16); attention/embeddings/LM head/gate/up Q8_0; `ffn_down` Q6_K; norms/biases F32 | 1,266,974,176 B (1.267 GB) |

`internvl2_q8_lmhead_v1` keeps the F32-source Q8 decoder but stores `l.lm_head.weight`
as F16. That removes the greedy near-tie on `simple_form` that `internvl2_q8_v1`
showed under strict `full`: both fresh pages now decode exactly under `full` on
CPU, CUDA and Vulkan (logit cosine min 0.999686/0.999714). CUDA legacy also
decodes both pages exactly; CPU and Vulkan legacy decode `simple_form` exactly
and change `simple_table` token 67 (CER 0.0272). The measured tensor artifact
(`q8_f32src_lmhead_f16`, SHA-256 `19498aa6fdb1…`, 1,420,293,728 B) was built
with the same tensor rules; the named policy adds the
`internvl2.quantization.policy` key (policy artifact 1,420,293,824 B, SHA-256
`369f03983dbc…`).

`internvl2_compact_v1` intentionally records that it contains **no Q4_K
tensor**: the 896-wide decoder rows force the Q4_K target to fall back, and a
true Q4_K `ffn_down` was not accurate enough. In the bounded fresh pages, the
common Q4_K `ffn_down` recipes reached the owner's logit-cosine floor (>0.94)
but stopped early on `simple_table` (EOS at token 27–28) and lost
`simple_form` text. Q5_K `ffn_down` improved the table but still changed
decoded output; Q6_K `ffn_down` with Q8_0 gate/up and attention was the
smallest tested recipe that decoded both fresh pages exactly under the strict
CUDA path. A calibration imatrix run (six pinned pages, 1,724,832-byte
importance file, F16 CLI erf) applied to true Q4_K `ffn_down` (artifacts
1.367998 GB / 1.367398 GB from F32/F16, gate/up Q8_0, F16 head) improved
final-logit cosine to 0.993068/0.990990 over the earlier 0.97914/0.98638
uncalibrated Q4_K-down recipe, but still misdecoded both pages (first diff
9/33, CER 0.4311/0.4239, worst layer cosine 0.926), so true Q4_K remains
rejected.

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

## CUDA policy check

Hosted Kaggle Tesla T4 (`sm_75`), source `a950c716c`, erf arm, bounded fresh
pages. The F16 control clears strict parity and decodes exactly in both
`vision_attn` and `full`.

- **`internvl2_q8_lmhead_v1`** (selected, F32-source Q8 + F16 LM head): both
  `legacy` and `full` decoded both pages exactly (CER/WER 0). `full`
  final-logit cosine min 0.999686/0.999714, max abs 0.4387/0.3666, worst
  decoder-layer cosine 0.996765/0.997288; `legacy` cosine min
  0.999370/0.999035. The F16 head removes the `simple_form` token-34 near-tie
  while keeping the exact default-path decode.
- **`internvl2_q8_v1`** (earlier Q8-head candidate, superseded by
  `internvl2_q8_lmhead_v1`): final-logit cosine min 0.999661/0.999700, worst
  decoder-layer cosine 0.996765/0.997288.
  - `legacy` decoded exactly on both pages (CER 0; no strict parity).
  - `vision_attn` changed decoded text (first diff 12 / 79, CER 0.3892 /
    0.0435); F32 attention/KV does not fix quantized decoder matmul error.
  - `full` decoded `simple_table` exactly but flipped `simple_form` token 34
    (CER 0.2934), a greedy near-tie that survives with logit cosine 0.999661.
    The earlier F16-source candidate with an extra F16 LM head
    (`q8_fresh_lmhead_f16`, 1.420 GB) decoded both pages exactly under `full`
    but flipped token 34 under `legacy`; the F32-source LM-head policy
    `internvl2_q8_lmhead_v1` supersedes this Q8-head recipe and resolves the
    near-tie under both modes on CUDA and under strict `full` on all backends.
- **`internvl2_compact_v1`**: final-logit cosine min 0.999149/0.998906, worst
  decoder-layer cosine 0.986023 on both pages.
  - `legacy` and `vision_attn` fail decoded output (CER 0.0539/0.9049 and
    0.1916/0.7554); the compact mix needs `full` strict precision.
  - `full` decoded both pages exactly (CER 0). This is still a quantization
    residual (worst layer cosine 0.986), not bit parity with F16/F32.

Generate-only CUDA probes (isolated generation after warm vision encoding, no
teacher-forced reference arrays):

| Variant / page | Mode | Vision ms | Prefill ms | Decode ms/token | Generate ms | RSS HWM MiB | GPU delta MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| F16 form | legacy | 1807 | 518 | 9.16 | 1092 | 2612 | 2782 |
| F16 form | full | 2414 | 730 | 10.20 | 1372 | 2612 | 2810 |
| Q8 LM-head form | legacy | 1638 | 221 | 6.38 | 639 | 1652 | 1820 |
| Q8 LM-head form | full | 2250 | 672 | 22.67 | 1990 | 1652 | 1848 |
| Q8-head form | legacy | 1858 | 228 | 5.11 | 581 | 1531 | 1698 |
| Q8-head form | vision_attn | 2451 | 479 | 6.17 | 896 | 1531 | 1734 |
| Q8-head form | full | 2467 | 746 | 24.16 | 2211 | 1531 | 2272 |
| Compact form | full | 2540 | 772 | 24.07 | 2177 | 1507 | 2250 |
| Q8 LM-head table (256-token cap) | legacy | 800 | 88 | 5.96 | 1941 | 1643 | 1690 |
| Q8 LM-head table (256-token cap) | full | 1014 | 260 | 19.05 | 5482 | 1643 | 1728 |
| Q8-head table (256-token cap) | legacy | 898 | 92 | 5.06 | 1680 | 1521 | 1568 |
| Q8-head table (256-token cap) | full | 1177 | 314 | 23.65 | 6691 | 1522 | 2152 |
| Compact table (256-token cap) | full | 1244 | 330 | 23.58 | 6698 | 1497 | 2130 |

The strict CUDA quantized path costs ~3.2–4× decode time versus legacy. The
earlier Q8-head policy added ~0.57 GB GPU delta under `full` because its Q8 LM
head was dequantized to a ~544 MB F32 temporary; the selected F16 LM head adds
only ~28–38 MiB over legacy under `full` (1848 vs 1820 MiB on `simple_form`,
1728 vs 1690 MiB on `simple_table`, ~424 MiB less than Q8-head `full`) at the
cost of ~128 MB larger weights and ~120 MiB higher host RSS.

## Vulkan policy check

Physical Colab Tesla T4, Vulkan driver 580.82.07 / NVIDIA EGL ICD, source
`a950c716c`, erf arm, same bounded fresh pages. Strict `full` quantized stages
and final logits match CPU/CUDA: Q8 final-logit cosine min 0.999661/0.999700
and compact 0.999149/0.998906, with the same decoded tokens and first-difference
positions.

- F16: `full` clears every `cos_min < 0.999` stage and decodes both pages
  exactly (final-logit max abs 0.0005/0.0006, worst hidden max abs 0.050/0.021).
  `vision_attn` also clears `cos_min < 0.999` and decodes both pages exactly
  (logit cosine 0.999913/0.999894) but leaves larger hidden-state absolute
  error (10.4 at `llm_layer_4`); `full` stays the absolute-fidelity reference.
- `internvl2_q8_lmhead_v1` (source `18eebf36e`): `full` decoded both pages
  exactly (final-logit cosine min 0.999686/0.999714, max abs 0.4387/0.3666),
  matching CPU/CUDA logits and stages. `legacy` decoded `simple_form` exactly
  and changed `simple_table` token 67 (CER 0.0272). `vision_attn` decoded both
  pages exactly but still missed strict stage cosine (0.996233/0.997055).
- `internvl2_q8_v1`: `full` decoded `simple_table` exactly and flipped
  `simple_form` token 34 (CER 0.2934) exactly as on CPU and CUDA. `legacy`
  decoded `simple_form` exactly and changed `simple_table` token 67 (CER
  0.0272). `vision_attn` decoded both pages exactly but still missed strict
  stage cosine (0.996233/0.997055); it is not strict parity.
- `internvl2_compact_v1`: `full` decoded both pages exactly (CER 0), matching
  CUDA/CPU logits and stages. `legacy` decoded `simple_form` exactly but stopped
  early on `simple_table` (first diff 6, CER 0.9049); `vision_attn` decoded
  `simple_form` exactly and changed `simple_table` token 67 (CER 0.0272).

Generate-only Vulkan probes (4 threads, isolated generation):

| Variant / page | Mode | Vision ms | Prefill ms | Decode ms/token | Generate ms | RSS HWM MiB | GPU delta MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| F16 form | legacy | 1221 | 311 | 8.55 | 875 | 2959 | 2588 |
| F16 form | vision_attn | 3012 | 353 | 9.15 | 928 | 2960 | 2611 |
| F16 form | full | 3009 | 801 | 9.15 | 1376 | 2958 | 2611 |
| Q8 LM-head form | legacy | 1258 | 379 | 8.09 | 925 | 1741 | 1628 |
| Q8 LM-head form | full* | 6282 | 3174 | 38.6 | 5385 | 1740 | 1652 |
| Q8-head form | legacy | 1440 | 331 | 7.64 | 859 | 1499 | 1505 |
| Q8-head form | vision_attn | 3017 | 374 | 6.47 | 824 | 1499 | 1530 |
| Q8-head form | full | 3112 | 806 | 6.63 | 1279 | 1499 | 1530 |
| Compact form | full | 3104 | 820 | 6.78 | 1288 | 1475 | 1505 |
| Q8 LM-head table (256-token cap) | legacy | 561 | 148 | 7.08 | 2436 | 1733 | 1504 |
| Q8 LM-head table (256-token cap) | full | 1408 | 872 | 9.21 | 3756 | 1731 | 1516 |
| Q8-head table (256-token cap) | legacy | 595 | 127 | 6.19 | 2085 | 1491 | 1381 |
| Q8-head table (256-token cap) | full | 1345 | 382 | 6.19 | 2409 | 1490 | 1394 |
| Compact table (256-token cap) | full | 1332 | 390 | 6.22 | 2351 | 1465 | 1369 |

`*` The single `simple_form` LM-head `full` probe timing was an anomalous slow
run (vision 6.3 s vs ~3 s elsewhere; fresh-comparison generation bench in the
same session recorded prefill 820 ms, decode 8.4 ms/token, generate 1389 ms).
Its memory sample and the `simple_table` probe were normal.

On Vulkan, strict `full` for quantized weights adds only ~12–25 MiB peak GPU
memory over legacy (F16 LM head adds ~120 MiB weights over the Q8-head policy);
vision is ~2× slower at F32 because projector/vision shaders use the F32 family.
This differs from CUDA, where `full` dequantize-to-F32 cuBLAS costs ~4× decode
time and ~0.5–0.57 GB extra GPU memory for the Q8-head policy, while the F16 LM
head cuts ~424 MiB of full-path temporary.

## CPU policy check

Hosted Kaggle CPU (4 threads), source `a950c716c`, erf arm, same bounded fresh
pages. Strict `full` quantized stages and final logits match CUDA and Vulkan.

- F32 control: both `legacy` and `full` decoded exactly on both pages and
  cleared strict `cos_min < 0.999`; final-logit max absolute error 0.0006 /
  0.0002, worst hidden max absolute error 0.026 / 0.022.
- `internvl2_q8_lmhead_v1` (source `18eebf36e`): `full` final-logit cosine min
  0.999686/0.999714 and decoded both pages exactly, matching CUDA and Vulkan.
  `legacy` decoded `simple_form` exactly and changed `simple_table` token 67
  (CER 0.0272).
- `internvl2_q8_v1`: `full` final-logit cosine min 0.999661/0.999700, flipped
  `simple_form` token 34 (CER 0.2934) and decoded `simple_table` exactly.
  `legacy` also flipped `simple_form` token 34 and changed `simple_table`
  token 67 (CER 0.0272). An earlier `q8_f32src` run without the policy metadata
  key (source `77d3c0c68`) produced identical tensor types and the same
  `full` logits/stages.
- `internvl2_compact_v1`: `full` final-logit cosine min 0.999149/0.998906 and
  decoded both pages exactly, matching CUDA and Vulkan. `legacy` decoded
  `simple_form` exactly and stopped early on `simple_table` (first diff 6, CER
  0.9049).
- Generate-only CPU probes: F32 `simple_form` took ~22–24 s generate, ~16–17 s
  prefill, ~108–110 ms/token decode, ~7.2 GiB host RSS. Selected Q8 LM-head
  `simple_form` took 25.8 s legacy vs 65.3 s full generate, 22.1 s vs 59.3 s
  prefill, 64.7 vs 106.5 ms/token decode, ~2.7 GiB RSS; `simple_table` took
  28.8 vs 47.3 s generate, 16.5 vs 23.3 s prefill and 46.3 vs 92.3 ms/token
  decode. The earlier Q8-head policy took 25.3/69.1 s generate on `simple_form`
  and 19.1/49.2 s on `simple_table` at ~2.5 GiB RSS; compact `simple_form` took
  25.7 s legacy vs 76.2 s full generate (46.7 vs 209.8 ms/token on that run;
  CPU share varies), and compact `simple_table` full took 74.5 s for the
  256-token cap. Vision encoding dominates the smaller page.

## Six-page decoded panel

Hosted Kaggle Tesla T4 CLI OCR (`--ocr --ocr-max-tokens 4096`, 4 threads),
source `229e506d5`, erf + strict `full` on the earlier `internvl2_q8_v1` and
`internvl2_compact_v1` artifacts (hashes `687b9a4d85a5` / `e213b79bb730`, all
runs rc 0), plus a follow-up panel on the selected `internvl2_q8_lmhead_v1`
policy artifact (`369f03983dbc`, 1,420,293,824 B, source `f5f610795`). Scoring is the earlier panel's
Unicode NFC + whitespace collapse against the pinned page ground truth; the
upstream and old-Q4_K columns reuse the recovered reference files from the
previous six-page comparison (not a fresh upstream rerun, so that audit's
tile-cap caveat still applies to the reference column).

| Page | Q8 LM-head CER | Q8-head CER | Compact CER | Recovered upstream CER | Old Q4_K CER |
|---|---:|---:|---:|---:|---:|
| `de_prose.png` | 0.1171 | 0.1184 | 0.1134 | 0.1085 | 0.4217 |
| `en_prose.png` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `real_de-antiqua-kafka-schloss-211.jpg` | 0.2140 | 0.2070 | 0.1632 | 0.2140 | 0.2684 |
| `real_de-degraded-freiligrath-46.jpg` | 0.2722 | 0.2701 | 0.2619 | 0.3381 | 0.7443 |
| `real_en-form-economic-journal-67.jpg` | 0.0620 | 0.0620 | 0.0794 | 0.0620 | 0.5689 |
| `table.png` | 0.0219 | 0.0219 | 0.0219 | 0.0219 | 0.3939 |
| **Mean** | **0.1145** | **0.1132** | **0.1066** | **0.1241** | **0.3995** |

The selected LM-head Q8 policy matches the recovered upstream normalized text
exactly on `en_prose.png`, the English form and `table.png`; Q8-head matches the
same three, compact matches `en_prose.png` and `table.png`. Compact is lowest
overall mean (lower on the three German pages); the LM-head Q8's two-page gain
is strict decoded parity on `simple_form`. The LM-head pages decoded in 7.3–17.7 s
on the T4 (Q8-head 8.0–20.5 s, compact 8.5–21.4 s). These are quality-panel
numbers for opt-in source-side artifacts, not a publication or default-promotion
decision.

## Resources and limits

- Vulkan generate-only probes on F16/F32 precision scopes: F16 `legacy` used
  about 2.6 GB GPU delta and ~9 decode ms/token; `full` raised prefill from
  ~0.34 s to ~0.85 s, host RSS to ~3.0 GB and GPU delta to ~2.6 GB, with decode
  ~9.2 ms/token on `simple_form`. F32 conversion uses ~3.9–4.3 GB host RSS and
  ~3.8–3.9 GB GPU delta. On the quantized policies, Vulkan `full` raised GPU
  delta by only ~25 MiB over `legacy` (1.53 vs 1.50 GiB on `simple_form`, 1.39
  vs 1.38 GiB on `simple_table`) while prefill rose ~0.4–0.5 s; see the Vulkan
  policy check table above.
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

Receipts: [CUDA policies](../tests/results/vlm-runtime-internvl2-quant-policies-cuda-20261218.json),
[CUDA LM-head Q8](../tests/results/vlm-runtime-internvl2-q8-lmhead-cuda-20261218.json),
[CUDA generate resources](../tests/results/vlm-runtime-internvl2-quant-generate-resources-cuda-20261218.json),
[CUDA LM-head generate resources](../tests/results/vlm-runtime-internvl2-q8-lmhead-generate-resources-cuda-20261218.json),
[CPU policies](../tests/results/vlm-runtime-internvl2-quant-policies-cpu-20261218.json),
[CPU LM-head Q8](../tests/results/vlm-runtime-internvl2-q8-lmhead-cpu-20261218.json),
[CPU policy generate resources](../tests/results/vlm-runtime-internvl2-quant-generate-resources-cpu-20261218.json),
[CPU LM-head generate resources](../tests/results/vlm-runtime-internvl2-q8-lmhead-generate-resources-cpu-20261218.json),
[CPU Q8 F32-source](../tests/results/vlm-runtime-internvl2-q8-f32src-cpu-20261218.json),
[CPU Q8 F32-source resources](../tests/results/vlm-runtime-internvl2-q8-f32src-generate-resources-cpu-20261218.json),
[CPU panel score](../tests/results/vlm-runtime-internvl2-quant-panel-score-cuda-20261218.json),
[CPU panel metadata](../tests/results/vlm-runtime-internvl2-quant-panel-cuda-20261218.json),
[Q8 LM-head panel score](../tests/results/vlm-runtime-internvl2-q8-lmhead-panel-score-cuda-20261218.json),
[Q8 LM-head panel metadata](../tests/results/vlm-runtime-internvl2-q8-lmhead-panel-cuda-20261218.json),
[Vulkan policies](../tests/results/vlm-runtime-internvl2-quant-policies-vulkan-20261218.json),
[Vulkan LM-head Q8](../tests/results/vlm-runtime-internvl2-q8-lmhead-vulkan-20261218.json),
[Vulkan policy generate resources](../tests/results/vlm-runtime-internvl2-quant-generate-resources-vulkan-20261218.json),
[Vulkan LM-head generate resources](../tests/results/vlm-runtime-internvl2-q8-lmhead-generate-resources-vulkan-20261218.json),
[Q4_K imatrix negative](../tests/results/vlm-runtime-internvl2-q4k-imatrix-cuda-20261219.json),
[Q4_K imatrix calibration](../tests/results/vlm-runtime-internvl2-q4k-imatrix-calibration-20261219.json),
[Vulkan precision modes](../tests/results/vlm-runtime-internvl2-precision-modes-vulkan-20261218.json),
[Vulkan precision generate resources](../tests/results/vlm-runtime-internvl2-generate-resources-vulkan-20261218.json).
