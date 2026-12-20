# OXR-1.0 mixed-precision follow-up (19 December 2026)

Status: research and evaluation. Nothing in this lane changes a published artifact, alias, default,
app pin or Hugging Face upload. The published `oxr-1.0-q8_0` and `oxr-1.0-q4_k-head` files remain
experimental and 4/5 token-exact on the frozen five-case panel.

## Question

The 8 November CPU build at `012f1e11` moved the German one-token divergence of both quantized files
from token 55 to 209 with the default-off `CRISPEMBED_OXR_DECODE_F32_ACT=1` (widening quantized
weights to F32 in-graph, removing activation quantization; [old A/B](../tests/results/oxr/kaggle-cpu-act-ab/report.json)).
That gate costs 3-4x decode time. This lane tested whether a static mixed-precision recipe can
protect the sensitive tensors cheaply instead, and whether an exact 5/5 recipe exists below the
published F16 size (4,234.8 MiB).

## Protocol and exact sources

- Base main `6759193f3343ad3073d9a237cf9c16f97fb55b33`; GGML submodule
  `772cf744d2d27b18c7ccdf19a7efbf57938636ce`.
- Round 1 kernel/quantizer source `93c38e58227d3e10c9d6c0888531fc090b942193`;
  round 2 source `8b391e3fa9a92186b0bbd296858c9a7f80aa496a`.
- Portable CPU build (`GGML_NATIVE=OFF`, `CRISPEMBED_NATIVE=OFF`, CPU 4 threads) in the hosted
  Kaggle CPU kernel `tools/kaggle/oxr-mixed-quality`; `test-oxr-run` with the frozen request
  contract and original reference IDs from `tests/results/oxr/hosted-parity.json`.
- Recipes were quantized from the pinned published F16 GGUF
  (`f1e262e276349aa2647a85da6fc6326dd6aaf271/oxr-1.0-f16.gguf`, SHA-256
  `eac8754f4886ba4197416083d49089a3d86c8644f0e5650f44fcf69059d81a57`). Its LLM/vision matrices
  are F16 and its large tables are F32; the LLM/vision payloads are copied byte-for-byte and the
  large tables are quantized from their F32 storage.
- Explicit `--tensor-type` overrides now apply after the OXR large-tensor policy, so a mixed recipe
  can protect `llm.lm_head.weight` or layer matrices while keeping the policy type on the other
  large tables (`tools/quantize.cpp`, `tests/test_quantize_tensor_overrides.py`).
- Raw reports: [round 1](../tests/results/oxr/mixed-quality-round1-93c38e58.json),
  [round 2](../tests/results/oxr/mixed-quality-round2-8b391e3f.json); curated summary:
  [mixed-quality-20261219.json](../tests/results/oxr/mixed-quality-20261219.json).

## Round 1 — German, Q8_0 and Q4_K-head-sized recipes

Controls reproduced the published German token IDs exactly from the F16-GGUF-derived quantization:
`q8_from_f16_control` equals `pub_q8_0` (397 tokens, first divergence 55, F16 token 13 vs 220) and
`q4khead_from_f16_control` equals `pub_q4_k_head` (399 tokens, first divergence 98, F16 100322 vs
13977). On this current portable source the Q4_K-head baseline diverges at 98 rather than the old
`012f1e11` report's 55; the old receipt stays unchanged.

| Recipe | MiB | German first divergence | German tokens | `llm.logits` cos vs F16 | Notes |
|---|---:|---:|---:|---:|---|
| published F16 | 4234.8 | none (exact) | 401 | reference | 5/5 exact |
| published Q8_0 | 1935.4* | 55 | 397 | 0.999624 | 4/5 exact overall |
| `q8_lmhead_f16` | 2074.5 | 55 | 397 | 0.999693 | LM head F16 did not move Q8_0 token 55 |
| `q8_lmhead_embed_f16` | 2213.6 | 55 | 402 | 0.999657 | + embed F16 still token 55 |
| `q8_lmhead_last4_f16` | 2130.8 | 55 | 397 | 0.999780 | LM head + layers 24-27 F16 still token 55 |
| published Q4_K-head | 1791.4* | 98 | 399 | 0.999564 | 4/5 exact overall |
| `q4khead_lmhead_f16` | 1930.6 | 209 | 404 | 0.999634 | moved 98 -> 209, matching old F32-activation target |

\*Quantizer output size; published file bytes are 2,029,456,896 (Q8_0) and 1,878,471,168 (Q4_K-head).

Round 1 rejected the hypothesis that protecting the LM head or the last four layers makes the
~1.9-2.1 GiB recipes exact.

## Round 2 — German, higher-precision layer protection

`f16layers_*` recipes keep every LLM decoder matrix F16 (via the `--tensor-type` override), test
both visual-head types and LM-head precision. All recipes except the finalist were screened on
German only; the finalist ran all five frozen cases.

| Recipe | MiB | German first divergence | Notes |
|---|---:|---:|---|
| `q4khead_lmhead_last4_f16` | 1986.8 | 55 | last 4 layers F16 not enough |
| `q4khead_lmhead_last8_f16` | 2043.1 | 209 | last 8 layers F16 not enough |
| `f16layers_q4khead_lmhead_f16` | 2324.3 | 55 | all LLM layers F16, Q4_K visual head |
| `f16layers_q4khead_f32lmhead` | 2621.1 | 55 | LM head F32; Q4_K visual head still diverges |
| `f16layers_q4khead_lmhead_embed_f16` | 2463.4 | 55 | embed F16; Q4_K visual head still diverges |
| **`f16layers_q8head_lmhead_f16`** | **2468.3** | **none (exact)** | **5/5 token/text/EOS exact** |

The last three Q4_K-head results isolate the remaining German failure: with F16 LLM layers, the
Q4_K visual head alone still flips token 55; replacing it with Q8_0 removes the flip. Q4_K visual
head remains a real limitation, not just an activation-quantization artifact.

## Round 3 — layer-subset and visual-head screen (negative)

Hosted portable-CPU kernel `tools/kaggle/oxr-mixed-quality` at source `54af5a0ff`
([raw report](../tests/results/oxr/mixed-quality-round3-54af5a0ff.json)) screened eight partial
F16-layer groups under the exact Q8 visual-head/LM-head-F16 recipe, plus Q6_K, Q5_K and IQ4_NL
visual heads with all 28 LLM layers F16. The F16 control reproduced the 401-token original German
stream exactly; no candidate was exact (`finalists=[]`), so the other four cases were not run for
candidates. `llm.logits` cosine/max-abs against F16 are prefill-stage comparisons.

| Recipe | MiB | German first div. | Tokens | `llm.logits` cos | max abs | Notes |
|---|---:|---:|---:|---:|---:|---|
| `q8hl_layers0_7_f16` | 2187.0 | 55 | 381 | 0.999675 | 0.2294 | partial layers F16 |
| `q8hl_layers8_15_f16` | 2187.0 | 35 | 394 | 0.999705 | 0.2303 | partial layers F16 |
| `q8hl_layers16_23_f16` | 2187.0 | 55 | 379 | 0.999782 | 0.1767 | partial layers F16 |
| `q8hl_layers0_13_f16` | 2271.4 | 55 | 396 | 0.999733 | 0.2085 | partial layers F16 |
| `q8hl_layers14_27_f16` | 2271.4 | 55 | 379 | 0.999916 | 0.1341 | partial layers F16 |
| `q8hl_layers20_27_f16` | 2187.0 | 55 | 397 | 0.999851 | 0.1916 | partial layers F16 |
| `q8hl_layers16_27_f16` | 2243.3 | 55 | 379 | 0.999902 | 0.1457 | partial layers F16 |
| `q8hl_layers12_27_f16` | 2299.5 | 55 | 379 | 0.999919 | 0.1256 | partial layers F16 |
| `f16layers_q6head_lmhead_f16` | 2398.5 | 55 | 401 | 0.999970 | 0.0785 | all layers F16, Q6_K visual head |
| `f16layers_q5head_lmhead_f16` | 2360.3 | 55 | 401 | 0.999976 | 0.0731 | all layers F16, Q5_K visual head |
| `f16layers_iq4nlhead_lmhead_f16` | 2324.3 | 214 | 403 | 0.999943 | 0.0899 | all layers F16, IQ4_NL visual head |

No partial F16 layer subset or lower-precision visual head reproduced the all-28-layers-F16 plus
Q8_0 visual-head exactness. The 2,468.3 MiB `f16layers_q8head_lmhead_f16` candidate remains the
smallest exact OXR recipe in this screen; the Q4_K/Q6_K/Q5_K/Q8_0 visual-head sensitivity is
recorded above. This is a negative screening result, not a complete combinatorial search over all
layer subsets.

## Exact 5/5 candidate (unpublished)

Recipe: base `q8_0`, `CRISPEMBED_QUANTIZE_OXR_LARGE=q8_0`, `CRISPEMBED_QUANTIZE_OXR_VISION=f16`,
`--tensor-type 'llm.model.layers.*.*_proj.weight=f16'`,
`--tensor-type llm.lm_head.weight=f16`, quantized from the pinned F16 GGUF.

- Bytes: 2,588,192,256 (2,468.3 MiB, 58.3% of F16); SHA-256
  `f87eccfae509461028ae51fd80d1c8bf0276b2b597cff2f14f980b48173486b7`.
- Stored precision: all 28 LLM decoder layers F16, lm_head F16, vision matrices F16, embed_tokens
  Q8_0, vte Q8_0, visual vocabulary head Q8_0; norms/biases F32.
- All five cases (`german`, `formula`, `japanese`, `table`, `receipt`): 5/5 token IDs, text and EOS
  exact against the frozen original reference IDs; `german` 401 tokens, `table` 261, `receipt`
  202, `japanese` 38, `formula` 22.
- Prefill stages vs native F16: min cosine 0.9999389 (`table` `llm.logits`; `llm.norm` min
  0.9999749, `visual.embeddings` min 0.9999889, `vision.merge` exact 1.0). Worst logits max
  absolute 0.0966 (`table`); `llm.norm` max absolute reaches 0.9582 (`german`, outlier channels).

## Direct F32-source repeat (19 December 2026)

Hosted kernel `tools/kaggle/oxr-f32source` at source `97f07dd78` (portable CPU, 4 threads)
authenticated and converted the pinned `SoMarkAI/OXR-1.0` checkpoint
(`c708407f9d2b4df658f2543d9132b62bb7221df4`, `model.safetensors` SHA-256
`795bb2f1faac579f58829913f2c606202531a96c1203e19ef7a70b103fb7ea51`) to F32 with
`models/convert-oxr-to-gguf.py`: 6,143,498,752 bytes, SHA-256
`bc4d4e1916196f313ad0e063ef77032c31c7c401af01de90ccf52e4e9e4d6273`. Quantizing the exact
`f16layers_q8head_lmhead_f16` recipe from both the published F16 GGUF and this F32 conversion
produced 2,588,192,256-byte files whose 752 tensor payloads are byte-identical (tensor-data
manifest SHA-256 `e0422173a5715397dcd01fe5a921edc3003b11bd055180fb7d885da4e4f24119`); the
whole-file SHA-256 differs (`f87eccfa…6b7` from F16 vs `aeec9184…4225` from F32) because source
metadata differs. The F32-derived file replayed all five frozen cases: token IDs, text and EOS
are exact on 5/5; prefill stages vs native F16 have minimum cosine 0.999939 (`table llm.logits`;
`llm.norm` min 0.9999748, `visual.embeddings` min 0.9999889, `vision.merge` exact 1.0), worst
logits max absolute 0.0968 (`table`) and `llm.norm` max absolute 0.9584 (`german`). Raw
[report](../tests/results/oxr/f32-source-97f07dd7.json) and
[F32 conversion receipt](../tests/results/oxr/f32-conversion-20261219.json).

Limits and next steps:

- The F32-source repeat confirms identical tensor payloads and 5/5 decoded exactness, but final-logit
  cosine against the original F32 reference was not separately scored; stage cosines are against
  the native F16 run and token/text/EOS equality is against the frozen original IDs.
- It is an exact, smaller-than-F16 fallback, not a Q8_0-layer or Q4_K-sized recipe. No Q8_0-layer
  or Q4_K-head recipe below 2.47 GiB achieved exactness in this screen.
- Round 3 tested eight partial F16-layer groups and Q6_K/Q5_K/IQ4_NL visual heads; all were
  non-exact, so the all-28-F16-layer + Q8_0 visual-head recipe remains the exact candidate.
- Next: full precision-acceptance scoring, CUDA/Metal parity and latency; a targeted minimal-layer
  search only if a cheaper exact recipe is required. No publication, alias, default or app change
  is implied.

## Final-logit qualification of the exact candidate (19 December 2026)

Source commit `47f63890b59445651ed88d7f18f219538f64c942`; hosted kernels
`tools/kaggle/oxr-final-logits` on portable CPU (Kaggle CPU, 4 vCPU, 31.4 GiB RAM, 4
threads) and CUDA (Tesla T4 compute 7.5, 15,360 MiB, driver 580.178.04, 4 threads,
`GGML_NATIVE=OFF`, `CRISPEMBED_NATIVE=OFF`). The pinned original Python OXR-1.0 model
(`SoMarkAI/OXR-1.0` revision `c708407f9d2b4df658f2543d9132b62bb7221df4`, F32 CPU, SDPA,
packages from `tools/oxr-reference-requirements.txt`) captured the raw final `lm_head`
logits through a forward hook at every generated position (the same last-position tensor
as the stage protocol) after verifying prompt IDs, grid, frozen output IDs and text against
`hosted-parity.json`. The F32-derived exact candidate (`f16layers_q8head_lmhead_f16`,
2,588,192,256 B, SHA-256 `aeec9184494722fc5f81ef97b4cd15d53e6de33c23b5436d8b24ca5da6844225`)
was rebuilt from the authenticated checkpoint in the same kernel, and its raw `llm.logits`
rows were dumped at every cached step with the test-only observer.

Every generated position (924 total: 401 German, 22 formula, 38 Japanese, 261 table, 202
receipt; 151,936 logits per position; 561,555,456 bytes per side) was compared against the
original F32 logits before repetition filtering (`--repetition-penalty 1.0` in all frozen
requests). Full per-position metric arrays and original/native raw-logits SHA-256 hashes
are retained in the [CPU report](../tests/results/oxr/final-logits-cpu-47f63890.json) and
[CUDA report](../tests/results/oxr/final-logits-cuda-47f63890.json); raw rows remain in
hosted scratch.

| Device | Worst case | Min final-logit cosine | Mean case minima | Mean over positions | Top-1/argmax | Max abs | Max chosen-token abs | Decoded IDs/text | Warm median ms (g/f/j/t/r) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| CPU | `receipt` | 0.999875070 | 0.999933678 | 0.999995117 | 924/924 | 0.128211 | 0.073997 | exact 5/5 | 95524 / 13936 / 14069 / 28617 / 32752 |
| CUDA T4 | `receipt` | 0.999866602 | 0.999936841 | 0.999995964 | 924/924 | 0.127387 | 0.067749 | exact 5/5 | 8671 / 749 / 935 / 3798 / 3442 |

The CPU worst case is `receipt` (0.999875070); CUDA worst is `receipt` (0.999866602); both
halves clear the Q8_0 final-logit bar (0.97) by a wide margin, agree on top-1 at every
position, terminate at EOS without hitting the token cap, and reproduce the frozen IDs and
text 5/5. CUDA peak GPU memory sampled by `nvidia-smi` during the timing runs was
4,461-4,837 MiB; child peak RSS was 2.69-2.82 GiB (CPU native peak RSS 4.8-5.1 GiB; original
reference process 9.1 GiB). Native unobserved timings are separate clean runs; the original
F32 Python CPU reference times were 120.4/12.2/13.8/46.3/44.0 s, so the CUDA T4 warm medians
are 0.084-0.100x those CPU reference times on this host (latency differs from a same-precision
Python GPU comparison). Build/tool and model hashes, package versions, resources and
per-position metrics are in the two reports.

Limits: the five frozen reference cases only (no held-out real scans/documents), and the
CUDA run's original reference was still the pinned F32 CPU Python model in the same kernel;
Metal parity was not measured (no Apple hardware available). The exact candidate remains
unpublished and no alias, default, recipe or app pin changed.


## Publication status (19 December 2026)

Decision: keep `f16layers_q8head_lmhead_f16` as an unpublished, opt-in recipe.
No Hub upload, alias, default, recipe or app-pin change; publication is
deferred pending owner authorization plus held-out real-scan and Metal
evidence. The OXR licence acknowledgement gate is unchanged.
