# Document-VLM gap closure — 20 December 2026

Status: **active**. This lane closes the backend, runtime-parity, intermediate-stage,
quantization-loss and performance-evidence gaps left by the 20 December panel and
matched-upstream audit. It does not change a default, alias, published artifact,
quantizer policy or app pin without a separate owner decision.

## Acceptance gates

The following gates are applied to the six frozen panel pages unless a row says
otherwise. They are reported as honest failures where the upstream model itself
misses them.

| Gate | Definition | Notes |
|---|---|---|
| **Upstream quality** | `CER_native - CER_upstream <= 0.02` absolute per page and on the mean | The upstream reference must use the documented runtime (vLLM/Transformers), dtype, processor/prompt and decoding policy. A model that fails upstream too is reported separately as a model/document limit, not a port pass. |
| **Quantization loss** | `CER_quant - CER_F16 <= 0.05` absolute and `<= 5%` relative where the F16 CER is measurable; every step is also checked with `crispembed-diff` | A larger loss triggers an intermediate-stage attribution before any recipe is accepted; false/incorrect quantizers must be rejected, not waived. |
| **Stage parity** | Every captured intermediate step has cosine `>= 0.97`; stricter historical budgets (`0.99999` cosine / `0.002` max abs where applicable) remain recorded | All original and native intermediate dumps must be regenerated from the pinned original blueprint and saved with hashes; raw large dumps stay in hosted artifacts while compact manifests/receipts live in Git. |
| **Backend parity** | CPU, CUDA, Vulkan and Metal (when hardware is available) run the same page set; output/token parity is reported per backend and device | CPU-only engines are recorded as such; a parity pass is not inferred from a single GPU run. |
| **Performance** | Cold and warm seconds/page (plus ms/token or tok/s where emitted), peak RSS/VRAM, model/precision, backend and exact source commit | Real-time factor and RTX measurements are recorded only when actually measured; no synthetic or cross-device timing extrapolation. |

## Progress log

### LightOnOCR-2 input-contract closure (before model stage diff)

A source/receipt/tokenizer audit against the pinned upstream Transformers
README arm (`lightonai/LightOnOCR-2-1B@be7c4131`) found two independent input
differences in the legacy native path, recorded per page in
[`lightonocr2-input-contract.json`](../tests/results/vlm-gap-closure-20261220/lightonocr2-input-contract.json):

- The legacy native prompt is `<|im_start|>user\n[image]OCR this document.<|im_end|>\n<|im_start|>assistant\n`
  (3 prefix + 9 suffix tokens), while the pinned processor chat template for
  the README image-only conversation produces
  `<|im_start|>system<|im_end|>\n<|im_start|>user\n[image]<|im_end|>\n<|im_start|>assistant\n`
  (7 prefix + 5 suffix tokens). Prompt IDs therefore differ on all six pages
  even when the image geometry matches.
- Legacy resize uses bilinear interpolation, caps upscaling at 1.0 and forces
  both patch counts even. Upstream uses floor-downscale, ceil-to-14 with
  torchvision uint8 antialiased bicubic and no forced even grid. Geometry
  differs on form/kafka (`1540x1008` vs `1540x994`, +55 image tokens) and
  degraded (`1372x980` vs `1358x966`, 6860 vs 6693 patches, +83 tokens).

The default behavior is unchanged. An opt-in experiment
`CRISPEMBED_LIGHTONOCR2_HF_PARITY=1` switches the prompt to the pinned
template, the resize to the shared torchvision bicubic/Pixtral geometry and
the vision RMSNorm epsilon to upstream `1e-5`. The real-transformers hook
reference (`tools/dump_lightonocr2_reference.py`), non-profile3 observer trace
(`tests/lightonocr3_trace.cpp`, `lightonocr3-trace`) and compact comparator
(`tools/compare_lightonocr2.py`) are prepared; hosted comparison receipts are
recorded as they complete.

### LightOnOCR-2 degraded-page hooked stage diff and parity gate result

Hosted Colab T4 run (`2af900e16`; real Transformers bfloat16/sdpa greedy reference
from hooks, native observer F16/Q4_K CPU) on the degraded panel page:

| arm | CER | vs upstream greedy 3.51% | first failed stage | IDs exact | text exact |
|---|---:|---:|---|---|---|
| upstream Transformers greedy | 3.51% | — | — | — | — |
| reference hook dump (control) | 3.51% | 0.00 pp | — | — | — |
| native F16 legacy default | 16.29% | +12.78 pp | `prompt_ids` (shapes differ) | no | no |
| native F16 `CRISPEMBED_LIGHTONOCR2_HF_PARITY=1` | 4.33% | +0.82 pp (passes <=2 pp) | `llm_final_norm` | no (160 vs 149 tok) | no |
| native Q4_K HF parity | 5.77% | +2.26 pp | `vis_layer_23` | no (162 vs 149 tok) | no |

The opt-in parity gate closes the native degraded-quality gap (16.29% → 4.33%,
within 0.82 pp of upstream greedy / 1.03 pp of upstream seed0; upstream itself
still misses 3%). Stage parity is not yet closed: input stages now match
(`prompt_ids` exact; pixel cosine 0.9999978; patch cosine 0.9999942), all 24
vision blocks and 28 decoder layers pass 0.97, but massive activation outliers
(vision layer 23 values ~1e5) leave `llm_final_norm` at 0.9177 and
`logits_step0` at 0.9520, and greedy IDs diverge at token 1. The historical
strict 0.99999/0.002 budget also remains unmet. Q4_K adds a 1.44 pp absolute
CER loss but a 33.26% relative loss (>5%) and fails stage parity at
`vis_layer_23` (0.9537), `proj_norm` (0.9456), `proj_out` (0.9200), and
`llm_final_norm` (0.8642): reject Q4_K for this gate; do not change published
bytes or defaults.

Compact receipts are in
[`stages/lightonocr2/degraded/`](../tests/results/vlm-gap-closure-20261220/stages/lightonocr2/degraded/receipt.json);
raw reference arrays and F16 parity native dumps are retained in the private
Kaggle dataset `${KAGGLE_ACCOUNT}/crispembed-vlm-gap-lightonocr2-raw-20261220`
(`raw-reference-f16parity.tar.gz`, 1,509,057,205 bytes, SHA-256
`eab7f57bb59954bc02e495fa2c1e092b2845032e74e9f75f2ceae6ffb874c371`) with
per-file hashes in `raw-manifests.json`.

### Vulkan Tesla T4 four-model panel

Colab Tesla T4 Vulkan (`e02834d67`; NVIDIA EGL ICD 580.82.07; portable
`-DGGML_VULKAN=ON` build 1,028.7 s; panel 377.5 s; cap 1024; cold CLI per page)
completed all 24 runs with rc 0 and **identical per-page CER to the CPU
baseline** ([summary](../tests/results/vlm-gap-closure-20261220/panel/vulkan-t4/summary.json),
[result](../tests/results/vlm-gap-closure-20261220/panel/vulkan-t4/result.json)):

| model | mean CER | max CER | Vulkan mean cold s/page | CPU mean s/page | speedup |
|---|---:|---:|---:|---:|---:|
| GLM-OCR Q8_0 | 1.85% | 6.39% | 8.31 | 126.4 | 15.2x |
| PaddleOCR-VL 1.8 F16 | 0.82% | 2.27% | 8.91 | 121.6 | 13.6x |
| OvisOCR2 F16 | 18.28% | 72.50% | 11.64 | 116.8 | 10.0x |
| LightOnOCR-2 Q4_K | 7.34% | 28.01% | 14.11 | 177.7 | 12.6x |

Cold seconds include model load; warm in-process timing and per-process peak
memory were not captured in this run. CUDA-T4 validation of the same panel is
queued/running separately; Metal-M1 and RTX-A1000 remain deferred to local
hardware.

### CUDA Tesla T4 four-model panel

Kaggle Tesla T4 CUDA (`e02834d67`; CUDA 13.0, `sm_75`, build 1,942.1 s;
cap 1024; cold CLI per page) completed all 24 runs with rc 0
([summary](../tests/results/vlm-gap-closure-20261220/panel/cuda-t4/summary.json),
[result](../tests/results/vlm-gap-closure-20261220/panel/cuda-t4/result.json)):

| model | mean CER | max CER | CUDA mean cold s/page | Vulkan mean cold s/page |
|---|---:|---:|---:|---:|
| GLM-OCR Q8_0 | 1.85% | 6.39% | 6.98 | 8.31 |
| PaddleOCR-VL 1.8 F16 | 0.83% | 2.27% | 6.85 | 8.91 |
| OvisOCR2 F16 | 18.28% | 72.50% | 9.31 | 11.64 |
| LightOnOCR-2 Q4_K | 7.34% | 28.01% | 8.41 | 14.11 |

CUDA and Vulkan text SHA-256 match on every page for GLM-OCR, OvisOCR2 and
LightOnOCR-2; PaddleOCR-VL matches on five pages and differs slightly on
Kafka (CUDA CER 0.79% vs Vulkan/CPU 0.70%, both far below the quality gate).
The first CUDA kernel failed after its 90-minute build timeout because CMake
compiled non-T4 architectures; the completed v2 pins `sm_75`. Cold seconds
include model load; warm in-process timing and per-process peak memory were
not captured. Metal-M1 and RTX-A1000 remain deferred to local hardware.

### Qwen3-VL-2B fine-stage gate

Kaggle CPU kernel (`a628f0cc8`; `tools/ci-heavy/qwen3vl_stage_diff.py --fine-stages`,
F16 GGUF vs Transformers fp32 hooks, 398 captured stages per image) completed
([receipt](../tests/results/vlm-gap-closure-20261220/stages/qwen3vl/fine/receipt.json)):

- **fox control**: all 398 stages have cosine >= 0.97 (minimum 0.987336 at
  `vis_layer_22.mlp`), mRoPE 0/428 mismatches, exact decoded text. The stricter
  historical budget still fails on 92 stages (e.g. `vis_layer_18` and
  `vis_layer_22.mlp`), so this is not a strict closure.
- **alpha_omega_1000x420**: the input patch difference is already `max_abs
  0.117647` (worst patch 1157), and 277/398 stages are below 0.97 (minimum
  0.076348 at `llm_layer_23.ffn`), although decoded `ALPHA\nOMEGA` is exact and
  mRoPE is 0/428. The pre-stage resize mismatch explains this arm; the panel's
  real form/table/German/Kafka gap still needs matched-input stage attribution.

### Panel manifest closure

[`tools/vlm_gap_closure/manifest.json`](../tools/vlm_gap_closure/manifest.json)
now has 25 entries, all public entries Hub-verified at their exact revision
(size + SHA-256), including the available F16/Q8/Q4 variants. The unpublished
`internvl2-1b-q8_lmhead-policy` recipe is marked local-only with its policy
name/hash and requires an explicit `--artifact id=/path` override in
`panel_runner.py` (no placeholder path is fetched from `/kaggle/tmp`).

## Required evidence layout

All committed compact evidence lives under
[`tests/results/vlm-gap-closure-20261220/`](../tests/results/vlm-gap-closure-20261220/README.md).
Raw Python/GGUF/NumPy intermediates are retained in the hosted workflow/Kaggle/Colab
artifacts and referenced by SHA-256; the repo keeps the manifest, hashes, selected
metrics and stage summaries. Tools live under `tools/vlm_gap_closure/` and
`tools/ci-heavy/`; code fixes and opt-in gates live in `src/`.

## Current evidence matrix (starting point)

| Model | Quality now | CPU | CUDA | Vulkan | Metal | Intermediate-stage gap | Quant gap |
|---|---|---|---|---|---|---|---|
| PaddleOCR-VL 1.8 F16 | Good—panel 0.82% mean / 2.27% max; promotion-ready on CPU panel | ✓ full panel, warm/cold timings | — model GPU run missing | — | — | Original HF stage GGUF tool exists (`tools/paddleocr_vl_validate.py`, fixtures at `tests/results/paddleocr-vl/1.8/`); not yet full six-page all-stage parity receipt | Q8/Q4 not qualified; quantizer loss unmeasured on six-page panel |
| GLM-OCR Q8_0 | Clean pages/tables only; form/degraded fail | ✓ full panel | ◐ bounded receipt; no six-page GPU panel | — | ✗ vision drift (wrong) | `tools/dump_glm_ocr_reference.py` is a manual numpy dumper; no frozen real-HF all-stage receipt | Q4_K unqualified; loss vs F16 unmeasured consistently |
| MiniCPM-OCR F16/Q8_0 | Clean prose/form/table only; degraded fails | ✓ full panel | — CPU-only runtime (`minicpm_ocr.cpp` hardcodes CPU) | — | — | `tools/minicpm-ocr/reference.py` + `native-parity.json` have prefill arrays for 5 cases; layer/output parity has 12 rows below 0.97 due reported pixel/metric aliasing and needs clean reassessment; no full six-page/multi-stage HF-hook receipt | Q8 needs `CRISPEMBED_QWEN35_QUANT=1`; Q4_K policies exist but quant-loss gate and GPU evidence missing |
| MinerU2.5-Pro-2604 F16 | Text strong (native full-doc 0.85%/2.68%), structural/layout gold missing | ✓ | ◐ 8-case parity; no six-page GPU panel | — | ✓ M1 8/8 token-exact | Fine-stage 424-stage formula case done; other 7 cases still 64-stage only; raw fine arrays not retained locally; CUDA/Metal same-stage receipts only partial | Q4_K/Q8 recipes exist and Q4_K below bar; quant loss vs F16 needs explicit six-page CER+stage gate |
| OvisOCR2 F16 | Narrow ≤1024-patch CPU crop profile; full-page native fit fails; upstream matched full-grid fails degraded | ✓ profile + panel | ◐ 3-doc opt-in GPU; no six-page GPU panel | — (only buffer note) | — | 943 original fields in model audit; per-layer decoder FFN and vision internals only sampled blocks 5/11; full-page/large-input stage coverage incomplete | Q8/Q4 rejected; loss/stage audit exists for prior attempts |
| LightOnOCR-2 Q4_K/F16 | Clean/table/form@4096 strong; degraded fails upstream and worse native | ✓ | ◐ bounded receipt; no six-page GPU panel | ◐ RTX A1000 5 pages; no six-page T4 Vulkan panel | ◐ exact decoded but slower | **No real all-stage HF-hook/native trace**; legacy dumper is partial vision-only and warns; test-only observer only accepts profile3 | Q4_K/F16 panel loss measured (3.14% vs form/F16 etc.); degraded gap requires stage attribution |
| Qwen3-VL-2B Q4_K/Q8_0/F16 | Not general-OCR ready; real gap vs matched upstream on form/table/German/Kafka; degraded matches upstream and upstream fails | ✓ | ◐ old 1-page KV A/B; no six-page GPU panel | ◐ attempted; CPU fallback for unsupported weights | — | Hosted `--fine-stages` workflow dispatched (run `50628763290`): 340 extra stages + `llm_logits_last`; receipt pending | Q4_K vs F16 panel loss and quantizer recipe audit need same-panel/stage evidence |
| InternVL2-1B Q8_0/Q4_K | Not general; Q8 11.3–11.5% vs upstream 12.41%; only clean EN/table | ✓ | ✓ six-page panel + strict modes | ✓ tested; unqualified general | ◐ same-engine H2OVL smoke only | Fresh compare has 217/109 stages but coarse layer-only; no sub-layer attention/FFN/norm; no KV stages | Q8 policies measured; Q4_K rejected; quant-loss audit vs F16 needs clean gate receipt |
| Unlimited-OCR-2 F16/Q8_0 | Not document default; CORD receipts fail in original | ✓ | ◐ F16 trial; named Q8 policy CPU/Vulkan only | ✓ named-policy validation | ◐ old single run only | Vision dumper and 58 paired stages exist but **no original intermediate gold**; decoder/MoE sub-stage coverage partial | Q8 named policy selected, Q4_K below bar; quant-loss vs F16 on same panel needs explicit gate receipt |

## Execution phases

1. **Inventory and storage contract** (this commit): define gates, evidence paths,
   compact manifest, missing-backend and missing-stage queue.
2. **Stage/intermediate closure first** for the known quality gaps: Qwen3-VL hosted
   fine-stage diff; LightOnOCR-2 real-HF hooked reference plus non-profile3 native
   observer; six-page Paddle/GLM/MiniCPM/Unlimited/MinerU/Ovis/InternVL reference
   dumps with hashes and per-step parity.
3. **Backend closure**: add opt-in GPU execution where missing (MiniCPM standard
   ggml GPU path; GLM Metal precision fix; Qwen Vulkan fallback/parity; Paddle GPU
   qualification) and measure CPU/CUDA/Vulkan on hosted T4; schedule Metal M1 and
   RTX A1000 local runs separately.
4. **Quantization screening**: run the same panel and stage checks for Q4/Q8 vs F16;
   reject any >5% loss or failing stage without changing published artifacts.
5. **Performance closure**: cold/warm seconds/page, memory, token throughput for
   every model/precision/backend; record actual RTX measurements only when the
   local Windows notebook is available.
## Remaining queue after this pass

- LightOnOCR-2: opt-in HF parity gate closes degraded quality delta but not the
  strict stage gate (`llm_final_norm` 0.9177, `logits_step0` 0.9520); need
  higher-precision/reference outlier attribution, parity-arm six-page and GPU
  matrix, and owner decision before any default/profile change. Q4_K parity is
  rejected by relative CER loss and stage failures.
- Qwen3-VL: fox fine stages pass the 0.97 gate but 92 strict failures remain;
  alpha/omega's pre-stage resize mismatch causes 277/290 <0.97 stages. Matched
  input attribution for the real panel failures (form/table/German/Kafka) is
  still required.
- Full six-page CUDA/Vulkan/Metal panel and stage coverage for the other five
  models (MiniCPM, MinerU, InternVL2, Unlimited-OCR-2, plus GLM/MiniCPM GPU/CPU
  stage arms), quant-loss panels for Q8/Q4 variants, warm in-process timings and
  peak RSS/VRAM capture, MiniCPM standard-op GPU graph, GLM Metal precision fix,
  Qwen Vulkan unsupported-weight fallback, and PaddleOCR-VL all-stage six-page
  parity remain open. Metal-M1 and RTX-A1000 measurements require local
  hardware and are deferred.
