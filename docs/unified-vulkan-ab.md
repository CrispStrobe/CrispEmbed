# Unified ggml Vulkan A/B — 19 December 2026

Physical Tesla T4 Vulkan A/B of `CrispStrobe/ggml`
`feat/unified-crispstrobe-ops` at `e2ce8d48ffee6238a5e6f60628f6ccc64c19596a`
against each repository's baseline. Colab GPU runtimes used the NVIDIA EGL/GLX
Vulkan ICD (`VK_DRIVER_FILES`/`VK_ICD_FILENAMES`) with driver `580.82.07`; both
sessions reported `ggml_vulkan` device 0 as a discrete Tesla T4 (`KHR_coopmat`).
All runs were diagnostic only: no model bytes, aliases, defaults or application
pins were changed.

## Source and API compatibility

- **CrispEmbed**: source `6759193f3343ad3073d9a237cf9c16f97fb55b33`, baseline
  ggml `sync/upstream-v0.17` `772cf744d2d27b18c7ccdf19a7efbf57938636ce`, candidate
  ggml `e2ce8d48` (which also contains the eight CrispEmbed ggml commits).
  The candidate compiled `ggml-vulkan` cleanly. Because `e2ce8d48` is on the newer
  crispstrobe-ops upstream line, the A/B build needed a test-only API port for the
  removed/renamed interfaces: `ggml_mul_mat_set_prec` and
  `ggml_flash_attn_ext_set_prec` → `ggml_prec_set_acc`, `ggml_add1` → `ggml_add`,
  and `GGML_PREC_DEFAULT` → `GGML_PREC_UNDEFINED` (all value 0). The baseline
  build was unmodified. The migration branch `feat/ggml-unified-e2ce8d48-20261219`
  now carries that port permanently and pins `.gitmodules`/the ggml gitlink to
  `crispstrobe-ops` at `e2ce8d48`.
- **CrispASR**: source `b07606245b99abe52c0866e03e99760e4df1413e` (`origin/main`),
  baseline ggml `b2c04a757044b418009c9ec7b36485429f0b714e` (its pinned commit),
  candidate ggml `e2ce8d48`. CrispASR `origin/main` uses `ggml_prec_set_acc` and
  `ggml_backend_tensor_copy_n`; `772cf744` predates those APIs, so it cannot be
  used as the unmodified CrispASR baseline. `e2ce8d48` is the direct descendant of
  `b2c04a75` plus the CrispEmbed changes.

## CrispEmbed results

Receipt: `tests/results/vlm-runtime-unified-vulkan-ab-crispembed-20261219.json`.

### OXR-1.0 (physical Vulkan)

Artifacts (SHA-256 verified): `oxr-1.0-f16.gguf` 4,440,553,984 B
(`eac8754f…`), `oxr-1.0-q8_0.gguf` 2,029,456,896 B (`f0a67a94…`),
`oxr-1.0-q4_k-head.gguf` 1,878,471,168 B (`037a31df…`).

| Model | Page | `772cf744` baseline | `e2ce8d48` candidate | Candidate inference |
|---|---|---|---|---:|
| F16 | formula | 1024 tokens, no EOS, garbage; formula CER 81.58 vs CUDA F16 reference text | 22 tokens, EOS, exact formula text, CER 0 | 1194.7 ms |
| F16 | german | 1024 tokens, no EOS, garbage (`鐘鐘...`) | 403 tokens, EOS, valid German | 18643.0 ms |
| Q8_0 | formula | 1024 tokens, no EOS, garbage; CER 84.83 | 22 tokens, EOS, exact formula text, CER 0 | 1486.3 ms |
| Q8_0 | german | 1024 tokens, no EOS, garbage | 404 tokens, EOS, valid German | 12765.2 ms |
| Q4_K-HEAD | formula | 1024 tokens, no EOS, garbage; CER 105.5 | 22 tokens, EOS, exact formula text, CER 0 | 1396.7 ms |
| Q4_K-HEAD | german | 1024 tokens, no EOS, garbage | 404 tokens, EOS, valid German | 12325.8 ms |

Observed-prefill cross-arm stage cosines (baseline vs candidate, `formula`):
`llm.logits` was −0.0054 (F16), −0.1461 (Q8_0) and −0.1414 (Q4_K-HEAD) with
`llm.norm` ≈ 0.009–0.031; the candidate's formula vision stages matched the
baseline exactly. The candidate's formula text also matches the previously
recorded CUDA T4 F16 reference; German differs from the truncated CUDA report
reference and is reported as a valid decoded page rather than a new exact-parity
claim.

### Unlimited-OCR-2

Artifacts: `unlimited-ocr-2-q4_k-mix.gguf` 2,295,035,584 B (`b71f158d…`) and
`unlimited-ocr-2-q8_0-sh16.gguf` 3,633,432,192 B (`db317f10…`), evaluated on the
frozen `paragraphs` and `table` pages (1,024-token cap, 4 threads). The two ggml
arms produced identical token IDs and decoded text per precision and page:

- **Q8_0-sh16**: `paragraphs` exact against the frozen reference IDs and text;
  `table` has the same box-coordinate divergence as before (first differing token
  7; body text equal after stripping box coordinates, CER 0.0062).
- **Q4_K_MIX**: `paragraphs` first differs at token 30, `table` at token 10; body
  text equals the frozen reference on both (body CER/CER = 0); raw box-coordinate
  CER 0.0068/0.0021.
- Forced-prefill logits cross-arm (`e2ce8d48` vs `772cf744`): min cosine
  0.993832 (Q4_K_MIX) and 0.994121 (Q8_0-sh16), mean 0.999899/0.999884, max
  absolute difference 1.587/1.811 over 147 positions.
- Model-graph timings (`e2ce8d48`, prefill/decode): Q4_K_MIX 8189.0/16540.8 ms
  (`paragraphs`), 765.1/5653.0 ms (`table`); Q8_0-sh16 3668.7/10118.4 ms and
  909.1/6184.7 ms. Baseline timings were within ~4% slower prefill for paragraphs
  (8492.3/15567.1 ms Q4_K_MIX; 4151.0/10308.6 ms Q8_0-sh16).

## CrispASR results

Receipt: `tests/results/vlm-runtime-unified-vulkan-ab-crispasr-20261219.json`
(source `b07606245`, models SHA-256 verified, 4 threads, Vulkan device 0).

| Model | Case | Baseline `b2c04a75` | Candidate `e2ce8d48` | Cross-arm result |
|---|---|---|---|---|
| mini-bs-roformer Q8_0 | separation, `samples/jfk.wav` | rc 1: `nonfinite separated waveform` (GPU peak ~1049 MiB) | rc 0; 4 stereo stems written, 970,200 samples @44.1 kHz (GPU peak ~997 MiB, 7.7 s) | baseline fails; candidate completes |
| mini-bs-roformer Q4_K | separation, `samples/jfk.wav` | rc 1: `nonfinite separated waveform` (GPU peak ~1036 MiB) | rc 0; 4 stereo stems written (GPU peak ~982 MiB, 4.3 s) | baseline fails; candidate completes |
| voice-isolator Q8_0 | separation, `samples/jfk.wav` | rc 0; 2 stems @48 kHz (139.1 s, GPU peak ~340 MiB) | rc 0; 2 stems @48 kHz (132.5 s, GPU peak ~340 MiB) | voice cosine 0.9999983, background 0.9999987; max abs ≤0.00214 |
| voice-isolator F16 | separation, `samples/jfk.wav` | rc 0; 2 stems @48 kHz (136.8 s, GPU peak ~332 MiB) | rc 0; 2 stems @48 kHz (131.8 s, GPU peak ~326 MiB) | voice cosine 0.9999978, background 0.9999980; max abs ≤0.00269 |
| cohere_v2 Nano Q8_0 | `samples/jfk.wav`, default | rc 0, exact transcript (2.38 s) | rc 0, exact transcript (1.86 s) | text identical: “And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.” |
| cohere_v2 Nano Q8_0 | + `CRISPASR_COHERE_V2_MATMUL_F32=1` | rc 0, exact transcript (0.93 s) | rc 0, exact transcript (0.89 s) | text identical |

## Limits

- CrispASR has no unmodified baseline at `772cf744`; its A/B uses its actual
  API-compatible pin `b2c04a75`. This is not a comparison against the old
  `sync/upstream-v0.17` lineage.
- CrispEmbed sampled RSS/GPU memory and full run resource metadata were not
  persisted before the 90-minute Colab session expired; decoded output, IDs,
  timings, stage dumps and logits are retained in the receipt. GPU peak values
  for CrispASR are 0.25 s `nvidia-smi` samples and include baseline context.
- CrispASR audio uses `samples/jfk.wav` (11 s speech) for separation and ASR
  smoke coverage, not a music/ASR quality corpus.
- No published model files, aliases, defaults, recipes or app pins changed.

## ggml v1.0 main migration follow-up — 19 December 2026

Main integration follow-up on the `crispstrobe-ops` ggml v1.0 gitlink (`78f79429`,
descendant of `e2ce8d48`). Two migration-only regressions were fixed:

- `src/migan.cpp` observer-retention negative control: ggml v1.0's `ggml_set_output`
  now propagates `GGML_TENSOR_FLAG_OUTPUT` through `view_src`, so the old
  `ggml_set_output(view)` negative no longer reproduced view-owner reuse. The control
  now sets the view flag directly to preserve the pre-v1.0 negative; `graph.mark` still
  propagates to every owner. `test-migan-diff` and `test-migan512-diff`
  `--observer-retention` both return `passed:true` (commit `73e05c91d`).
- `src/pp_doclayout_v4.cpp`: replaced the removed `ggml_mul_mat_set_prec` call with
  `ggml_prec_set_acc(y, GGML_PREC_F32)` (commit `1b3c985d5`).

Local Linux validation from a fresh Release portable build (`GGML_NATIVE=OFF`,
`CRISPEMBED_NATIVE=OFF`, `GGML_CUDA=OFF`, `GGML_VULKAN=OFF`, `GGML_METAL=OFF`):
`crispembed-cli` full library build completed; `test-sched-alloc-failure` passed
18 checks; `test-inpaint` passed 73 checks with 0 failures; `test-migan-diff` and
`test-migan512-diff` passed `--contracts`, `--gate-controls` and `--observer-retention`
(`MIGAN_RETENTION`/`MIGAN512_RETENTION` `passed:true`); local Python controls
`tests/test_migan512_contract.py` (7 tests) and `tests/test_inpaint_gguf_publish.py`
(7 tests) passed.

Hosted CI at old main `cc4d5472d`: Lint, OCR quality contract, Quantizer precision overrides,
Qwen3.5 decoded audit controls, OvisOCR2 audits, Model-free controls and Secret scan passed;
the `LFM2 precise arithmetic fixture` job failed compiling `src/pp_doclayout_v4.cpp:85`
(`ggml_mul_mat_set_prec` not declared), which `1b3c985d5` fixes (the MI-GAN retention issue is
covered by `73e05c91d`).

Hosted CI on integration main `448fd9753`: push run passed Lint, Secret scan, the `LFM2
precise arithmetic fixture` (confirming the PP-DocLayoutV4 port), Quantizer precision
overrides, Qwen3.5 decoded audit controls, Model-free controls, OCR export artifacts, Rust
crates, both WASM builds and WASM demo deploy. Full manual `workflow_dispatch` run
`50536687039` (selector forced full CI) passed the `contracts` jobs on `ubuntu-24.04`,
`windows-2022` and `macos-15`, including production CLI build and native Inpainting/MI-GAN
contracts/`--observer-retention`; its result aggregator was queued at the snapshot. Full
manual Build run `50536689863` passed `Static guards`; platform build jobs were still
queued/in progress at the snapshot. No hosted failure remained on `448fd9753`. No runtime
behavior, defaults, artifacts, aliases or app pins changed.
