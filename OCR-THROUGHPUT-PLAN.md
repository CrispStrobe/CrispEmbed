# Corpus OCR throughput programme (2026-12-19)

This is the active scoped programme for **sustained, quality-equivalent OCR** in
CrispEmbed and [CrispSorter](https://github.com/CrispStrobe/CrispSorter). It
extends the existing compact OCR quality gates in PLAN.md, the document evaluation
contract, and the server concurrency and GPU performance work; do not treat it as
a new model-promotion policy. Individual deliverables are open unless an
immutable source-bound test receipt closes the stated gate.

## Frozen external reference and acceptance

- [Public corpus/run card](https://huggingface.co/datasets/davanstrien/britannica-1st-3rd-ocr-1771-1797),
  [recipe](https://huggingface.co/datasets/uv-scripts/ocr/blob/main/paddleocr-vl-1.8-saturate.py),
  [saturate](https://github.com/davanstrien/saturate), model
  [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8),
  recognizer revision `ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f`.
- 18,544 public-domain historical pages, four RTX PRO 6000 GPUs, ~31 min,
  3.31–3.35 layout+recognition compute pages/s/GPU, 2.49–2.53 all-in pages/s/GPU;
  reported $5.68 all-in (~$0.31/1k). 327,048 OCR regions, 33,613,446 generated
  tokens (~6k tokens/s/GPU at compute rate), 199 truncated regions across 168
  pages despite no recorded page errors. Generated OCR is **not** gold.
- The reference uses PP-DocLayoutV4 + persistent recognition server, 8 layout
  pages/batch, 64-page staging waves (two in flight), adaptive crop requests
  bounded at 128, 2400px longest edge, 8192 context, 16,384 batched tokens,
  2048 output tokens/crop, temperature 0, repetition penalty 1.05. Pin actual
  recipe commit, container digest, model revisions and data/split manifests;
  record different settings as different arms. Test the original plain-greedy
  native fidelity arm separately from exact recipe settings.
- Target 3.33 compute and 2.50 all-in **complete pages/s/GPU** on the same
  physical hardware; record truncations explicitly, as well as comparable
  reference timing and corpus composition. Neither crop rate nor an OCR-only
  text extraction rate is full-page parser throughput. Compare matched
  structured output and resolution; do not claim a match from empty, truncated,
  omitted or degraded output. No target is measured CrispEmbed performance.
- Use fixed 100, 1,000, full 18,544 page panels with stable page IDs, input
  SHA-256, page geometry and class labels; representative independently
  transcribed subset, OmniDocBench/Real5 and separate language/form/table
  panels. Preserve original long-s and normalized search text separately.
  Existing <=3% per-held-out-page CER quality gate applies before promotion;
  also gate completeness, region recall, reading order, table structure,
  formula output, historical symbols and confidence provenance. Record raw
  scores, failures, coverage and first differing stages. Never train/tune on
  held-out test pages or reclassify failures as valid output.

## Implementation and definitions of done

| ID | Scope / dependencies | Definition of done |
|---|---|---|
| CE-TH01 (P0) | PaddleOCR-VL profile fidelity; upstream-1.5 greedy default, explicit override and legacy profiles preserved; qualify F16 then Q8/Q4 independently | Hermetic defaults tests and frozen paired long-page/receipt/Fraktur/JP and table cases with exact IDs/EOS or declared quality gate; record graph and backend evidence; no global generation changes or unsupported precision promotion |
| CE-TH02 (P0) | Persistent throughput harness, fixed/adaptive client and pinned saturate interoperability over existing opt-in one-image OpenAI endpoint | Both serial warm and startup-inclusive measured runs; manifest/results/phase timings, success/truncation/quality, p50/95, token rates, backend and model hashes; compare fixed 1/2/4/8/16/32/64/128 bounded concurrency with adaptive and saturate against same inputs; no claim that concurrent HTTP equals true GPU batching; resume/error tests and mock endpoint smoke CI |
| CE-TH03 (P1) | PP-DocLayoutV4 native port: pinned licensed weights, exact HGNetV2/AIFI/RT-DETR graph and V4 quadrilateral/head/reading order | Converter validates every required tensor and source hash; upstream stage captures match native per-stage; quadrilateral/crop coordinates/labels/order, reading-direction and table/formula roles, optional geometry, tested multi-column historical/modern pages; full parser with native recognizer and typed block output. No silent fallback to earlier layout architecture; missing stage reported as unsupported |
| CE-TH04 (P1) | Opt-in persistent graph shape buckets, reusable compute/KV allocations, GPU argmax/logsumexp and confidence; per-engine profiling first | Paired serial reference vs accelerated path output/token/stop/confidence correctness, same-time peak memory/allocations/host transfers; repeated context and OOM fallback tests; warm multi-page timing on CUDA, Metal, Vulkan, CPU, no unconditional retention on low-memory devices |
| CE-TH05 (P1) | Split immutable model weights from per-request prompt/image/KV/position/stop/result state; expose owned outcomes via additive C ABI and Rust/Dart wrappers; preserve scalar ABI | Single-device resident worker with 1/2/4 independent request contexts; thread-safety, lifetime/error/cancellation and order tests; no shared mutable pointer return; bounded request admission, no GPU context proliferation by default |
| CE-TH06 (P1) | True dynamic sequence batch scheduler (depends TH04/05), batched vision/prefill, variable output lengths, KV slot reuse, pixel/token budgets; fair interactive vs bulk policy | More than one independent request in a shared model graph step proven by instrumentation; exact greedy same-input results vs scalar path and no cross-request state leaks; early finish, cancelled/failed slot reuse, OOM, empty/malformed input and mixed resolutions; report utilization and throughput at multiple loads |
| CE-TH07 (P1) | Adaptive concurrency/scheduling telemetry, per-host/backend/model profile | Bounded in-flight pages/pixels/tokens and RAM/VRAM; explicit limit, downshift and recovery with hysteresis; deterministic simulation and real load curves; learn from valid completed work, not 429s; profile identity includes model/backend/build/device/quality setting; diagnostics and override; never send local scans externally implicitly |
| CE-TH08 (P2) | Multi-GPU workers, stable shards and crash-safe journal, native batch API/runtime interoperability | Each device owns its model/context; disjoint stable IDs with exactly-once logical output after restart (physical retries permitted); bounded queue and shard merge; 1/2/4-device scale/imbalance/error measurements; no global engine lock around independent devices |
| CE-TH09 (P2) | Reproducible CUDA container and explicit HF Jobs recipe, comparable direct native and official reference runs | Pin base image digest/deps, code and weights by hash; record startup/staging/pull/model time; non-secret explicit mount or public dataset; small dry/mock CI, separate opt-in real GPU job with timeout, page cap, cost estimate, no automatic paid runs or public document upload; audit actual image redistribution and SBOM |
| CE-TH10 (P2) | Quality-constrained automated performance tuning | Fixed search budget, deterministic candidate configurations; reject changed source/manifest/page set/quality settings, missing reference, failed/truncated output or any per-class/per-page gate violation; tune on training/development split, freeze selection then independent holdout; persist all trials including failures, median repeated timing and memory/cost; never auto-promote a production profile from a one-off speed score |
| CE-TH11 (P3) | Equivalent Metal/Vulkan/CPU paths (not CUDA-only desktop default) | Same correctness contract and separate hardware-specific profiles/benchmarks; memory-bound Mac 16GB and mainstream GPU controls; fallback explicit and not counted as accelerated performance; new app releases pinned only after vendor runtime/ABI qualification |

## Integration rules

Preserve local, offline, Python-free deployment, optional benchmark-only Python
dependencies and existing safe OpenAI image restrictions. Allow explicit
self-hosted worker use; no paid/cloud run or scan upload by default. Keep
Apache-2.0/MIT/BSD/MPL eligibility for distributed code, exact weights and
transitive components; NVIDIA runtime/toolkit terms separately audited. Do not
copy nonpermissive code, fake backend evidence, or remove quality restrictions to
increase throughput. CI for pure/CPU tests is distinct from real hosted GPU
qualification. Coordinate consumer release pins via immutable qualified
CrispEmbed releases; do not point CrispSorter at arbitrary main.

## Evidence ledger

Initial review: native PaddleOCR-VL 1.8 F16 registered; layout V4 not ported;
per-request server OCR mutex and single-sequence decoder; PP-OCRv6 within-page
crop batching exists but is not full VLM page parsing. Existing benchmarks and
historical quality failures are retained. Update each TH row with PR/head, CI
run, artifact identity and measured quality/performance when available.

## 2026-12-19 implementation checkpoint

Source-prepared PRs below are distinct from main integration and model/backend
qualification. Exact-head general and dedicated hosted CI were queued/pending
during this session; keep the repository's merge gate and independent real-model
receipts. No paid GPU job, verified CUDA container build, throughput measurement
or default-model/release promotion follows from local synthetic controls.

| Work package | Source / local evidence | Remaining gate |
|---|---|---|
| CE-TH01 | [#312](https://github.com/CrispStrobe/CrispEmbed/pull/312) source fix: upstream-1.5 profile chooses greedy default, legacy/explicit overrides preserved; regression and real-model harness. Hermetic native checks and tooling tests pass. | Exact-head hosted native checks and full-model F16/Q8/Q4/release qualification; do not mark as shipped. |
| CE-TH04 | [#314](https://github.com/CrispStrobe/CrispEmbed/pull/314) stacked default-off Paddle graph reuse by 256-token bucket; graph-construction counters, paired optional CPU gate. C++ 26/26 and 8/8 tooling tests including preceding fix. | Actual model output/token/stop/quality and GPU timing/memory; other graph/KV/device reduction work still open. |
| CE-TH05 | [#318](https://github.com/CrispStrobe/CrispEmbed/pull/318) stacked draft owned Qwen2VL outcome (text/IDs/confidence/grid/stop status); 14/14 result tests, prior controls preserved. | Existing exclusive model ownership still required; immutable weights/per-request options/vision/KV isolation, C/Rust/Dart batch ABI/cancellation and real native tests not complete. |
| CE-TH02/07/09 benchmark | [#315](https://github.com/CrispStrobe/CrispEmbed/pull/315) persistent local server harness (fixed/adaptive/saturate), model/input hashes, GPU telemetry, source/crop/page distinctions, CUDA/HF recipe with guarded explicit paid submission. 7 controls pass incl. actual saturate==0.3.7 against local mock/Parquet, shell/fake-HF guards pass. | Real CUDA image build and resident model throughput, reference same-GPU run, exact native EOS provenance, backend qualification. |
| CE-TH03 postprocess | [#316](https://github.com/CrispStrobe/CrispEmbed/pull/316) native V4 geometry/classes/reading order; strict C++ and 150 synthetic comparisons against pinned upstream processor pass. | Full PP-DocLayoutV4 native forward graph, actual layout boxes and full-parser native output on real pages. |
| CE-TH03 source weights | [#320](https://github.com/CrispStrobe/CrispEmbed/pull/320) exact pinned header audit, 931 tensors incl. 42 I64 scalar BN counters; source-only lossless GGUF converter and 4 synthetic tests; opt-in hosted CPU archival verification. | Full checkpoint conversion/readback and runnable architecture mapping/forward graph; no production alias or claim that source archive already runs. |
| CE-TH07 native policy | [#319](https://github.com/CrispStrobe/CrispEmbed/pull/319): independent C++ thread-safe bounded page/pixel/token/byte admission and adaptive completion/backoff/cancellation/reservation lifecycle. 52/52 host controls, Linux/macOS dry CI. | Wire into real per-device scheduler only after TH05/06 isolation. No model execution claimed. |
| CE-TH08 (offline/test harness) | [#322](https://github.com/CrispStrobe/CrispEmbed/pull/322) stacked stable manifest sharding, strict reconciliation of IDs/digests/failed or missing results, measured wall-clock makespan and dry per-rank Job recipes; 7 offline controls incl. mock worker. | Real multi-device native workers, shared storage semantics, production durable scheduler, actual scale/quality/cost. |
| CE-TH02 completion provenance | [#321](https://github.com/CrispStrobe/CrispEmbed/pull/321): additive OpenAI response step-cap heuristic provenance, explicitly unverified EOS; 90/90 host controls. Benchmark #315 also records completion evidence. | Actual terminal state from native inference/owned ABI and strict same-page integration. |
| CE-TH10 | [#317](https://github.com/CrispStrobe/CrispEmbed/pull/317): bounded local-only candidate sweep and quality-constrained profile selector, fail closed for native heuristic finish reasons. 15 local controls incl. actual harness integration (35 local mock requests). | Independent annotated development/holdout panels, verified EOS, actual GPU/cost/memory evidence, structured parser gate. No production settings modified. |

## Integrated native tests

[PR 324](https://github.com/CrispStrobe/CrispEmbed/pull/324) integrates
the earlier work from #312, #314, #316, #318 and #320. Both runtime paths
require explicit opt-in. See the [reproduction guide](docs/paddle-document.md).

- **CE-TH03**. The runtime GGUF retains all 889 F32 tensors. Comparing the
  full CPU graph to the pinned Transformers implementation on two public
  fixtures gave [37 passing comparisons per page](tests/results/pp-doclayout-v4/README.md)
  and all 12 regions in the same class and reading order. Coordinate error
  was below 0.0005 original pixels. The optional page correction
  [matched 178 reference crops](tests/results/paddle-rectify/README.md)
  byte for byte. The two corrected pages retained the caption and grid.
  A separate +5° page lost its caption in both detectors at threshold 0.50.
  Independent Paddle deployment parity remains open.
- **CE-TH05/06**. The [batch API](src/paddle_batch.h) admits copied requests
  to a single driver. Compatible images share vision and prefill. Active
  sequences share a decoder graph with independent cache writes, attention,
  positions, output and terminal state. Generated GGUF controls exercise
  16 simultaneous lanes with 32 layers and F16/F32 KV. Tests cover a full
  queue, cancellation during a driver turn, slot reuse, owned results and
  Rust and Dart bindings. The policy currently admits FIFO.
- **Real F16 CPU execution**. The [results](tests/results/paddleocr-vl/1.8/continuous-cpu.json)
  compare scalar and batch text (17 IDs) and formula (23 IDs), with 16 shared
  decode turns and verified EOS. A one-token limit remains a distinct stop.
  The two-slot parser matched the one-slot control on 189 IDs and returned
  the correct caption, ordered roles and 6 × 5 grid. Cell text is unscored.
  On the [two-column page](tests/results/paddleocr-vl/1.8/two-column-cpu.json)
  all ten blocks reached EOS, with peak width four and 173 shared decode
  turns. Ordered WER was zero. Raw CER was 1.48% (44 line breaks became
  spaces). This capture preceded the queued-cancellation fix. The paired
  table and scalar comparisons ran again with that fix.
- **Open work**. Verify shared projections, attention and KV on each target GPU
  with `tools/check_paddle_document.sh build NEW_DIR --require-gpu`. Measure
  memory limits, fairness and valid throughput by load. Test annotated
  holdouts, failure recovery and precision changes. Keep scalar HTTP
  estimates excluded from EOS qualification. Keep application pins on
  qualified releases.

## Resident callers and completion evidence (19 December 2026)

Based on `1d2168d55fc0de74d557408b841e498f9956a32c`. This integrates the
harness from #315 and #322, selection from #317, budget policy from #319
and the scalar provenance field from #321. Page correction and phase
placement from #325 are exposed in resident document results.

- **CE-TH05/06/07**. The [HTTP driver](docs/paddle-server.md) has one resident
  decoder per server. Disconnects cancel the relevant request. [Admission](docs/ocr-throughput-admission.md)
  can defer queued requests until active pixel, input-byte and requested-token
  limits permit them. These limits are static. A
  caller-supplied memory reserve/recovery hysteresis hook from
  [PR 328](https://github.com/CrispStrobe/CrispEmbed/pull/328) and mixed-priority
  scheduling from PR 327 are integrated in the host-only controller and batch
  path with deterministic controls. The continuous batch also reads
  `CRISPEMBED_PADDLE_MEMORY_RESERVE_BYTES`, `..._RECOVER_BYTES` and optional
  `..._RECOVER_SAMPLES` under `CRISPEMBED_PADDLE_ADMISSION=1`, accepts caller
  samples through `crispembed_paddle_batch_observe_memory`, and reports
  `crispembed_paddle_batch_memory_v1`; [PR 329](https://github.com/CrispStrobe/CrispEmbed/pull/329)
  adds the batch wiring and synthetic controls cover reserve, hysteresis and
  recovery resume. The same batch queries the selected backend device through
  `crispembed_paddle_batch_device_memory` and feeds it to the policy with
  `crispembed_paddle_batch_sample_device_memory` (or automatically each step
  with `CRISPEMBED_PADDLE_MEMORY_SAMPLE_DEVICE=1`). The CPU backend reports
  total pages as free; see
  [memory feedback](docs/ocr-throughput-admission.md#caller-supplied-device-memory-feedback).
  GPU load curves, real-device memory/fairness measurements, automatic
  quality-gated scheduling and runtime qualification remain open.
  The [F16 CPU capture](tests/results/paddleocr-vl/1.8/http-cpu.json) matches
  57 IDs over three replies (17 text twice and 23 formula), including EOS at
  the caps. Vision and prefill each shared one group. There were 16 shared
  turns out of 22 with peak width three. No GPU operation was recorded. Local controls covered 53 policy
  checks, 108 server checks, disconnect, slot reuse, repetition and budget refusal.
- **CE-TH03/05**. The [C document API](src/paddle_document_api.h) keeps both
  models resident across pages, returns separately owned JSON and resets graph
  counters per page. The [CrispSorter worker](https://github.com/CrispStrobe/CrispSorter/blob/main/docs/ocr-paddle-worker.md)
  matched the same-build single-slot CPU control on the 189-token table fixture,
  including the grid, decoded strings and confidences. The older build differed
  by up to 0.000019 pixels on the raw quad. Its exact-geometry comparison
  rejected the warp parameters. No tolerance changed. Cell text remains unscored.
- **CE-TH02/08/09/10**. The [benchmark](tools/ocr-throughput/README.md)
  validates actual IDs and counter deltas. 39 controls passed with the pinned
  Saturate client. The generated CPU model returned the same visible text for
  24 capped responses and 24 verified completions. Only the latter qualified.
  Four local partitions tested reconciliation. No multi-GPU scaling, CUDA
  container qualification, paid job or corpus rate follows from these controls.

## Mixed-priority scheduling (19 December 2026)

[PR 327](https://github.com/CrispStrobe/CrispEmbed/pull/327) prepares
mixed-priority scheduling (not yet qualified on hosted CI or hardware). CE-TH06's
fair interactive-versus-bulk policy now has an additive native path:

- `crispembed_paddle_submit` keeps the default bulk FIFO class. The new
  `crispembed_paddle_submit_priority` accepts bulk (0) or interactive (1),
  rejects any other class, and shares the existing input and combined queue
  limits. `crispembed_paddle_batch_schedule_v1` reports separate queued and
  admitted counts, the configured interactive weight and contention admissions.
- When both classes wait, smooth weighted round-robin selects the class per
  admission (default 3 interactive admits per bulk admit; ties prefer
  interactive). `CRISPEMBED_PADDLE_INTERACTIVE_WEIGHT` overrides the weight in
  1–64 once at batch init and invalid values fail initialization. A class head
  blocked by an active budget keeps its turn; single-class waits remain FIFO.
  This orders admissions only: pixel/byte/token reservations, EOS provenance
  and quality gates are unchanged.
- The HTTP worker accepts an optional `"priority": "bulk"|"interactive"` field
  on `/ocr/model` and `/v1/chat/completions` (other shapes return 400) and
  exports the schedule snapshot in `/health`. Rust and Dart batch bindings
  expose the class and snapshot.

Local evidence on an Apple M1 CPU build: the generated-GGUF `test-paddle-sequence`
passed with new priority-order, equal-weight, validation and counter cases,
including the unchanged FIFO and reservation controls, and
`tests/test_server_paddle.py` passed the new priority/health/startup cases.
No real-device mixed-load latency/fairness curve, memory measurement, hosted
CI at the exact head, holdout quality panel or application pin change follows
from these local synthetic controls. Device memory feedback, quality-qualified
adaptive feedback in the runtime and representative throughput comparisons
remain open.
