# CrispMath and CrispEmbed: current state and executable lanes

For OCR, use the [22 December work lanes](../PLAN.md#ocr-work-lanes),
[shared protocol](ocr-agent-protocol.md) and [evidence archive](../HISTORY.md#ocr-evidence-through-22-december-2026).
Check the [claims](../PLAN.md#ocr-claims) before resuming an older task.

## Current entry — 3 December 2026

See the [actual-results and resumption handoff](validation/qualification-20261203/STATUS.md)
for current qualified scopes, exact PR integration states and hosted queue blockers.

This entry supersedes the older dated status sections below; their source-bound
results and negative gates remain historical evidence. Baseline main is
`bb0e7a7eb5d1315c9baa4941bd5e5a09415653b3`. Published
[v0.17.21](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.21)
uses tag source `e93b58b89dfcf1919097360812c3e40a42b5fe81` and lists16 assets.
A release listing is not independent consumer qualification.

- **PCS:** resolved by mixed-precision artifact selection inPR266, shipped in
  v0.17.20. Current `pcs` and q8_0 are strictly gated at67/67 across all four
  heads and6/6 decoded. The old q4_k-imatrix artifact retains its recorded,
  SHA-bound loss. [Root cause](pcs-quality-root-cause.md),
  [selection](../tests/results/pcs/mixed-q4-selection-20261120.json).
  The earlier "missing payload/unresolved PCS" handoffs are dated history.
- **PP-OCRv6:** corrected tiny horizontal strides and ordered Vulkan graphs
  shipped in v0.17.21. Recognition crops pass the recorded Windows hardware
  panel. The [bounded CPU qualification](validation/ppocrv6-qualification-20261203/README.md)
  now passes corrected tiny stage/actual graph references, exact line decoding
  and two production-default pages. Receipt CER0.022113/WER0.171429 and all
  decoded errors are retained. Production recognition confidence remains-1;
  diagnostic original CTC comparisons do not establish calibration. Independent
  Paddle-backbone and broader corpus/platform qualification remain separate.
- **Integrated default-off PP-OCR confidence:** [PR281](https://github.com/CrispStrobe/CrispEmbed/pull/281)
  adds default-off original CTC mean probability. Six native cases pass exact
  original/OFF/ON output/logit/decision neutrality and same-logit score comparison
  (max2.97601e-7, fixed1e-6 budget). Its original capture remains failed at a
  trailing harness image-load control. The authenticated
  [retained-binary continuation47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823)
  now passes its mandatory gate and all three remaining controls, without
  rebuild or six-case replay. PR281 passed65 exact-head states after settling
  and merged normally as `3296b68c72e3b61740fb3fce88f791d3a583568f` with the
  exact qualified source tree. The actual main push PCS/fullstop job passes;
  all62 original main states across14 push workflows are green after settling.
  [CI-only PR282](https://github.com/CrispStrobe/CrispEmbed/pull/282) merged as
  `d53e496d3bc6072fe583bb36ba7eb93a65de64aa`, adds main-push CTC unit coverage
  and freezes the same accepted gate inputs. Its new push passed all14 states
  across3 workflows with [actual immutable identities/counts](validation/qualification-20261203/pcs-main-d53-result.json):
  Q8/default heads67/67 and decoded6/6; fullstop reached and passed. The old direct
  Q8/fullstop downloads were not runtime-hash-authenticated. Released confidence
  behavior, production defaults and app pins are unchanged; calibration and
  broader tier/backend qualification remain separate.
  [Evidence and limits](validation/ppocrv6-confidence-20261203/README.md).
- **Consumers:** live CrispSorter main `169de567573d50ff4c2e1ad7cdbba57ce3a07dd6`
  already pins runtime0.17.21 in `scripts/crispembed-runtime-lock.json`.
  All16 released payload identities and strict PCS C API consumers now pass on
  Linux/macOS/Windows in [release qualification](validation/release-mobile-20261203/README.md).
  The actual app-module consumer also passes21/21 retained controls in
  [47006062939](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006062939).
  No app repin is needed. Complete app UI and physical-device behavior remain
  unqualified.
- **Completed integration:** PR235/236, PCS PR260/266 and release PR275 are
  merged. The old pending worksheet merge steps are archived in
  [closed checkpoints](closed-worksheet-checkpoints.md). Unlimited-OCR-2 fused
  decoding is default-on with an opt-out and recorded exact paired results.
- **Still gated:** OvisOCR2 GPU confidence/default and second-architecture
  qualification; broader LightOn quality; new GPU residency candidates;
  physical-device Arabic SDK execution and persistent SDK distribution;
  MoGe-3 native inference/reconstruction. Standalone Arabic packages pass full
  ABI3 and extracted-package consumers on iOS Simulator and Android emulator.
  MoGe-3's pinned third-party Apple depth graph passes the1,200-token profile
  with0/1/3 refinement steps; [native M1–M5](moge3.md) remain pending.
  Current source inspection must locate the actual remaining GPU fallback:
  the earlier "final norm" description is a hypothesis, not a confirmed node.

The [active qualification table](../PLAN.md#active-qualification-continuation--3-december-2026)
claims isolated PP-OCR, release/mobile and GPU source lanes plus roadmap/MoGe
coordination. All heavyweight execution is hosted. No release, model publication,
consumer repin or default promotion follows from source preparation. Actual source-bound results and the single GPU admission blocker are linked in
that table. Keep execution evidence separate from exact-head PR integration;
do not repeat consumed panels or completed captures to refresh a checkpoint.


## Native spaCy W7 completion — 18 November 2026

The [paired completion](validation/native-spacy-w7-20261118/completion-20261118/paired-completion.json)
records verified Linux package reproduction/installation and current Python/Dart
operational consumers. Independent audits authenticate the saved executions and
all 342 sealed Quds sources. Main `be20e497` is integrated in the W7 branch;
the accepted native/model bytes and consumed linguistic panels are preserved.
The [current continuation](validation/native-spacy-w7-20261118/CONTINUE.md)
supersedes the old pending/uncompiled handoff and provides read-only auditors.
The independently valid Linux PR237 is merged; immutable publication/readback,
real ARM64 Mac component and new finite grammar/quantization assessments now
have actual [source-bound results](validation/native-spacy-w7-20261118/owner-execution/results.json).
The current completion scope includes explicit hosted W7 qualification and
supersedes the dated no-Actions local-closure constraint. Signed ARM64 Runner/native-worker and normal startup pass at44279211190;
the isolated AVX2/F32 development candidate also passes its frozen gates,
remaining OFF and unpromoted. CrispCloud draftPR271 is the tested source
candidate. Quds139/153 integration, final app pin and Mac grammar remain open;
the provider stays OFF.
All quantized candidates are rejected; accepted F32 and both consumed grammar
panels remain unchanged. Do not repeat consumed native/W6/new-W7 held-out runs.

## Current portfolio checkpoint — 12 November 2026

This dated checkpoint supersedes conflicting status claims in the older sections
below. Recheck live PR heads and hosted jobs before dispatching work.

- **CrispEmbed:** [v0.17.19](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.19)
  is published from `c364feb974b91e14cbf328c6949f3df36e89ce81`. The 0.17.18
  integration included the formerly stacked LightOn4B research and retained
  negatives; the experimental paths remain gated and the observed table/held-out
  gaps do not establish general quality. PDF Craft work is included in the
  integrated release history. Refer to current PLAN and HISTORY rather than the
  earlier queued or draft snapshots below.
- **OvisOCR2:** the CPU graph decoder and threaded vision attention are defaults
  with opt-out gates. The GPU ggml path is default-off. The T4 receipt covers
  three decoded-exact documents; the CPU ggml path covers eleven decoded-exact
  cases. Confidence drift and independent second-architecture, Metal and Vulkan
  evidence remain open before any broader default decision. A second-architecture
  [admission attempt](https://github.com/CrispStrobe/CrispEmbed/pull/222) allocated
  no GPU and stopped before model work; it is not a quality result.
- **Desktop runtime tooling:** [PR 228](https://github.com/CrispStrobe/CrispEmbed/pull/228)
  merged as `548597d787e79a23488f595b58ff38b45cabf217` after 40
  source-sealed hosted fixture tests passed. Its explicit desktop candidate mode
  does not publish releases; actual desktop archive builds and consumer execution
  remain unqualified.
- **Ovis application path:** the [bounded comparison](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/crispsorter-ovis-comparison-20261112.json)
  returned blank Ovis output on seven admitted real pages. A
  [direct diagnostic](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/crispsorter-ovis-diagnostic-20261112.json)
  confirmed the native image patch limit rejected a real page before vision,
  while a small control decoded identically on CPU and GPU. The app treated the
  native error as an empty success. [Runtime PR 227](https://github.com/CrispStrobe/CrispEmbed/pull/227)
  merged as `2d2ab3275022e095f4a8f580e276bb2e3aa3f59c`: Linux CPU tests
  cover HTTP and production Python/Dart bindings, and an earlier native source
  passed strict T4 controls. A default-off Tesseract gutter candidate reached
  CER 0 on the tested two-column fixture after the historical reading order;
  single-column and blank controls were unchanged. This is not broad quality or
  Android qualification. No runtime release or consumer repin has been made.
- **CrispSorter:** main `02d372b0` pins CrispEmbed 0.17.19 and includes OCR
  document review, consolidated PDF editing and search/storage work. CPU consumer
  [PR 218](https://github.com/CrispStrobe/CrispEmbed/pull/218) merged after its
  retained 21/21 CPU consumer report was reviewed against the exact release/app
  pin ([receipt](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/releases/crispsorter-01719-consumer.json));
  this does not establish other platform parity.
  [Model manager PR 55](https://github.com/CrispStrobe/CrispSorter/pull/55) merged
  as `87cf0b447e7b94d1c464e8cb0ee5e1af6bb5d221`; its
  [focused follow-up 58](https://github.com/CrispStrobe/CrispSorter/pull/58)
  was incorporated, addressing build and installer-integrity failures. At the
  earlier source `8138f0b8`, hosted Linux [controls](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/crispsorter-model-manager-live-20261112.json)
  passed 29 model-manager and eight Paddle tests, plus a separate live install,
  resume and recognition test. A second [hosted Linux control](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/crispsorter-model-manager-head-20261112.json)
  passed the same 29 manager, eight Paddle and one live test at `b34c6f83`;
  the next PR commit changes Android smoke utilities and documentation only.
  [App typecheck](https://github.com/CrispStrobe/CrispSorter/actions/runs/43295346396)
  passed at `98331a43`; a later [typecheck](https://github.com/CrispStrobe/CrispSorter/actions/runs/43303387596)
  passed its app job at `a7fc4e75`. [Receipt contracts](https://github.com/CrispStrobe/CrispSorter/actions/runs/43305456011)
  passed 15 Linux and two Windows controls at `a63a9676`, with non-Unix receipt
  operations failing closed. An [Android gate check](https://github.com/CrispStrobe/CrispSorter/actions/runs/43298111978)
  passed 11 steps at dedicated app source `0dbb1e69` with immutable runtime
  `c364feb9`. Default whole-page CER was 0.502857; explicit experimental CC
  crops reached 0.022857 but omitted characters. Relevant OCR app files match
  merged main, while other app files and the test harness differ. The option
  remains default-off; full-page coverage and physical devices are unqualified.
  [PR 62](https://github.com/CrispStrobe/CrispSorter/pull/62) merged as
  `8a630606bd099cf75702b9ad210b0f43f2188fcd`. Bounded Ovis sizing remains
  opt-in and still needs actual app/runtime and representative decoded-quality
  qualification. Its security and release controls retain documented filesystem
  race, provider CAS, TLS integration and signed-device limits. The replacement
  [SMB fixture and app typecheck](https://github.com/CrispStrobe/CrispSorter/actions/runs/43320512232)
  subsequently passed after the fixture repair; this is not a live-provider or
  representative OCR-quality result.
  [Provider PR 52](https://github.com/CrispStrobe/CrispSorter/pull/52)
  merged after a targeted vendored-source conformance run. [Follow-up 56](https://github.com/CrispStrobe/CrispSorter/pull/56)
  merged as `7d6032bd15aded92bebb5c59b5f83f441d68ad64` using the reviewed
  upstream provider source. The earlier Windows application suite had two
  full-text repair I/O failures. A [narrow Windows reproduction](https://github.com/CrispStrobe/CrispSorter/actions/runs/43235808370)
  at `a113b4d1` independently reproduced the same access-denied error during
  Tantivy commit. Subsequent [paired stress controls](https://github.com/CrispStrobe/CrispSorter/actions/runs/43253065385)
  at `01b27b0e` completed 120 independent indexes per arm with no real-index
  failures. A separate [injected commit-denial test](https://github.com/CrispStrobe/CrispSorter/actions/runs/43262281694)
  at `03cc4004` exposed a recovery defect: after reopening, replay collided with
  a stale deletion file. [Recovery PR 61](https://github.com/CrispStrobe/CrispSorter/pull/61)
  merged as `b35ecb26caa121e8607225c086122402bf485d2c`; its
  [targeted Windows run](https://github.com/CrispStrobe/CrispSorter/actions/runs/43269603178)
  passed both tests in both control and tracing arms. The original denial's
  trigger remains unproven, and a mapped obsolete file can delay recovery.
- **CrispMath:** source `2b9d0982a3fd780deb2ffd67835da3ce658dce27` sets
  `1.2.1+28` and retains its immutable CrispEmbed 0.17.15 pin. The
  [10 November inspection](https://github.com/CrispStrobe/CrispMath/actions/runs/42870085016)
  recorded build 28 as valid and awaiting external beta review. The read-only
  [12 November verification](https://github.com/CrispStrobe/CrispMath/actions/runs/43232521219)
  confirms the same source and valid build, with beta review approved and an
  app-store-eligible audience type. It submitted nothing; it does not establish
  App Review submission or physical-device coverage.
- **Test hygiene:** the [release-source audit](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/plain-pytest-v01719-20261112.json)
  at `c364feb97` recorded 2,099 passes, 168 skips and seven source-guard failures;
  the shallow clone passed 2,032 with 242 skips. The first differences trace to
  release-version metadata. Explicit chained amendments preserve the original
  values and budgets; [focused controls](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/release-version-guard-controls-20261112.json)
  passed 54/54 on a full clone and 32 with 22 skips on a shallow clone at
  `8174d039`. A [whole-suite replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/plain-pytest-fixed-guards-20261112.json)
  at that source passed: pytest reported 2,124 passes and 233 skips in a full
  clone, and 2,050 passes and 307 skips in a shallow clone, with no failures.
  The receipt separately records JUnit testcase counts. This is model-free
  evidence, not runtime quality qualification.
  The [initial GitHub dispatch](https://github.com/CrispStrobe/CrispEmbed/actions/runs/43228796357)
  failed before collection because its checkout was shallow; its queued retry
  was cancelled in favor of the bounded remote CPU audit.
## Full-Q6 observed controls — 13 November 2026

[PR 234](https://github.com/CrispStrobe/CrispEmbed/pull/234) merged the separately
gated physical full-Q6 profile as `1d9a9f2cfc0bc7260142e92d1f4078caa321140c`.
The three previously observed cases matched upstream Q6 IDs, text and EOS. Against
the same BF16 outputs, table character/word edits improved from 348/97 to 0/0,
form from 189/46 to 154/31, and Arabic remained 0/0. Ten native and 13 Python
controls passed; independent review passed ten controller and three packer tests.
The gate remains default-off. Representative quality, numerical/operator parity,
source-vision parity and broader platforms are not qualified. No release or app
pin change follows. See the [observed results](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/lighton4b-full-q6-observed.md).

## Source-aligned fixed raw audit — 13 November 2026

The [independent artifact audit](lighton4b-source-aligned-fixed-audit.md) passes at candidate `f8bffd1217fa41a958047d88dafb782a4b1cd989`. All six receipt-first arms close; all three aligned ON outputs match their quantized source IDs/text, reach EOS and pass the unchanged provisional source floors. Receipt improves from 468 to 465 generated IDs and 25/19 to 24/18 character/word edits; book654 and inventory248 remain exact. All 581 current artifacts and 5,023 current/reused/baseline vocabulary rows were rehashed remotely, including the tested runtime, retained quantized model and metadata preflight executable.

Next bounded work is review of this frozen evidence and selection of a separately declared quality lane. Preserve the earlier receipt failure, capped book OFF and BF16 table/form regressions. The audit does not recompute the source component comparisons or reread the original observed-source responses; it reads only three original source first-score vectors, not full source decode row inventories. No quality qualification, default/release/app promotion or performance claim. Do not repeat completed model forwards for report-only checks.

## Prior physical RoPE fixed panel — 12 November 2026

The [independent fixed raw audit](lighton4b-physical-rope-fixed-audit.md) closes all six book-first arms at candidate `a8a22749ab0b757ae1f317b6fa5b84ffd148b939`: 578 current artifacts/4,812,973,943 bytes and all3,619 current,849 reused-observed and2,249 prior-baseline raw rows verified remotely. Book1536/noEOS→654/EOS and inventory248/EOS meet their unchanged provisional source floors; receipt465→468/EOS regresses and fails its floor. All ON arms complete; only2/3 floors pass. The initial artifact-only failure and all three missing-log/binary/intermediate-bootstrap limitations remain explicit. No quality/default/release/app promotion.

This prior receipt failure led to the source-aligned attribution and fixed audit above; its initial negatives and evidence limits remain preserved.


## Current cross-repository checkpoint — 12 November 2026

CrispEmbed [v0.17.19](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.19) is published at tag source `c364feb974b91e14cbf328c6949f3df36e89ce81`; the release lists 16 uploaded native/WASM assets. This is a release listing, not an independent asset readback or app-consumer qualification. CrispMath main `2b9d0982a3fd780deb2ffd67835da3ce658dce27` pins CrispEmbed 0.17.15 in `pubspec.lock`; its 1.2.1+28 commit is a TestFlight build, while the latest GitHub release remains 1.2.0. A newer vendor release does not update the app automatically. Recheck release and distribution status before acting.

The fixed [LightOn4B Q6 provisional replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/lighton4b-q6-heldout-provisional-results.md) at `52e1cfcec` passes two of three frozen case floors but the receipt misses upstream: 25 versus 24 character edits and 19 versus 18 word edits. The [planner-only replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/lighton4b-planner-heldout-provisional-results.md) at `a6164205620c71427a39c97ab386591406c4ca73` retains that receipt failure; inventory passes, and the extended book reaches 1,536 tokens without EOS. Thus only one of three planner floors passes. The labels are provisional, cases were previously observed, and the capped book is incomplete. Preserve the initial timeout, wrapper failure and independent artifact audits; keep experimental gates off and do not promote an alias or claim decoded qualification.

At CrispEmbed main `c364feb974b91e14cbf328c6949f3df36e89ce81`, the standalone source-prefill planner helper and its historical test remain, but the runtime hooks and cache fields exercised by that test are absent. The historical planner results above belong to their pinned source, not current main. An isolated restoration at `7340a6366` passed 4,165 Kaggle synthetic controls, but decoded model replay remains pending; keep the gate off and preserve source-bound evidence before any qualification.

Choose a bounded lane from [CrispEmbed PLAN](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md) and its [executable handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md). Bind exact sources and retained artifacts, trace the earliest differing inference stage with magnitudes and absolute errors, and compare final decoded output under frozen gates. Large artifacts stay remote. Recheck current owner branches and evidence before dispatch; historical checkpoints below describe their dated state and do not override this section.

## PDF Craft adoption — 9 November 2026, feature branch

The user authorized the full [implementation checklist](pdf-craft-tasks.md).
[Draft PR 192](https://github.com/CrispStrobe/CrispEmbed/pull/192) preserves all
checkpoints on `feature/pdf-craft-document-quality-20261109`: repetition diagnostics,
native noncommercial model admission, extraction artifacts, source-linked chunks,
multilingual spacing, references/page labels and bounded lifecycle with bindings.
The owner explicitly authorized local validation while the hosted queue was
blocked. [Final Linux evidence](../tests/results/marker/pdf-craft-local-2026-11-09/README.md)
at native source `891ea3d3632c6a3c3155e25b34705da6a02ec807` includes 480 native
lifecycle checks, 48 strict real-PDF and 14 cross-build checks, six actual
Rust/Dart scenarios, native admission and Python/CLI/HTTP replay. Current
Python/Dart wrappers also pass 68 compatibility checks against immutable,
hash-verified v0.17.15. Initial environment/probe failures and the corrected
incremental provenance omission are retained separately.

Continue from the task checklist's remaining Windows/macOS, Flutter archive/app
and representative OCR/retrieval gates. Do not wait on GitHub to repeat already
completed local work; rerun affected controls only when their sources change.
Keep future checkpoints on the upstream feature branch. No merge, publication
or default promotion is authorized by these execution results. Preserve unrelated
owner lanes and the exact source/artifact identities in the evidence.


## Integrated checkpoint — 6 November 2026

[CrispEmbed PR165](https://github.com/CrispStrobe/CrispEmbed/pull/165) merged as `cb56aeec6559f7676ddfd639a29d471121008088` and closed issue 164. Its empty-frame acceptance and changing-shape rebuild remain independently opt-in. Hosted CPU and real CUDA T4 detector/server controls passed; the [CPU](../tests/results/ppocrv6/issue164-cpu-initial.json), [CPU server](../tests/results/ppocrv6/issue164-cpu-server.json) and [CUDA](../tests/results/ppocrv6/issue164-cuda.json) receipts retain their scope and numerical limits. Development 0.17.16 is not a published release.

[CrispMath PR16](https://github.com/CrispStrobe/CrispMath/pull/16) merged as `bee3429fd55ec99f653c8d3e731a2ab919a32467`, pinning app **source** to released CrispEmbed 0.17.15 with verified assets and the bounded WASM loader repair. Hosted native, Windows license-gate, browser, platform and CI checks passed. The published 1.2.0 app still contains its prior 0.17.12 dependency; shipping the new pin requires a separate app release and its gates. The dated checkpoint below describes the pre-merge state.

## Current cross-repository checkpoint — 6 November 2026

CrispEmbed [v0.17.15](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.15) is published from `d28ca2ea43a95934d673d1a54177fdf721614ade`, with [verified asset and native-readback evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/releases/v0.17.15.json). CrispMath's released app still pins 0.17.12. [CrispMath PR16](https://github.com/CrispStrobe/CrispMath/pull/16) proposes the immutable 0.17.15 source and asset hashes; platform, browser and Windows license-gate validation are separate acceptance gates. Do not infer an app upgrade from the candidate.

[CrispEmbed PR165](https://github.com/CrispStrobe/CrispEmbed/pull/165) addresses PP-OCRv6 empty frames and changing dimensions with two default-off gates. Its real-model CPU and HTTP tests pass; CUDA execution remains unverified; the earlier quota report was incorrect, and the GPU validation remains pending. [PR155](https://github.com/CrispStrobe/CrispEmbed/pull/155) and stacked [PR157](https://github.com/CrispStrobe/CrispEmbed/pull/157) remain owned LightOn4B drafts. PR157 preserves rejection of both tested Q8 and Q4 full-prefix/decoded candidates; do not promote them from that evidence. Recheck exact heads and running jobs before taking any of these lanes.

CrispMath's recorded App Store state on 5 November is build 27 awaiting review, not proof of a later approval; physical-device evidence remains open. Older dated sections below are historical snapshots and cannot supersede this checkpoint or current linked run results.

## LightOn4B conversion continuation — 4–5 November 2026

On the separate `audit/lighton4b-convert-runner-20261104` branch, the pinned
checkpoint was converted and experimental F32-vision/F16, Q8_0 and Q4_K GGUFs
were uploaded and independently read back on the worker. [The conversion review](../tests/results/qwen35-ocr/lightonocr3-4b-kaggle-conversion-review.json)
and [complete tensor audit](../tests/results/qwen35-ocr/lightonocr3-4b-conversion-tensor-audit.json)
record the immutable public revision, all hashes and the nonfatal `sitecustomize`
warning. All 723 tensor records and 297 protected vision payloads were checked.
The earlier failed CPU attempts remain recorded in [PLAN](../PLAN.md). Native
format-5 inference, full-position/original comparisons and decoded document
quality are still open; the experimental files have no registry alias.

## State on 4 November 2026 — reviewed OCR execution

PR141 merged as `a50d976fcaa8f5a99987209d70735ebb59895a41`, after release-record
PR142. Published native/WASM assets
remain0.17.14 and the application still pins0.17.12; pub.dev remains unqualified.
Main now includes the source/workflow repairs and default-off LightOn3 vision
norm/CPU-cache corrections, with0.17.15 development versions, **unreleased**.

Read [the current executable continuation](ocr-qualification-2026-11-04.md),
[PLAN](../PLAN.md) and [completed receipts](../HISTORY.md) first. Re-query every
exact live run before dispatching; old queued/running snapshots below are historical.

- **Xiaomi0:** exact metadata/frontend; all4 F32/F16 final-logit/decoded arms pass,
  but all outputs hit16 tokens and6 strict intermediate comparisons fail. No
  EOS/document, Q8/Q4 or publication qualification.
- **MinerU2605:** all8 cases reviewed,32 numerical arms pass,28 decodes exact;
  F32/F16 match8/8 each. Q8/Q4 match6/8 each, with layout differences; rotated Q4
  changes5 labels/geometry despite cosine0.99347. The frozen request/helper panel
  is complete. Quantized layout quality, public consumers and artifact publication
  remain open.
- **LightOn3-1B:** complete cache+epsilon panel41905258340 passes24 rows/72 native
  calls with zero new originals. Corrected F32/F16 each match6/6 free outputs;
  minimum cosines0.999999999771/0.999999999824. All old-path/prefill byte controls
  pass. Strict432/1842 failures and8 capped outputs remain. The epsilon-only
  panel stays negative and both corrections default-off. Next: separately closed
  paired CPU-default replay, then EOS and Q8/Q4. No aliases/publication.
- **LightOn0.8:** historical exact guard remains failed (1759 CPU/probability
  differences, all other fields exact). The [native-only continuation](lighton08-retained-native-continuation.md)
  scopes the retained first case and905-array barrier. Old other-case producers
  expose no raw artifacts; a separate current-CPU capture protocol is pending.
- **Nemotron:**11/11 geometry/packing and9/9 negative controls pass; native
  resize/positions and the neural backend remain separate work.

All10 ordinary workflows at**ddb666997** pass:35 selected checks,3 declared
skips,294 model-free controls and actual macOS/iOS/native/mobile/WASM/Rust builds.
Scheduled OCR/main-health checks add bounded regression evidence, not all-model
parity. Earlier Apple cancellations/M1 pressure stop stay historical; no more
M1 work is needed for compilation. CrispSorter PR20 at0af4c34 separately reports its successful0.17.12 Metal-feature
cargo check and backfill; it remains open. Native compilation does not establish
model-inference parity on every platform.

All8 MinerU original ZIPs plus both initial failure archives now have verified
90-day remote copy/readback through2 February2027. The current
[executable continuation](ocr-qualification-2026-11-04.md) binds their artifacts,
inner hashes and pending transport adaptations; large files stay remote.

The old MoEdern Q8 source closure rejects the later mixed-Q4 engine change (7/8
controls); preserve that frozen experiment and declare a separate current-source
closure before reuse. This is a qualification gap, not a demonstrated numerical
regression. No expensive shared-host work, new model publication, tag, default
flip or app upgrade follows from these bounded reports.

[PR143](https://github.com/CrispStrobe/CrispEmbed/pull/143) adds the 723-tensor
LightOn3-4B source preflight and 23 profile controls. Main `17c96639` is integrated
at `91b24764`; all seven selected workflows pass, including 317 controls in
27 suites. The explicit 4B converter and separate 24-layer precision recipe now
require exact source/payload/schema proof and emit unqualified format 5.
All 16 export controls pass at `aa661568` (333 overall); a shared inline-command
workflow assertion stopped five ordinary workflows before compilation and is
repaired by restoring the original source-preflight step. Default-off grouped-head
APIs and hosted original/meta protocols are implemented. Actual meta construction,
208 component stages/cache controls and combined regression CI are next. Component evidence and
export admission do not qualify a native model. See PLAN and the
[4B technical handoff](lightonocr3-4b.md) for ownership and remaining gates.

## State on 3 November 2026

Start with [the 3 November handoff](handoff-2026-11-03.md) and the index table at the top of
[PLAN](../PLAN.md). The sections below this one are dated snapshots: re-check any job they
call "queued" before acting on it. For example, Unlimited 40868634374 and Ultra 40871150002
both completed with failure on 29 October.

- **Merged 2–3 November:** the MiniCPM-OCR speed path (now default) and the Unlimited-OCR-2
  F32 vision default, both with a low-memory fallback. GOT-OCR2 F16-r2 is token-exact against
  the original pipeline. Also: the TeleOCR/MinerU, MiniCPM, Unlimited-OCR-2, MoEdern and Josev
  Q4_K recipe lanes (receipts only, nothing published), and the BGE-M3 enc0-15 Q8_0 mix
  (published). Also: the reranker pair layout and truncation fixes, server
  usage/metrics/429/chat routes (gated), inpainting publication and the `--inpaint-stream`
  video mode. Also: env-var reference, wiring audit, presence-read conversion and the CI
  queue policy. See the merge ledger in [HISTORY](../HISTORY.md).
- **Successor assets:** v4 run 41587063385 is green. The WASM tolerance is attributed to
  kernel order, and the macOS desktop tolerance to the Metal backend. The owner kept v4 and
  declined v5. No release; the app stays on immutable 0.17.12, and development VERSION is
  0.17.14.
- **Next:**
  1. The Unlimited-OCR-2 real-scan run at the flipped default.
  2. Q4_K_MIX publication dispatches.
  3. The Josev publish branch.
  4. MoEdern SciFact/client panels.
  5. Unlimited-OCR-2 CUDA Q8_0.
  6. GOT-OCR2 Q4_K drift.
  7. Live evidence for the server gates.

<!-- BEGIN CURRENT VENDOR EXECUTION -->
## Vendor execution —29 October2026,11:48 UTC

Read the [current portfolio execution handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/handoff-2026-10-29.md)
and [precision/task matrix](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md).
The app remains immutable0.17.12. No new runtime release or quantized qualification.

- **Josev:** [actual final-projection ablations](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/josev2b-last-projection-v1-result.md)
  complete at3cc96dbab. Q8 final gate/up pair passes the limited discrete/
  probability/ordinal screen (worst probability0.0000433922), but75 strict
  stages and complete serialization remain negative. Single Q4 gate/up recipes
  fail106/105 strict stages and probability gates. All292 critical tensors stay
  F32; other projections F16. No recipe selected; NEW20 remains closed. Calibration source208fbefe is
  ready for review/registration, not yet executed (40 native prefills maximum).
- **MoEdern:** [exact CPUv4/f336 actual capture](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/moedern-first-row-actual-v4-result.md)
  completes after both ordinary barriers/93 native anchors. All real operator/
  observer/repeat/public-slice controls pass;44 floating Ref stages give39 pass,
  five fail. First strict difference is layer1 row58 top-k: original[2,4],
  native[2,6] after roughly1e-7 unequal probability reordering; final normalized
  max0.02282943/cosine0.99574771 remains negative. Router weights already F32.
  Replay source81fa4e26 is pushed but needs independent review/execution with exact retained inputs,
  no new original/full-model forward. Aggregate original calls8 stay frozen.
- **UltraBERT:** [first Q4 shard40855927708](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/ultrabert-first-q4-shard0-result.md)
  completes686 rows/1372 public raw-normalized calls. Minimum cosine0.98075227;
  raw max2.76205, normalized max0.0258125; strict vector checks negative.
  Same576,997,440-byte/12-Q4/206-F32 candidate remains unqualified. Remaining
  seven shards/full300-query ranking40871150002 is queued atef7153156; no new
  quantizer/original/F32 forwards. Q8 remains open.
- **Unlimited:** [retained structural proof](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/unlimited-retained-v3-structural-result.md)
  passes all540 files; actual40859258832 authenticates544 including PNGs,
  builds/profiles pass, then isolated Ref-helper import fails before any model
  forward. Source388c510a0 adds only the exact frozen-helper wrapper;18 bounded
  controls pass. Corrected F16-before-Q4 panel40868634374 is queued at388c510a0. Reuse first
  candidate; last4/all11 and Q8 remain later declared work.
- **MiniCPM:** [seven missing arms40855153707](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/minicpm-seven-arm-v3-result.md)
  complete: all30 decoded cases exact/zero CER/WER. Combined vision130/180 pass,
  50 fail; F32/F16 each50/60, Q4_K25/30, Q8_0 5/30.96 later crop parts lack
  original tensors. Same-input F32 attribution precedes further precision
  recipes; no original recapture or qualification from high cosine/exact text.
- **Successor assets:** v4 run41587063385 is **green** (all 16 jobs), with
  producers 40724938611/40725005968 at `11f2ef7c`. Two measured, narrowly
  scoped, owner-accepted tolerances apply:
  - [WASM browser final vector](successor-assets-v3.md) (<=0.0101/>=0.99837,
    attributed);
  - [macOS arm64 vs Linux x86_64 desktop final vector](successor-assets-v4.md)
    (<=0.00307/>=0.999866, unattributed).

  Every other gate stays strict. Nothing is qualified, there is no release
  alias and the app stays on 0.17.12. All rounding/norm defaults remain
  unchanged.
- **LFM/typed Gemma:** [source/evidence audit](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/encoder-precision-evidence-20261029.md)
  distinguishes existing masked230M LFM Q8/Q4 failures from other models;
  mixed330 precision improves but one masked prediction remains wrong.
  Typed Gemma has published Q8 approximation evidence; current-source Q4
  [genuine CPUv1/92ee](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/gemma-first-q4-cpu-v1-initial-result.md)
  rejects before Q4: all five pooled embeddings pass, but125 saved-stage
  failures and a768-wide bank-adapter error block the F32 barrier. Only the
  design0ee3fb674 is frozen: implement/review it before a three-call first probe.
  Rust/Dart Q8 and broader current-source consumer gaps remain explicit.

Both Q8/Q4_K require actual original intermediates, errors/magnitudes and final
outputs/rankings. Critical-tensor protection follows measured ablations.
Final integrated-source Ovis14/11 on both gates, assets, all public consumers,
platform checks and immutable HF readback remain required. Keep heavy work
hosted, large artifacts remote and machine/access details outside Git.
<!-- END CURRENT VENDOR EXECUTION -->

Current vendor execution: [29 October portfolio continuation](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/handoff-2026-10-29.md).
Main documentation records verified branch results; experimental runtimes remain
on their stated branches, with no new release or application pin.

Consumer snapshot verified5 October2026; vendor roadmap updated26 October2026.
For current vendor work, start with the [executable handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md).
The application snapshot below keeps its original verification dates. Read the status, choose one lane, and record
its exact source, evidence and remaining dependencies before handing it on.
All references are public repository paths, workflow runs or published services.

## What is done

| Surface | Current verified state | Public evidence |
| --- | --- | --- |
| CrispMath main | PRs 1–3 merged; application revision 4f45017534720c96d46b5c0874a3100e9cf28e7e has successful post-merge platform, CI/CD, Feature and Pages runs | [PR 3](https://github.com/CrispStrobe/CrispMath/pull/3), [Feature validation](https://github.com/CrispStrobe/CrispMath/actions/runs/37240927201), [CI/CD](https://github.com/CrispStrobe/CrispMath/actions/runs/37240927178) |
| Apple binary | 1.2.0 (23), source 637b07ec0e13c428385dc670cdc91f64919777b6, VALID, beta APPROVED, Public Beta assigned, internal/external IN_BETA_TESTING | [Signed upload](https://github.com/CrispStrobe/CrispMath/actions/runs/37230996262), [Apple read-back](https://github.com/CrispStrobe/CrispMath/actions/runs/37231506974), [TestFlight](https://testflight.apple.com/join/E6HdVhTx) |
| Public web | Pages reports 4f45017; Vercel reports 637b07e. The subsequent application change is a DEBUG-only Mac capture-window size, with release behavior unchanged | [Pages](https://crispstrobe.github.io/CrispMath/), [Pages verification](https://github.com/CrispStrobe/CrispMath/actions/runs/37240927177), [Vercel](https://crisp-math.vercel.app/), [Vercel verification](https://github.com/CrispStrobe/CrispMath/actions/runs/37230684265) |
| Mathematical audit | All 789 accumulated cases pass independently on Linux/native, WASM and packaged macOS. All 52 round-eleven references also pass actual desktop/phone UI checks | [Native/WASM audit](https://github.com/CrispStrobe/CrispMath/actions/runs/37228244814), [Mac audit](https://github.com/CrispStrobe/CrispMath/actions/runs/37228248552), [frozen references and initial failures](https://github.com/CrispStrobe/CrispMath/blob/main/docs/round11-math-audit-52.md) |
| Guided workflow and UX | Real menu creates a fresh a=3, f(x)=x²+a, f(4)=19 worksheet; 19→21→19, linked graph, checkpoints, downloads, reload and existing-document preservation pass release/debug on desktop, phone and tablet. Long math and enlarged-text result actions scroll | [Guided checks](https://github.com/CrispStrobe/CrispMath/blob/main/tool/check_guided_worksheet_browser.py), [main browser evidence](https://github.com/CrispStrobe/CrispMath/actions/runs/37240927201) |
| Cloud | Off without configuration; local work needs no account. Real browser profiles emit zero backend requests. Configured-cloud tests use a disposable backend, not a production project | [Cloud behavior](https://github.com/CrispStrobe/CrispMath/blob/main/docs/workspace-backups.md), [contract CI](https://github.com/CrispStrobe/CrispMath/actions/runs/37230602216) |
| Native screenshots | 33 populated captures pass: eleven each for iPhone, iPad and Mac. New Mac renders are 2560×1600; four selected Mac scenes are visually reviewed. Both iOS simulators pass first attempt, no recovery; sixteen tool controls pass | [Native run](https://github.com/CrispStrobe/CrispMath/actions/runs/37239843806), [selection/provenance](https://github.com/CrispStrobe/CrispMath/blob/main/docs/native-apple-gallery.md) |
| CrispEmbed app runtime | Published 0.17.12 at 78493a31fc3043f3af4ab6fd2f197a32da6f07f0 contains decoder input normalization and ceil-pooling fixes. Fourteen CPU/Apple/Android/WASM assets have verified release hashes; the app pins the release | [Release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/v0.17.12), [native assets](https://github.com/CrispStrobe/CrispEmbed/actions/runs/37222310628), [WASM assets](https://github.com/CrispStrobe/CrispEmbed/actions/runs/37222310650) |
| Python wheel preview | Four platforms/23 repaired-wheel installs/native loads/C-ABI checks and aggregation pass; no PyPI/runtime release | [39003273845](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39003273845), [full matrix evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/wheel-matrix.json) |
| Browser OCR packaging | Hosted builds stage the checksummed published JS/WASM. A bounded upstream UTF-8 compatibility patch handles resizable buffers; downloaded/staged JS hashes are separate and WASM unchanged. Actual module/Unicode/heap checks pass | [Staging helper](https://github.com/CrispStrobe/CrispMath/blob/main/tool/stage_ocr_wasm_runtime.py), [model-free browser gate](https://github.com/CrispStrobe/CrispMath/blob/main/tool/check_ocr_wasm_runtime_browser.py) |

Earlier full app validation recorded 5,774 Dart passes/eight skips, 511 focused
feature passes, 19 guided/math passes, eleven cloud-widget passes and clean
analysis. These invocations overlap: do not sum them as unique tests. Prefer
the exact latest workflow reports when recording new totals.

## What remains open

- Physical-device testing and Apple's September 4.3(a) App Review rejection.
  External TestFlight approval does not settle that rejection. No new App
  Review submission or store-image upload has occurred.
- Handwriting quality: unchanged original benchmark 7/50; expanded-vocabulary
  candidate 0/50, despite 49/50 references being lexically representable.
  Corrections establish bounded forward correctness, not improved recognition.
  Original training-checkpoint/full-sequence parity remains unproved.
- The selective PosFormer source/default restoration is merged via PR72/PR73;
  historical PR60 is closed. Linux published0.17.12 and the current default match
  all50 frozen IDs/text/EOS. A successor release still needs actual portable
  artifacts/hashes and consumer qualification; the app remains pinned0.17.12.
- No production cloud backend is selected. Provisioning one is optional future
  work, not a blocker for offline use or App Review demonstration.

## Execution and evidence rules for every lane

Keep each lane in an isolated change with one owner; coordinate edits to shared
fixtures, workflows, package pins and release metadata. Consult each repository's
PLAN and contributing instructions before changing code. Run builds, full suites,
corpus batches, browser batches, native captures and model benchmarks on hosted
CI. Use authorized GPU infrastructure for training. Keep large models/bundles
remote; fetch only the reports/images needed for review.

Freeze independent references before app outputs. Preserve initial failures and
unchanged historical fixtures. Exercise actual CLI/native/browser paths; do not
inject correct results or weaken comparisons to make a gate pass. Check full
workflow conclusions and explicit assertion reports, not merely step progression.
Distinguish numerical approximations from exact answers, component parity from
decoded quality, simulator checks from device checks, and beta from App Review.

Runtime work must follow the real inference blueprint and compare intermediate
values, magnitudes and final decoded outputs. Keep experimental/performance
paths gated; a speed improvement without equal output is not promotion evidence.
Read [CrispEmbed contribution requirements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/contributing.md)
and [model policy](https://github.com/CrispStrobe/CrispEmbed/blob/main/POLICY.md).

Every finished lane delivers a bounded patch, meaningful positive/negative
regressions, exact source/workflow links, retained initial/final evidence and
updated status here and in both affected PLAN files. Never publish host paths,
credentials, private service references or operator contact details.

## Vendor status — updated26 October2026

[Executable next-agent tasks](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md) give exact sources, tool paths,
corrected audit, artifact expiry and acceptance checks. [PLAN](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md) contains
pending work, [HISTORY](https://github.com/CrispStrobe/CrispEmbed/blob/main/HISTORY.md) completed milestones and every initial
failure, [PERFORMANCE](https://github.com/CrispStrobe/CrispEmbed/blob/main/PERFORMANCE.md) numerical/quality/storage limits.
Completed wheel/source changes and test-only UltraBERT tools are integrated;
merged-source platform CI and Pages/live metadata verification pass (HISTORY23 October).
The app remains pinned to immutable0.17.12, not vendor main.

| Front | Verified result | Remaining work |
| --- | --- | --- |
| Wheels | All4 platform legs/23 installed native-load/C-ABI checks/aggregation pass at e75a32f1 | Version/release reconciliation and any future PyPI publication are separate |
| Social preview | PR68 merged after native/Flutter/WASM/secret success | Completed deployment39009694992 at f6f84aba; live HTML/PNG verified23 October |
| UltraBERT source/conversion | All218 tensors in both F32/F16 exports and original7-case/2,730-stage capture pass | Gated CPU/F32 text dispatch mergedPR74; PR75 Rust/Dart wrapper integration merged2f078406 after actual39979622930; pairs, numerical attribution and release gates remain |
| UltraBERT tokenizer | All8 native BPE/test-template rows match original IDs/masks; both wrong alternatives fail8/8 | Scoped public F32 IDs/masks pass; pair/reserved-token profiles remain separate |
| UltraBERT numerical | Initial14-arm panel/700 exact controls complete,183 F32/1,294 F16 numerical failures retained | [Corrected local audit39009703362](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39009703362) complete: all21 F32 local probes pass; six F16 down failures; reference/projection attribution and both strict replay failures remain |
| OCR quantization | Original/F16 plus all9 independent Q8/mixed/Q4 audits and auditor controls complete | No tested recipe qualifies; retained numerical/recognition/format/cap debt blocks promotion |
| LFM2.5 Encoder | Official F16 CPU/CUDA T4 audit passes594 direct checks and both15-case ordinary API panels; [full report](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/lfm2-encoder/cuda-f16.json). Paired v2 performance passes independent recipe/placement/hash/420-sample review; all15 cases faster on CUDA in one T4 session | Pooled9/20/649-token medians27.93x/27.64x/120.11x are session-scoped; other GPU/precision/MMQ, throughput, long-context and task quality remain open; GPU default unchanged |
| Typed Gemma | Integration/publication completed in its model document | Independent task quality, GPU and performance remain open |
| Permissive OCR queue | OvisOCR2 export/frontend/original GPU pass; reviewed [native40049244654](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-model-audit.json) passes14/14 F32/F16 arms on943 frozen fields, [public40053283383](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-public-surfaces.json) passes27 C/Python/CLI/HTTP/Rust/Dart arms, [original HF eleven-case quality40054043629](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-original-quality.json) is frozen, and [first native F16 quality40056641800](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-f16-quality.json) has a positive independent eleven-case review | [Protected Q8 40061433357](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q8-quality.json) is complete and rejected for numerical and two-column text regression. All four quantization attempts are rejected; qualified F16 is selected. F16 publication40074370335 and immutable readback pass; real precision alias is wired. Published CLI/HTTP/offline consumer40080458492 passes; PR79 and final platform/Flutter/WASM/style/security checks are integrated. The bounded cache experiment is complete and remains default-off: only0.797% median warm gain with increased RSS. First-FFN attribution reproduces the rejected Q4 error in original Python; no kernel mismatch or new precision is selected. Initial12/14 vision failures and four strict0.002 exceedances remain recorded; F16 publication and actual source alias consumer are verified. Indra public-code-only |
| PosFormer/app | PR73 merged75e87ea6 after all source790f9a6b checks; unset/1 trained,0 legacy. Actual Linux released/default50-case outputs and bounded references pass | Successor native/WASM artifacts/hashes and consumer qualification remain separate; app stays0.17.12 |
| Development desktop bundles | [PR76](https://github.com/CrispStrobe/CrispEmbed/pull/76) merged1f8ff4d5; [39979940916](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39979940916) passes Linux/macOS/Windows CPU-baseline configure/build/smoke/install | [Flag/log review](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/development-cpu-baseline.json) is scoped to development bundles; successor release assets and cross-host consumer checks remain |

UltraBERT original arrays were verified and copied by preservation39913800444;
the remote copy expires21 January2027. Original producer/manifest/payload
identities remain unchanged. [Preservation provenance](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/ultrabert/reference-preservation.json).
Numerical replay drift and cause remain unresolved. Component cosine, exact
tokenizer IDs or local operator agreement do not establish full model/task quality.
Default-off CPU/F32 public text support merged viaPR74 at3f3d023a after complete
source4be9f864 platform/Flutter/WASM/style/security checks. Hosted39943940607
passes actual C API/Python/CLI/HTTP and all twelve pooled/seven text-row checks.
[API evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/ultrabert/public-f32-api.json). Original-first
retrieval39950831201 at812e56e5/native4be9f864 passes all32 IDs/64 vectors and
8/8 exact top1; original/native Recall@1/MRR@10/NDCG@10 all1.0. Raw max7.34e-5,
normalized5.51e-7, minimum cosine0.999999999999019. [Full smoke evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/ultrabert/retrieval-smoke.json).
This authored panel does not establish representative MTEB/BEIR quality.
Actual Rust/Dart39979622930 passes all seven rows/42 pooled checks; PR75 merged
at2f078406. [Reviewed binding evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/ultrabert/public-bindings.json)
retains raw maxima6.723403930664062e-5/5.941838026046753e-7/6.07222318649292e-7
for raw/dense/normalized-token CLS, both languages, and all14 binding ID rows.
Public pairs, long-context/GPU/performance and validated
quantization/publication remain U3/U4. Initial harness failures and183/1294
intermediate failures are retained. No new runtime tag/model alias/app pin.
The [M1 native handover](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/handover-m1-ultrabert-f32-api.md) supplies
complementary Apple coverage, with no repeated Python audit. Original-backend reproducibility39915714794 completes all four controls without
recovering frozen anchors. The [M1 follow-up](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/handover-m1-validation.md) is complete:
raw/normalized CLS max6.52e-5/6.41e-7, long hidden0.00579. Independent review
checks all returned stage identities and same-input hashes. Preserve the full audit
and scope F32 pooled-output/API/retrieval qualification separately; no repeated arms.
Selective PosFormer [PR72](https://github.com/CrispStrobe/CrispEmbed/pull/72) is
merged at7f1ecd33 after full sourcef7c53803 platform/Flutter/style/security and
bounded original/exported-weight reference success. PR60 is closed. Development
manifests0.17.13 are not a release or app upgrade. The new main integration runs
are separate checks. Released-binary compatibility is measured; PR73 default restoration merged75e87ea6 after full exact-source CI. Atomic
release/consumer qualification remains open.
Other portfolio/app owners remain separate.

## 26 October executing closure

The following reviewed receipts and running checks extend the dated snapshots
above. They create no runtime release, model promotion or application-pin change.

| Lane | Actual evidence | Remaining gate |
| --- | --- | --- |
| Ovis2048 | Norm40286291355 excludes a local RMS defect; source-order position40328446801 matches all five operator grids. Both quality40334662677 arms retain1841 IDs/text/EOS; off confidences exact, on maximum drift0.000024796. | Corrected four-grid composed40376882009 at8bb9f074 has both frozen and1024-square controls14/14 per gate;1200-landscape and2048-boundary pairs remain pending after four retained pre-inference path-redaction failures and two unexecuted cancellations. Keep the alternative default-off and2048 unqualified. |
| MI-GAN256 | [PR85](https://github.com/CrispStrobe/CrispEmbed/pull/85) merged at1b74b12a after29 successful checks. Original40330674649 and corrected40344396533 pass494 comparisons/eight authored images; ordinary final SHAs and known pixels remain exact. Initial256 stale observer captures are retained. | Production APIs/registry/publication, real subtitle/perceptual quality and video remain separate. Issue71 stays open. |
| Remote preservation | [Ovis3 copy40287253703](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr3-vector-preservation.json) verifies all1,662 payloads and unchanged original inner ZIP before/after actual remote readback. | Renew the preserved copy before24 January2027 and other original/Ovis/Ultra archives before their individual January expiries. |
| UltraBERT | [PR84](https://github.com/CrispStrobe/CrispEmbed/pull/84) merged; RoPE passes1344 comparisons/336 controls, empty rotation exact. Canonical SciFact preparation40372423343 passes276 source hashes,5483 actual wrapper token/mask rows and13 neutral timing probes;460 documents retain fixed512-token truncation. | [All eight originals and freeze40375626336](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/ultrabert/scifact-original-freeze.json) at immutablee35cd1a0 are independently reviewed with exact5,483-row union before native. Finish eight native shards and aggregation. Strict-v1 data rejections and separately declared canonical-v2 inputs stay retained, as do historical183/1294 and strict replay failures. |
| Immutable delivery | Seven native/mobile archives40339796226 and two WASM bundles40339800364 complete at40a82158. Initial consumers40354251257 pass Linux/macOS desktop, mobile cross-links and Rust/Dart, but overall fail. | Windows UTF-8 auditor repair awaits hosted retry. Initial Linux corpus40376735641 rejects omitted notice before PNG comparison; [corrected exact-byte40386968045](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/posformer-corpus-proof.json) atf284b1f6 passes all50 frozen PNG hashes/manifest/dimensions/notice. [Actual Mac-only40399358753](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/successor-mac-only.json) at7d561149 verifies artifacts/RGB and all50 released/default/1 IDs, text, EOS and confidences exactly; legacy0 remains. Initial40 compatibility is complete; historical7/50 quality does not improve. Fresh final-source producers/all consumers remain required; no tag or app upgrade. |
| WASM attribution | [Actual trace40379523009](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/successor-wasm-source-trace.json) reproduces eight output anchors; embedding norm exact, first captured divergence attention0, final max0.00837269/cos0.99864984 remains negative. Same-input Q8 activation rounding differs despite exact scales. | Actual40391544739 at580e3ae3 passes independently reviewed [weight-free operator controls](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/wasm-rounding-operators.json), including158/189 matmul outputs and backend/plan isolation. The [completed model A/B](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/wasm-rounding-ab-v1.json) preserves legacy/observer/context controls but rejects8/10 final cases. Attention0 improves to1.19e-7 and layers0–2 stay below9.54e-7; layer3 max0.00291893 is the first remaining failure, encoder_out0.02850568. Keep default off. Test-only [layer3 attribution40415950220](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40415950220) atbbc80ae2 must preserve old stage/final anchors before same-input Q8_0/Q8_K operator replay; actual output is pending. Budgets remain0.002/0.99999. |
| Requested permissive models | MoEdern1.5M native vectors and exact34-case Unigram roles pass; Josev raw-request40449265616 passes227 stages/four complete typed responses; sources are permissively licensed and pinned | MoEdern public query/document roles and repack; Josev packed/public interfaces, independent quality, wider MoEdern variants and qualified publication |
| Cross-platform aggregation | [Auditor repair](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/packaging/successor-desktop-vector-review-repair.json) rejects synthetic orthogonal vectors hidden behind positive local self-comparisons;14 controls pass. Retained Linux ARM/x86 max0.000119589/cos0.999999698 passes without inference. | Apply independent model/text/vector and unchanged0.002/0.99999 comparisons to all four actual final-source desktops. Two-platform reanalysis does not close the original negative batch. |

Use the [active vendor plan](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md)
for exact current commits, acceptance gates and initial failures. Queued/prepared
work is not qualification. Independent model/reference arrays stay remote;
small reports, source identities, magnitudes and actual decoded output support
review. The app consumes immutable0.17.12 rather than arbitrary vendor main.

## Recommended order and dependencies

W1 packaging is complete and archived in [HISTORY](https://github.com/CrispStrobe/CrispEmbed/blob/main/HISTORY.md).
Continue vendor UltraBERT tasks from [the executable handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md);
V1 (selective PosFormer reconciliation) remains a separate bounded change.
M1 (fresh mathematics) and U1 (UX coverage) can proceed independently on hosted
runners. O1 can extend diagnostics now; O2 waits for checkpoint/license/access
requirements. P1 waits for a device session; A1 follows P1 and final metadata
review. R1 is used only when a production app change is ready to ship. C1 and
F1 require an explicit backend/product decision. B1 is an optional bounded
math-engine investigation, not a reason to rebuild everything immediately.

### V1 — Qualify actual successor assets and consumer behavior

**Repository:** CrispEmbed. **Source/default restoration complete; release gate open.**

Selective source PR72 merged7f1ecd33; historical PR60 closed without merging its
old release branch or moving the0.17.12 tag. [PR73](https://github.com/CrispStrobe/CrispEmbed/pull/73)
merged at `75e87ea6d0a5bbb1b3fb06362e05135b0a77b47d` after all exact-source790f9a6b
platform/style/security/WASM and ten [Build/Flutter jobs39933251542](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39933251542)
pass. `CRISPEMBED_POSFORMER_TRAINED_FORWARD` is captured at model init: unset/1
select the trained correction, matching published0.17.12; literal0 retains legacy.

[Hosted39933245147](https://github.com/CrispStrobe/CrispEmbed/actions/runs/39933245147)
and independent raw-report review pass actual unset/released Linux0.17.12
IDs/text/EOS/confidence for all50 cases, unset/1 and zero/legacy agreement,
public API/printed regressions, primitive controls and both five-case/five-step
exported-F32/original-code reference paths. Recognition remains7/50; original
training-checkpoint/BN and unrestricted full-sequence parity are unproved.
[All raw reports/limits](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/posformer/released-default-validation.json).
Earlier actual-binary comparison retains up to2.0265579223632812e-6 confidence
drift, without fitting a tolerance or claiming general bitwise parity.

Before a successor tag, build portable native/WASM release assets using the
release workflow's CPU-baseline gate; verify archive/library hashes and normal
consumer behavior on each affected platform. Include an actual Apple released/
new-default binary comparison; Linux evidence does not certify an Apple asset.
Preserve native per-case logs in future producer artifacts; this run retains
hashes but did not upload those logs. Exact source checks do not replace actual
artifact qualification. Development0.17.13 creates no tag, publication or app pin
change; the app remains on immutable0.17.12.

### M1 — Fifty new independent mathematical problems and systemic repairs

**Repository:** CrispMath. **Ready now.**

First read the [round-eleven reference/failure record](https://github.com/CrispStrobe/CrispMath/blob/main/docs/round11-math-audit-52.md)
and prior corpus only to avoid semantic duplicates. Draft fifty fresh problems
with independently derived full answers, domains, multiplicities, dimensions
and rounding tolerances before running the app. Cover symbolic branches/domain
holes, calculus endpoints, matrices/systems, statistics tails, composite units
and complete constraint solutions. Include failures and unsupported boundaries.

Freeze a round-twelve reference document and fixtures in Git. Extend the actual
[CLI audit](https://github.com/CrispStrobe/CrispMath/blob/main/tool/crispmath_cli.dart),
[runtime workflow](https://github.com/CrispStrobe/CrispMath/blob/main/.github/workflows/workflow-task-audit.yml),
[packaged Mac audit](https://github.com/CrispStrobe/CrispMath/blob/main/.github/workflows/build-macos.yml)
and [strict UI checker](https://github.com/CrispStrobe/CrispMath/blob/main/tool/check_round11_math_browser.py)
for the new fixtures. Register them in deployment checks as well; a fixture
unreferenced by a workflow is not coverage. Keep all 789 old cases unchanged.

Preserve the first outputs; trace each discrepancy through parser, dispatcher,
engine, numerical method and presentation before patching the responsible layer.
Add a negative control for every checker change and a real UI regression for
each entry-point/presentation gap. Require complete sets/matrix cells, genuine
factor structure and visible precision rather than text fragments.

**Done when:** all 839 accumulated cases have explicit native/WASM/Mac outcomes,
every new question has an actual UI check or a documented limitation, required
units/analysis pass, and Pages/Vercel Playwright checks prove deployed behavior.
Report genuine unsupported tasks as open; do not silently drop or redefine them.

### U1 — Accessibility, localization and narrow-layout coverage

**Repository:** CrispMath. **Ready now; coordinate shared UI edits with M1.**

Begin from the [guided checks](https://github.com/CrispStrobe/CrispMath/blob/main/tool/check_guided_worksheet_browser.py),
[native gallery test](https://github.com/CrispStrobe/CrispMath/blob/main/integration_test/product_gallery_test.dart)
and result presentation regressions. Audit real graph controls, photo/ink import
dialogs, variable/function editing and export dialogs on phone/tablet/desktop
at normal and enlarged text, and in English/German/French/Spanish. An off-screen
item in an intentional scroll region is not by itself an overflow defect.

Record failures before editing. Fix shared layout/action helpers where several
flows share a cause. Preserve complete accessible values and actual clipboard
payloads. If adding a graph scroll affordance, prove it exposes real trace/table
commands without covering the plot. Use stable real clicks and rendered geometry,
not forced clicks, retries masking errors or injected state.

**Done when:** observed defects have targeted widget controls and real release/
debug browser checks, no framework/page errors, readable populated screenshots
and reachable final actions. Physical VoiceOver verification belongs to P1.

### O1 — Complete the handwriting diagnosis before choosing new weights

**Repositories:** CrispEmbed runtime; CrispMath benchmark/consumer. **Partly ready now.**

Read the [measured findings](https://github.com/CrispStrobe/CrispMath/blob/main/docs/handwriting-quality-findings.md)
and [independent reference run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/37221078035).
Preserve the frozen fifty references, rasterization, image/model hashes and
token scoring. Bounded exported-FP32 comparisons account for 270 tensors,
45 encoder and 275 decoder stage comparisons per arm. They do not prove the
original training checkpoint or unrestricted autoregressive decode.

Inspect [conversion](https://github.com/CrispStrobe/CrispEmbed/blob/main/models/convert-posformer-to-gguf.py),
[runtime](https://github.com/CrispStrobe/CrispEmbed/blob/main/src/posformer_ocr.cpp)
and [app reference harness](https://github.com/CrispStrobe/CrispMath/blob/main/tool/handwriting_reference_parity.py).
Extend bounded coverage through preprocessing, positional conventions, masks,
token IDs, EOS/length handling and complete decoded outputs. Compare magnitudes
as well as cosine; localize the first actual divergence. Keep probe code out
of production artifacts. Separate FP32 structural parity from Q8 drift.

**Done when:** a pinned full-sequence reference and runtime agree on the same
inputs or the first remaining divergence is reproduced with a regression.
Original-checkpoint checks require legitimately accessible weights. If unavailable,
finish available exported-weight diagnostics and record that dependency instead
of repeating blind encoder changes or claiming recognition is fixed.

### O2 — Obtain and evaluate suitable licensed recognition weights

**Repositories:** CrispEmbed conversion/training; CrispMath consumer. **Conditional.**

Depends on O1's inference contract and legitimate checkpoint/dataset access.
Start by verifying the real checkpoint architecture, vocabulary and license
chain; a public GGUF or wider token dictionary alone is not proof of provenance
or quality. Use the existing [training tools](https://github.com/CrispStrobe/CrispEmbed/tree/main/tools/kaggle/posformer-train)
only after confirming they match the verified inference path and authorized
remote resources. Split training/evaluation data without reusing the frozen
fifty examples for training or parameter selection.

Produce pinned conversion/reference artifacts and compare decoded results with
the unchanged baseline plus a separate held-out corpus. Record exact matches,
error categories, invalid/empty output, latency/memory and numeric handoff.
Require a predeclared quality threshold; never substitute benchmark success
for user review. Do not add the current 0/50 candidate to the default catalog.

**Done when:** provenance/licensing, reference parity and held-out quality justify
a separately reviewed model promotion, with opt-in/rollback controls and no
unverified reliable-recognition claim. No training has been authorized by this
handoff document itself.

### P1 — Physical Apple device session

**Repository:** CrispMath. **Waiting for the deferred device session.**

Use approved build 23 from [TestFlight](https://testflight.apple.com/join/E6HdVhTx)
and follow the [device matrix](https://github.com/CrispStrobe/CrispMath/blob/main/docs/apple-review-evidence.md#later-physical-device-session).
Record device model, OS, install/update route and actual build; exercise offline
guided 19→21→19, graph trace/table, background/relaunch/rotation, Files round trips,
photo/camera cancellation and permission behavior, enlarged text/VoiceOver,
native URL/shortcut behavior, and supported Pencil/multitasking.

**Done when:** both device categories have recorded results and first-failure
reproductions, with fixes re-tested on the affected device. Simulator/Python CI
must not be entered as a physical pass. Ink/import tests do not prove recognition.

### A1 — Finish store presentation and resolve App Review 4.3(a)

**Repository:** CrispMath. **Drafting is ready; submission is deferred.**

Start with the [review packet](https://github.com/CrispStrobe/CrispMath/blob/main/docs/apple-review-evidence.md)
and [native selection](https://github.com/CrispStrobe/CrispMath/blob/main/docs/native-apple-gallery.md).
Keep the connected parameter→function→graph→checkpoint→export narrative. Select
actual populated images with original source manifests and supported slots;
Mac files must use listed 16:10 dimensions. Check every description against the
current binary, default-off cloud behavior and experimental handwriting limits.
Remove unsupported feature/reliability claims from any proposed store text.

After P1, assemble the exact screenshots, description and review response for
review. Explain concrete distinct workflow/content; do not allege an automated
similarity check or use source-line/test counts as proof of distinctiveness.
The next agent may prepare drafts; sending correspondence, uploading store
metadata/images and a new App Review submission need the user's explicit scope.

**Done when:** the packet matches a tested binary and verified device/screenshots;
after an authorized submission, record Apple's actual response. Do not mark the
4.3(a) rejection resolved merely because the beta is approved.

### R1 — Promote the next production app change through all release gates

**Repository:** CrispMath; coordinate a dependency change with CrispEmbed. **Conditional.**

Use only after a production change from another lane is ready. Inspect the
[release workflow](https://github.com/CrispStrobe/CrispMath/blob/main/.github/workflows/ios-release.yml)
and [validation/source guard](https://github.com/CrispStrobe/CrispMath/blob/main/tool/wait_release_validation.py).
Bump the build number for a new Apple binary; never reuse23 after its upload.
Pin a vendor successor's source/version and published native/WASM hashes
atomically, preserving the UTF-8 staging provenance and model-free module gate.

Require appropriate units/analysis, accumulated CLI and actual UI audits,
release/debug browser checks, supported native screenshots, packaged metadata
and deployed Pages/Vercel evidence on the real candidate. Validate privacy
purpose strings inside the signed app. Upload once, wait for actual Apple VALID
processing, then perform metadata-only internal/external assignment checks.

**Done when:** exact-source gates pass, deployed fingerprints are recorded and
the authorized new beta has read-back evidence. Do not rebuild/reupload for a
retry of metadata assignment, for documentation, or the DEBUG-only capture fix.
App Review remains a separate action in A1.

### C1 — Optional configured-cloud deployment

**Repository:** CrispMath. **Waiting for an explicit backend choice.**

Keep cloud off by default. Do not create a project just to make an optional
checklist green. If cloud is selected, use the [workspace contract](https://github.com/CrispStrobe/CrispMath/blob/main/docs/workspace-backups.md)
and [disposable CI contract](https://github.com/CrispStrobe/CrispMath/blob/main/.github/workflows/sync-backend-contract.yml)
as the starting point. Receive configuration through a secure mechanism;
publish no service-role keys, credentials, sessions or operator identities.

Verify migration/RLS with two independent users, then real authenticated
devices/browsers with a local worksheet evaluating to 21 and a separately
imported/cloud worksheet evaluating to 23, preserving both conflicting versions,
reload/offline recovery, safe sign-out, cancellation, cleanup and backup round
trips. Re-run fresh unconfigured profiles to ensure zero backend requests.

**Done when:** real chosen-backend/two-device evidence exists without losing
local work; otherwise record this lane as intentionally unconfigured, not broken.

### B1 — Optional math-stack capabilities and plotting performance

**Repositories:** CrispMath and its publicly declared math-stack dependency.
**Investigation ready; implementation needs a bounded demonstrated use case.**

Start with [CrispMath PLAN](https://github.com/CrispStrobe/CrispMath/blob/main/PLAN.md)
and [dependency declarations](https://github.com/CrispStrobe/CrispMath/blob/main/pubspec.yaml).
Measure a real repeated graph-evaluation or rigorous-numerics workload before
proposing LLVM/ARB changes. ECM/PRIMESIEVE are conditional on an observed large
factorization limitation. Follow the dependency's own public build instructions;
do not guess its repository or enable all optional libraries together.

Change one capability at a time, preserve fallback behavior and compare the
same results/domains, latency, memory, startup and binary size across native
and WASM. Run hosted build/package/CLI/UI controls and document unsupported
platforms. A faster benchmark with changed output is not a successful default.

**Done when:** a bounded use case has a measured improvement and passing parity,
or a reproducible finding explains why the capability remains disabled.

### F1 — Future collaboration/product expansion

**Repository:** CrispMath. **Needs a separate product/backend decision.**

The older plan's multi-user editing proposal is not part of the shipped app.
First define the collaboration unit, offline ownership, conflict policy and
account/privacy model. Preserve portable local worksheets and source-only
imports; do not turn the default-off backup service into mandatory login.
Build a small disposable-backend two-editor prototype before proposing a
production service, with deterministic concurrent-edit and recovery tests.

**Done when:** the prototype has reviewed semantics and real two-client tests;
a production rollout has its own authorized scope, migration and device gates.
Do not treat this longer-term idea as an unfinished build 23 feature.

## Published OvisOCR2 baseline — 24 October 2026

Frontend PR78 and the controlled original T4/FP16/TRITON_ATTN reference pass.
The initial [native40041958521](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/initial-ovisocr2-model-vision-failure.json)
retains its12/14 result and vision failures. Existing precision A/B40047163838
selects the explicit `both` vision preset. The reviewed frozen
[replay40049244654](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-model-audit.json) passes
all14 F32/F16 arms without recapturing the943 original fields; nine generated
IDs reach EOS248046 and decode to `Hello OCR\n\n12345`. Four vision stages still
exceed raw0.002 absolute error and pass the unchanged original backend-calibrated
budgets. [Public audit40053283383](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-public-surfaces.json)
passes27 C/Python/CLI/HTTP/Rust/Dart arms with exact text and bounded confidence.
The frozen [original HF eleven-case quality reference40054043629](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-original-quality.json)
has eight synthetic WER0 cases, all EOS/no cap, and15/15 inventory table cells;
newline CER and strict-v1 border parse failures remain visible.

The [first native F16 quality run40056641800](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-f16-quality.json)
at638380f6 has a positive independent review. Its eleven native cases retain
all1,841 generated IDs and match the frozen original HF IDs, raw text and
processed text exactly; all stop at EOS248046 without a cap hit. Eight authored
cases have WER0 and the inventory table has15/15 cells. The paired synthetic
and three-document quality screens pass within their bounded panel. This is
the immutable first F16 baseline for subsequent quantized comparisons.
Its native CPU was AMD EPYC7763 with two threads; the original HF CPU was a
different model. The recorded per-case times and cumulative child RSS are
diagnostics, not a causal paired speed result.

The [quality workflow](https://github.com/CrispStrobe/CrispEmbed/blob/main/.github/workflows/ovisocr2-quality.yml) now selects
one same-run `dev-hello` F16 host control for quant phases after exact first
F16 receipt, source, build and runtime checks. Direct driver calls still default
to the full eleven-case control, and the workflow accepts `full` explicitly.
The short control does not establish eleven-case cross-host F16 identity; its
paired scores come from the reviewed first F16 run. Every quantized candidate
still runs all eleven cases and the complete numerical and 473-tensor checks;
calibrated Q4 also retains the development-only importance proof. Each new Q4
run captures a same-run F16 first-linear control, candidate first-linear probe
and full decoder probe with unchanged thresholds. Raw vectors stay in a separate
remote artifact; small manifests and all failures stay in the report. Protected
[Q8 40061433357](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q8-quality.json) is
complete and rejected: its first decoder-layer error is0.00376427 with minimum
cosine0.999920726, and the two-column page changes `Lorem Ipsum` to `Lorem Ispum`
with697→700 IDs and increased raw/content CER/WER. All eleven cases reach EOS;
the frozen first F16 baseline remains qualified. Reviewed Q8 diagnostic
completion permits separate Q4 experiments, without qualifying Q8 publication.
Actual [plain Q4](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q4-quality.json) and
[calibrated Q4](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q4-calibrated-quality.json)
are complete and rejected for numerical and document nonregression failures.
All11 cases in each reach EOS without caps; F16 local controls pass18/18.
The72-vector [development-only calibration proof](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q4-calibrated-calibration.json)
is positive separately from candidate qualification. All473 tensor records and
261 raw manifest entries per Q4 arm are retained; large payloads stay remote.
[Q8 candidate-only replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-q8-raw-diff.json)
retains243 vectors and first QKV max0.0564889908, without replacing the rejected
Q8 quality wrapper. Earlier pre-model failures and raw strict flags stay in
HISTORY and their immutable receipts.

[Completed selection](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-quant-attempts.json)
chooses qualified first F16. [Actual publication40074370335](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-publication.json)
at121dc943 passes upload and immutable empty-cache full readback at
[Hub b7229e46](https://huggingface.co/cstr/OvisOCR2-GGUF/tree/b7229e46f31bcf342d0999966bae8a03bf02bb07).
Anonymous tree/small-file verification passes; no probes/test weights are
included. The [initial403](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/initial-ovisocr2-publication-authorization-failure.json)
stays separate; the temporary publisher binding is removed after success.
The real `ovisocr2-f16` URL/SHA alias and both loader fixes are wired. All25
recorded native source files and qualified `src`/ggml/CMake objects remain
unchanged; ten current consumer controls pass, including native-source drift
rejection and Darwin RSS units. Actual
[consumer40080458492](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-published-consumer.json)
at5296e955 passes two fresh-cache full model hash checks, offline CLI cache
reuse and actual CLI/HTTP text, region and existing confidence budgets. Both
independent reviews verify all seven report members/six logs, seven helper and
25 native source hashes. Public APIs expose no IDs/stops; the separately frozen
native nine-ID/EOS proof remains unchanged. PR79 is merged after final-source
and merged-source checks. The qualification loop is closed; next select the
bounded latency/RSS profiling lane in PLAN.
Model publication does not upgrade the app or create a runtime release.
Follow the [executable handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md) and [PLAN](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md).
The app remains on immutable0.17.12; published F16 and wired source alias do not upgrade it.


## Ovis follow-up outcomes — 25 October 2026

Profiling, source feasibility, selective quantization and larger-input audits
have reviewed outcomes, including the OvisOCR3 paired/interface diagnostics.
The remaining work is source-quality/numerical attribution and the separately
scoped implementation, benchmark, preservation and immutable-release lanes. Use the [executable vendor handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md) and
[PLAN](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md) for current dependencies. The application remains pinned to
published0.17.12; development0.17.13 and model experiments do not upgrade it.

- [Profile40171223309](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40171223309)
  is independently reviewed: three alternating off/on pairs preserve all nine
  IDs, raw text, EOS and probabilities. Median wall time is38.108/38.058 seconds,
  with about3.32 GiB process RSS including load. Eight decode steps materialize
  24.06 GB of F32 data, spending11.16 seconds materializing versus0.57 computing
  projections. Nested counters are not additive and this is no broad speed claim.
  [Full evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-profiling.json).
- [Issue71 feasibility](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/inpainting-feasibility.md) is complete at source level.
  MI-GAN has explicit MIT code/weight terms; one independently implemented fixed-
  resolution graph with original RGB/mask/block/output references is the first
  bounded prototype. Payload identity and any copied helper notices remain gates.
  LaMa checkpoint terms and FFT/complex implementation remain unresolved.
  No inpainting execution, video-quality claim or issue closure follows.
  The 1 November source addition now includes MI-GAN512, Moebius and
  PixelHacker under separate default-off gates; see the
  [current engine/reuse guide](inpainting-engines.md). It records the licence
  evidence, exact checkpoint contracts, shared VAE/sampler,
  converters and original-reference tools. The subsequent authorized CPU work
  is recorded in the [executed optimization results](inpainting-optimization-results.md):
  MI-GAN original-stage checks, Moebius final-image panels with retained
  strict intermediate failures, completed native PixelHacker eager/candidate
  comparison, hashing acceleration and actual CLI evidence. GPU execution,
  original PixelHacker CUDA/FLA parity and representative video quality remain
  open. The optional depthwise path preserves tested images but has no qualified
  complete-image gain. No default flip or issue closure follows.
- [Attention-F16/FFN-Q4 attempt40172527229](https://github.com/CrispStrobe/CrispEmbed/actions/runs/40172527229)
  is complete and rejected. Its72 FFN matrices use Q4_K;401 tensors, including78
  attention matrices, remain byte exact. The first full layer has max error
  0.0328895 despite global cosine0.999563; receipt and two-column CER/WER regress.
  [Four-attempt selection](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-quant-attempts-v2.json)
  keeps the published F16 candidate. Independent same-quantized-weight operator
  attribution precedes any newly declared precision-selection protocol. The
  [bounded first-FFN run40231922668](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-first-ffn-attribution.json)
  now passes: independent dequantization and original/native anchors are bit
  exact, same-weight operator errors stay below1.669e-6, and original Python
  with the same Q4 weights reproduces the0.032889 layer error. No local operator
  mismatch is found at that boundary. Document-quality rejection remains;
  further precision selection requires a fresh development/evaluation protocol.
  PR82 is merged at`160520e8`; all22 final PR checks and11 fresh-main
  workflows pass. The next numerical lane is2048 attribution.
- [Larger-input audit40177774574](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-larger-inputs.json)
  is complete: frozen/1024-square/1200-landscape pass14/14;2048 boundary passes8/14.
  Six composed decoder arms fail prefill/full-prefix norm, F32/F16 max
  0.003945589/0.004386902, despite exact nine IDs/text/EOS. Original-embedding
  replay passes; root cause remains open. The2048 experiment stays unqualified,
  default1024 unchanged. All four full producer reports are retained in Git.
  [Final-source frozen14](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-final-runtime-frozen-replay.json)
  and [eleven-case F16 replay](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr2-final-runtime-f16-quality.json)
  pass with exact1,841 first-F16 outputs, stops and confidences.
- OvisOCR3 actual controlled T4 execution, processor anchors and original943-stage
  CPU/F32 capture are reviewed. [Final-source native14](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr3-native-model.json)
  passes14/14 with exact nine-ID smoke output and profile-bound isolation.
  Its original plain OCR11 capture is complete, but two-column output caps1024
  without EOS (CER0.52365/WER0.83993). [Paired F16 run40187405735](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr3-f16-quality.json)
  faithfully matches all11 cases/1,679 IDs/raw text/stops/caps. [Public-interface
  diagnostic40196755934](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr3-public-diagnostic.json)
  passes all29 recorded checks across six clients, ABI/cache and negative guards.
  It retains model-qualified=false/publication-eligible=false. The initial
  missing-artifact-name dispatch failed safe before dependencies/model transfer/build.
  A faithful diagnostic cannot override source-quality failure: no qualification,
  model alias or publication. Preserve unchanged prompts/gold/caps/scorers.
  [Original quality evidence](https://github.com/CrispStrobe/CrispEmbed/blob/main/tests/results/qwen35-ocr/ovisocr3-original-quality.json).

## Current audit continuation — 27 October 2026

The application remains pinned to immutable0.17.12. Vendor work is staged in
[draft PR86](https://github.com/CrispStrobe/CrispEmbed/pull/86), with separate
immutable experiment branches. No requested model is published or qualified by
source preparation, component cosine or a queued job. Use
[PLAN's executable continuation](https://github.com/CrispStrobe/CrispEmbed/blob/main/PLAN.md#executable-audit-continuation--27-october-2026)
and [the next-agent handoff](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/next-agent-handoff.md)
for current sources and acceptance gates.

| Front | Completed evidence | Remaining gate |
| --- | --- | --- |
| Ovis interpolation | All8 grid/gate replays complete; gate0 reproduces old vectors/six boundary failing commands, gate1 passes all14 calibrated arms; all16 owning outputs exact. Boundary F32/F16 max0.00363088/0.00338554 remains above strict0.002 | Global default stays off and2048 unqualified; exact final integration frozen14/eleven-case replay, actual successor producers/consumers and main closure |
| WASM attribution | Corrected layer3 capture preserves old ordinary/observer/final anchors. All12 same-input projections have exact quantized bytes/scales and max≤1.431e-6 | Composed FFN-down error0.00331104 and prior full-panel rejection remain; no same-input kernel defect proved, default stays off |
| UltraBERT SciFact | Unicode A/B40434717493 passes all5,483 original IDs/masks/full hashes and14 authored cases; unset/empty/0 preserve old24/25 mismatches | Corrected fresh-process loader/native-v3 d993038e in40452077037 against frozen originals; preserve initial loader failure, truncation, numerical debt and ranking budgets |
| MoEdernColBERT | Native-v2 passes10 cases/177 checks/three MaxSim pairs; Unigram40451408614 passes34 cases/1040 normalization checks; old byte rejection preserved | Raw-text40455093591 passes ten cases/twenty vectors/three scores; next public roles/repack,27M/115M and representative retrieval |
| Josev-2B | Raw-request40449265616 passes227 stages/four complete typed responses; worst logit error0.0000168085. Component CPU/CUDA head and backbone proofs retained | Packed loader build passes; execute byte-preserving packing and actual packed/public parity. Corrected SystemOne public-build job40456478353 passes actual root/ABI/Rust/Dart; model-backed consumers and independent decision quality remain open |

Public detailed evidence is in [HISTORY](https://github.com/CrispStrobe/CrispEmbed/blob/main/HISTORY.md)
and [PERFORMANCE](https://github.com/CrispStrobe/CrispEmbed/blob/main/PERFORMANCE.md).
Josev package metadata and original preflight failures are retained; neither is
an unresolved license blocker or a native inference result. The MoEdern strict
original continuity rejection remains active; do not regenerate gold or waive it.

Large artifacts stay hosted. Any new source/default choice requires an explicit
closed source contract; the historical final-v1 guard must keep rejecting the
added regression tree. Runtime assets, real C/Python/CLI/Rust/Dart/browser/Apple
consumers and the application pin remain separate release gates.
