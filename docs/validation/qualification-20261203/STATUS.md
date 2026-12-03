# December qualification: actual results and executable handoff

## Current Paddle checkpoint blocker — 3 December 2026

The [numerical admission attempt](../ppocrv6-paddle-reference-20261203/CHECKPOINT_BLOCKER.md)
failed at immutable weight correspondence, with zero trained/synthetic/native
forwards. All 24 source controls pass and all 84 retained GGUF tensors exactly
match the selected safetensors conversion; all 90 declared official-to-source
comparisons differ, including 50 non-folded rows. The earlier constructor
bootstrap below remains a valid loading result. It does not establish common
weights or original-framework numerical/decoded parity.

[PR287](https://github.com/CrispStrobe/CrispEmbed/pull/287) stays open with its
failed model gate at `daf3bf35e539a4978215df5c41f61dbe70bcf909`; no waiver or
unchanged replay is admitted. A matching original checkpoint or hash-linked
conversion/export provenance is needed before another ledger. The bounded
metadata review found no supported candidate within ten commits per repository;
the exact divergent export/training/conversion history remains unknown. Preserve
all old native/Torch positives and errors and the new 90/150/84 inventories.
The same GPU request remains queued at13:26:41 UTC, without device/operator
results. This documentation handoff makes no runtime/default/release/app change.

## Independent Paddle constructor bootstrap — 3 December 2026

[PR285](https://github.com/CrispStrobe/CrispEmbed/pull/285) passed all 36 exact-head
states after settling and merged normally as
`2a898f38f3fc243f2ca4467602c0d476a236d69b`.
[Actual run47107806750](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47107806750)
passes the fixed CPU installation, original predictor construction and separate
PIR Scope loading of all 90 finite F32 parameters. Raw-logit and probability
Values are accessible; **zero model forwards** ran. The
[receipt and next gates](../ppocrv6-paddle-reference-20261203/README.md#actual-constructorcensus-result)
separate this feasibility proof from still-pending full parameter equivalence,
producer-owned probe neutrality and the two-input numerical/decoded comparison.
No native replay, old Torch-reference regeneration, production/default/tolerance,
release or app-pin change. Next source preparation uses
`qual/ppocr-paddle-reference-execution-20261203` with the original stage/logit and
exact German text gates. The same GPU request remains provider-queued at the
last status read, with no device/operator evidence.

## PP-OCR confidence continuation — 3 December 2026

Main documentation integration PR280 is complete at
`9d7379e6c4c982c833f1e6e388e0eeaa337ba1ea`; its documentation-only push checks
passed. The earlier pending-PR280 instructions below are historical.

[PR281](https://github.com/CrispStrobe/CrispEmbed/pull/281) now has bounded tiny
CPU evidence for default-off original CTC mean recognition probability. Six
frozen model cases preserve original/OFF/ON text/logits/decisions with maximum
score error2.97601e-7 against unchanged1e-6. The original capture47040850801
remains failed at a later harness image-load control. The authenticated
[continuation47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823)
passes its mandatory gate and all three remaining controls using retained native
binaries; no rebuild or six-case replay. [Combined evidence and limitations](../ppocrv6-confidence-20261203/README.md).
PR281 passed65 exact-head check/workflow states after60 seconds of settling and
merged normally as `3296b68c72e3b61740fb3fce88f791d3a583568f`. Fetched main has
exactly qualified source tree `28c45d07ce509bb98cac7bfd5bf754be8ca38827` and
unchanged ggml. [Integration evidence](../ppocrv6-confidence-20261203/integration.json)
records all62 states across14 original push workflows green after settling.
The macOS capacity failure executed no steps; only that job was retried and
passed at the same source/profile, with original/recovery receipts retained.

The terminal [push PCS/fullstop receipt](pcs-main-3296-result.json) gives Q8,
registry-default and legacy post/pre/segmentation/casing67/67 each and6/6 exact
decoded. Legacy needed no deviations on this runner; historical AVX2/original
stored-weight losses remain unchanged. Fullstop reaches6/6 token-ID fixtures,
67/67 predictions and6/6 decoded under its existing case-insensitive contract.
Default/legacy content guards are strong; old Q8/fullstop direct fetches did not
capture actual runtime revision/hash. Preserve that limit without retroactive
identity claims.

[CI-only PR282](https://github.com/CrispStrobe/CrispEmbed/pull/282) adds relevant
main-push CTC unit coverage and freezes the same accepted PCS/fullstop bytes by
immutable revisions and streamed actual-file hashes before unchanged comparisons.
The [accepted identity evidence](pcs-gate-model-identities.json) proves equality
to the existing catalog/receipts. No production source, model generation, gold,
corpus, tolerance, resolver or legacy-loss-contract change. PR282 passed14
exact-head states after settling and merged normally as
`d53e496d3bc6072fe583bb36ba7eb93a65de64aa`. Its [new pinned main receipt](pcs-main-d53-result.json)
verifies all three actual revisions/content hashes/sizes, the verified registry
default, Intel8370C/x86_64/AVX2+AVX512F/GNU15.2.0 and strict Q8/default heads67/67
with6/6 EXACT decoded. Fullstop is reached and passes IDs6/6, predictions67/67
and decoded6/6 under the existing case-insensitive contract. Legacy is also RAW
exact on this runner, with its canonical negative boundary retained.
[All14 new states across3 push workflows](main-d53-verified.json) are green after
settling; production source/ggml match the earlier full source/qualification
proof exactly. Only final documentation admission remains. Do not
repeat the completed PPOCR model capture/retained-native controls. No release,
production default change, calibration or broader-tier/backend claim.

The same accepted GPU version1 remains queued at10:25:29 UTC, roughly9h51m after
submission. No device/build/operator/model result exists; admission is the
external blocker. Retain the singleton request and do not resubmit it.

## Earlier integration update — 3 December 2026

All four reviewed PRs are now merged with normal owner merges after their
exact-head checks and settling periods:

| PR | Reviewed head | Green check/workflow states | Main merge |
| --- | --- | ---: | --- |
|276, release/mobile|`f86dd1d73ecfcb8f50d05b02bd10cee5189f913b`|37|`fcb559310ee07055813fd80fe3afd45d94aa512a`|
|278, GPU diagnostic|`3402bc52a8c31bf31ddfc3596d66d1d985058844`|30|`2a4b6d170f4408cfb65d85bbf8730b2e66447e41`|
|277, roadmap/app/MoGe|`ad4eeef8f75da3307dd139d88a586e4e9e1d0adf`|2|`fa983beea3691f138bce455772df97365f8d640f`|
|279, PP-OCR|`f172faae997643420f546b40aaf492314e041c0c`|50|`7f7fb6a44ab7fe756615956581b52b884cdfca46`|

Main is fetched at `7f7fb6a44ab7fe756615956581b52b884cdfca46`.
Its production `src` tree remains
`4dda7e688744d099db0e8b7e9190eed5a86d48b4`, identical to the starting baseline.
Main verification is now green: [the verified receipt](main-verified.json)
records all 13 push workflows and one scheduled OCR regression successful,
with all 62 check/workflow states green at this exact source. The scheduled
[OCR run47026341965](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47026341965)
passes q8 and registry-default PCS post/pre/segmentation/casing67/67 each and
6/6 exact decoded text. Fullstop is reached and passes67/67 predictions,
6/6 exact token-ID fixtures and6/6 decoded cases under its existing
case-insensitive contract. This scheduled OCR execution is kept distinct from
the 13 push-triggered workflows. The original job-log hash and exact count lines
are retained; no completed model run was replayed for reporting.

The [earlier main admission snapshot](main-push-admission.json) remains historical.
[Final documentation PR280](https://github.com/CrispStrobe/CrispEmbed/pull/280)
can now complete its exact-head checks and normal owner merge. Fetch and verify
the resulting documentation-only main commit separately.

The substantive remaining qualification boundaries are the existing GPU provider
request, broader PP-OCR/confidence, physical mobile/app/device coverage, and
original-reference/native MoGe work. The same accepted GPU version1 was still
queued at04:27:48 UTC, nearly four hours after submission, with no device, build
or operator/model report. No duplicate request or new model execution was
submitted for integration reporting.

## Earlier admission checkpoint — 01:46 UTC

The remainder of this section and its JSON receipt preserve the earlier queued
states. The update above supersedes its open-PR merge instructions; those merges
are complete. Later check states must be read from the exact source's workflows.


The bounded qualification work is committed and pushed. PR276 (release/mobile)
and PR278 (GPU diagnostic/handoff) are merged. PR277 (this roadmap/app/MoGe
handoff) and PR279 (PP-OCR observers and gate repair) remain open while required
hosted jobs await runner admission. Queued jobs are not passed or waived.

[The read-only admission receipt](integration-admission.json), observed on
3 December at 01:46 UTC, freezes sources and actual check/run states. It predates
this documentation-only handoff commit; PR277 must be reviewed and checked at
its new exact head. At that snapshot there were no running repository workflows.
Later results must be read from the existing runs, not inferred from this file.

GitHub's [public status summary](https://www.githubstatus.com/api/v2/summary.json)
reported Actions operational during diagnosis. There is no established general
outage or proven account/quota cause. The precise observed blocker is hosted
runner admission: queued final jobs, without a new code or model failure.

Main at the snapshot is `fcb559310ee07055813fd80fe3afd45d94aa512a`.
Its Build47012421001, embedding-WASM47012421101 and Rust47012421008 workflows
remain queued. **Current main is not verified CI green.** Its production `src`
Git tree is `4dda7e688744d099db0e8b7e9190eed5a86d48b4`, identical to the frozen
baseline `bb0e7a7eb5d1315c9baa4941bd5e5a09415653b3`.

| PR | Reviewed head | Actual integration state |
| --- | --- | --- |
| [276](https://github.com/CrispStrobe/CrispEmbed/pull/276) | `f86dd1d73ecfcb8f50d05b02bd10cee5189f913b` | 37 checks/workflow states green after settling; merged as `fcb559310ee07055813fd80fe3afd45d94aa512a` |
| [278](https://github.com/CrispStrobe/CrispEmbed/pull/278) | `3402bc52a8c31bf31ddfc3596d66d1d985058844` | 30 green after settling; merged as `2a4b6d170f4408cfb65d85bbf8730b2e66447e41` |
| [279](https://github.com/CrispStrobe/CrispEmbed/pull/279) | `f172faae997643420f546b40aaf492314e041c0c` | Native platform builds, WASM, contracts and controls passed; final Build result in existing run47011304894 still queued at the snapshot |
| [277](https://github.com/CrispStrobe/CrispEmbed/pull/277) | `82ea0236414b133a662adc41b22d582e0f15a538` before this handoff | Secret scan47012501427 queued; new documentation head needs its own exact-head check |

## Completed evidence

- **Release and app:** all 16 v0.17.21 payload identities are accounted for.
  Actual shipped Linux/macOS/Windows C API consumers pass PCS67/67 across all
  four heads and decoded6/6. CrispSorter's existing eight-asset lock already
  matches v0.17.21. Its actual pinned app modules pass21/21 retained controls,
  including install/link, a384-dimension/nonzero embedding, exact per-model
  licence consent and both OCR cases with CER0. This does not qualify the full
  UI, embedding numerical parity, CUDA or browser execution.
  [Release/SDK receipt](../release-mobile-20261203/qualification.json),
  [actual app report](../../../tests/results/releases/crispsorter-01721-consumer-20261203.json).
- **Standalone Arabic SDKs:** iOS Simulator and Android emulator execute the
  complete existing synthetic ABI3 contract and separately linked consumers
  of the extracted SDKs. iOS devicearm64 and Androidarm64-v8a are build-only.
  The initial iOS launch failure and Android missing-NDK-notice boundary are
  preserved; corrected SDK archives remain remote with90-day retention.
  No model/database is bundled and no runtime release was created.
- **PP-OCRv6:** successful [47008561846](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47008561846)
  at `2a272f8eceecf77a1e995eb5de5f00f43206c024` proves scalar/accepted-graph
  original/OFF/ON neutrality, exact German decoding and the repaired routine
  tiny graph gate at cosine0.999998838, unchanged floor0.9999. Complete stage
  errors and magnitudes are retained. Production-default64 pages give authored
  CER/WER0 and receipt CER0.022113/WER0.171429, including actual decoded errors.
  Recognition confidence remains-1; the original CTC diagnostic comparison is
  not calibrated production confidence. The backbone reference is the declared
  Torch mirror, not an independent full Paddle execution.
  [Full evidence and retained failures](../ppocrv6-qualification-20261203/README.md).
- **MoGe-3:** pinned third-party ViT-L depth inference executes on actual Apple
  MPS at the checkpoint-supported1,200-token lower budget, FP32,256×192,
  zero/one/three sparse refinement steps; all569 depth tensors load strictly.
  Depth/points/masks/cameras, source/checkpoint/input hashes and observed memory
  and timings are retained. Raw ZIPs are authenticated and retained90days.
  This is bounded M0 execution, not native ggml, original Microsoft parity,
  invalid-support coverage or reconstruction-quality proof.
  [Supported-profile report](../../../tests/results/moge3/apple-supported-profile-20261203.json),
  [M0–M5 plan](../../moge3.md).
- **Source/dispatch controls:** the app, MoGe and PP workers reject execution
  outside their declared hosted boundary before heavy work. Removing only each
  admission block restores the successfully executed source exactly. The PP
  generic-permission CI failure is preserved and repaired with a separately
  closed read-only job; existing extractor controls28/28 and4/4 plus four new
  routing/admission controls pass. No model/build replay was performed for
  admission or workflow corrections. No existing guard, tolerance or gold was
  weakened.

Runtime sources, app pins, model defaults, version/tag and model publication
are unchanged by these qualification lanes. All builds and model execution were
hosted. Large models, arrays and SDKs remain remote; small reports are in Git.

## Earlier remaining work and safe resumption — current entry supersedes completed merges

1. PR276–279 are merged and source7f7fb6a44 has passed main verification.
   Review PR280's final documentation-only head and run the unchanged exact-head
   helper with that full SHA. Merge normally only after it reports green,
   including its settling period. Then fetch main and inspect the resulting
   documentation push. Do not waive queued checks or repeat model calls to
   refresh a checkpoint. No `ci:full`, force push, release or app repin is needed.

   ```sh
   python3 tools/ci/wait_required_checks.py --pr 280 --sha <reviewed-final-280-sha>
   gh pr merge 280 --merge --match-head-commit <reviewed-final-280-sha>
   ```

2. **GPU external blocker:** retain the one accepted private Kaggle version1,
   producer `d54395596d980e6dd2913ed9f12498cde217128d`. The last bounded provider
   observation at04:27:48 UTC was queued, without device allocation or a model
   report. Retrieve only that attempt's small source-bound summary and needed
   scheduler lines when terminal. Do not submit a duplicate. The exact CPU
   operator is not yet identified; no placement correction exists. A subsequent
   justified default-off candidate still requires ordinary/ID-driver neutrality,
   frozen three-document IDs/text/EOS/caps/confidence and resource/placement
   comparisons. Preserve OvisOCR2's residual and missing second-architecture
   boundaries. [GPU handoff](../lighton-norm-residency-20261203/README.md).
3. **PP-OCR:** broader pages/languages/backends, an independent Paddle-backbone
   reference, actual production recognition-confidence semantics and calibration
   remain separate work. Do not relabel detector scores or reuse the Torch
   reference as independent Paddle proof. Keep the successful source/reference
   bytes and all initial negative receipts.
4. **Mobile/app:** physical devices, Androidarm64 execution, full app UI, CUDA
   and browser execution remain unqualified. Persistent distribution of the
   new standalone SDKs is a separate publication step; current artifacts expire
   after90days. Preserve supplying notices and the no-bundled-database boundary.
5. **MoGe-3:** original Microsoft numerical comparison and a frozen geometry
   evaluation protocol remain open within M0. Then implement the documented
   native FP32 converter/dense graph, sparse CPU refinement/camera recovery,
   measured Metal acceleration and actual CrispMesh reconstruction comparison
   in M1–M5. Retain all support classes, topology and camera conventions; do not
   promote from plausible images, tensor cosine, file size or third-party MPS
   execution alone.

Keep work isolated, unrelated vendor work intact, heavyweight execution hosted,
and private environment/access continuity outside Git. Existing evidence should
be reused rather than rerun for reporting.
