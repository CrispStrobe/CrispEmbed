# PP-OCRv6 original CTC probability — default-off preparation

Status: **passed for the declared bounded portable CPU tiny scope**. The six
positive cases from the still-failed ef14 producer and the three successful
retained-native continuation controls are bound by [qualification.json](qualification.json).
[Continuation47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823)
completed both jobs successfully at reviewed e6. Independent aggregate review
passed. PR281 passed all65 exact-head check/workflow states after60 seconds
of settling and merged normally as `3296b68c72e3b61740fb3fce88f791d3a583568f`.
Merged source3296 passed all62 states across14 push workflows after settling;
[integration receipt](integration.json). The CI-only follow-up PR282 also merged
and its pinned main push passed;
[actual immutable identities/counts](../qualification-20261203/pcs-main-d53-result.json).
The feature stays default off, without a release/calibration claim.
This continues the [qualified tiny
CPU line/two-page result](../ppocrv6-qualification-20261203/README.md). Its retained
failures, corrected source archive and successful run47008561846 remain intact.

## Semantics and scope

The pinned original PaddleOCR revision is
`dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`:

- [`rec_postprocess.py`](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/postprocess/rec_postprocess.py),
  SHA `a5e5376514991656f7c7977f4a51ac61224ca6939f8ba41bc18e32ce9d15c872`:
  the unchanged `BaseRecLabelDecode` and `CTCLabelDecode` select argmax IDs,
  suppress consecutive raw repeats before removing blank0, then take the
  arithmetic mean of the selected probabilities. Empty selection returns0.
- [`rec_ctc_head.py`](https://github.com/PaddlePaddle/PaddleOCR/blob/dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf/ppocr/modeling/heads/rec_ctc_head.py),
  SHA `a6465dba3f4f726b419a7478a8aef7ee82d492422c0457dfb1a70cc94d8e19aa`:
  evaluation supplies class softmax probabilities; the decoder does not apply
  softmax to arbitrary logits itself.

The implementation observes the existing native decisions and computes stable
selected softmax probability without modifying logits, argmax or text emission.
Only emitted CTC vocabulary units contribute. This is neither a detector score,
a calibrated correctness probability, UTF-8-byte confidence nor guaranteed
Unicode-character alignment. `char_conf` stays empty.

Existing internal recognizer signatures remain wrappers with null probability
targets, disabling row scans and exponential work. Optional internal entry
points accept per-call means; batch outputs retain caller order after width
sorting. Blank-only valid output scores0. Invalid, nonfinite, unsupported,
uncopied or truncated results remain unavailable(-1); each call resets targets.
There is no last-call confidence getter shared across batch members.

`CRISPEMBED_PPOCRV6_REC_CONFIDENCE` uses `core_env::on()` and is default off.
The orchestrator changes only `rec_confidence` when enabled. Box geometry,
detector score, legacy `confidence`, routing, acceptance thresholds, text and
character-confidence buffers retain their existing behavior. No public
installed header, structure layout, binding, version or app/model pin changes.
`src/ppocrv6_ocr.h` is internal. This unreleased source change does not run the
release/tag procedure; any future runtime release is separate.

## Frozen protocol before observing new outputs

Baseline is main `9d7379e6c4c982c833f1e6e388e0eeaa337ba1ea` (production PP-OCR
sources unchanged from the successful qualification). Freeze final candidate
SHA and all source/test/helper hashes before execution. Use the same portable
Release CPU profile, two build/inference threads, export compile commands,
BLAS/OpenMP/native tuning/CUDA/Metal/Vulkan off, AVX2 on. All compilation,
model-free native tests, numeric imports and model work run on GitHub-hosted CI;
no local build or model execution is admitted.

Use the exact immutable F32/Q8-head recognizer, tiny detector, source dictionary,
line and two pages declared in
`docs/validation/ppocrv6-qualification-20261203/qualified-report.json` and the
existing corrected archive SHA
`d18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25`
from qualified90-day artifact15673945462 (ZIP SHA
`cb07091025e49de49d76441b99784a7d90deff8b46bf0e9aff49f1b8732ea6f4`,
25,213,148 bytes, expires3 March2027). Authenticate the existing archive; do not
regenerate reference/model artifacts. Source line diagnostics retain852-wide
`WIDTH_BUCKET=0`; production full-page calls retain default64.

1. Hosted model-free compilation first: explicitly build the excluded
   `test-ppocrv6-ctc-probability` target. Run its blank/repeat/tie/extreme/nonfinite/
   unsupported/null-target/stale-result controls. Its `--array FILE CLASSES VOCAB`
   mode reports the actual production helper's selected IDs/probabilities/mean.
   Run stdlib manifest/neutrality/observer controls and small-array comparisons
   against the unchanged original decoder. Do not infer native qualification
   from source parsing or prepared controls.
2. Build baseline and candidate once each under identical declared flags.
   Retain original driver versus its observer OFF/ON controls, then compare
   original versus candidate OFF versus candidate ON. Require all existing line
   head dumps and diff reports exact and all decoded output exact before trace
   interpretation. For pages, text/order/counts/boxes/detector/legacy confidence
   must agree byte for byte; only the declared new `rec_confidence` may change.
   Compare the candidate plain driver with confidence observer OFF/ON too.
3. Run scalar and actual accepted graph line arms. Retain the existing stage
   cosine0.999 and logits0.9999 floors, exact German line, and the repaired
   routine tiny actual-graph gold gate. Existing budgets/gold stay unchanged.
4. Full-page production uses F16 tiny detector and Q8-head recognizer, existing
   heuristic orientation and unchanged default64: exactly3 authored regions
   and42 receipt regions,45 total per scalar/fused variant, with historical scalar decoded outputs/CER/WER
   preserved (authored0/0; receipt0.0221130221/0.1714285714). No new filtering.
5. The build-owned confidence observer captures every actual timestep/best/
   emitted decision at all four existing decode sites. Each width-sorted member
   has a caller-index scope. Exclusive-create `caller-%06d.logits.f32` files
   prevent overwriting earlier crops; `panels.tsv` records caller/branch/token/
   class dimensions. Exactly one complete panel and decision inventory must
   correspond to every returned region:3+42 distinct page panels in EACH of the
   scalar and separately declared fused variants (90 page panels per arm). Reject
   duplicates, missing/unindexed files, nonfinite arrays, wrong dimensions and
   incomplete/repeated timesteps. Record exact F32 SHA/size, branch and caller
   index. Arrays stay remote; import only bounded manifests/error reports.
6. Run unchanged original CTC classes on softmax of those SAME native panels.
   Actual native raw argmax IDs, emitted selection and retained timesteps/IDs
   must agree exactly. Native decoded text must equal original-decoder text.
   **Every** returned line/crop score must differ by at most1e-6 absolute;
   this is a maximum-per-score gate, not MAE-only. Report score MAE/max and each
   panel's score error, per-emission MAE/max and retained IDs/timesteps. The
   C++ array observer must also meet1e-6 max per-emission error. Cross-backbone
   reference-confidence differences remain separate measurements, not this
   same-logit gate. No calibration or generic accuracy claim follows.
7. Add bounded actual batch API controls on the frozen line pixels: mixed-width
   order, repeated equal-width members, full/truncated/uncopied outputs, null/
   invalid calls and stale sentinel reset. Compare against paired existing
   legacy outputs; do not weaken text/quality gates or label synthetic controls
   as new corpus qualification.

Prepared comparator (hosted only), after the five execution controls return0:

```sh
python tools/ci-heavy/ppocrv6_confidence_compare.py \
  --original original.stdout --off new-off.stdout --on new-on.stdout \
  --panels new-observer-panels --regions 42 \
  --decoder original-ctc-source.py --dictionary inference.yml \
  --array-reader build/test-ppocrv6-ctc-probability --output receipt-parity.json
```

Run separately with regions1 for each line arm and3 for the authored page.
Source/transport/observer controls, original stdout/stderr, compiler/CPU identity,
compile commands and all negative phases must remain retained. The separate closed
`ppocrv6-confidence.yml` workflow is prepared; existing `heavy-cpu.yml` and
historical security guards are unchanged. This section records the pre-execution protocol; actual runs and pending continuation are recorded below.


## Concrete hosted recipe prepared for review

At initial preparation, before the actual runs recorded below, the separate workflow ran only standalone
model-free C++/stdlib/synthetic-array controls on PR events. Its model job requires
explicit `workflow_dispatch`, `capture=true`, and `reviewed_sha` exactly matching
the checked-out commit, checked before checkout/packages and again before heavy
imports. The fixed Ubuntu/portable job has no user package/argument inputs or
repository secrets; only the exact worker step receives an actions-read token.
Both original and candidate builds run sequentially, two threads each. Compiler,
CPU, CMake flags, submodule identity and compile commands are retained.

Historical initial model-free recipe (already superseded by actual successful
run47039517377; do not redispatch for this checkpoint):

```sh
gh workflow run ppocrv6-confidence.yml --ref qual/ppocr-confidence-20261203   -f capture=false
```

Historical initial full-capture recipe (already executed as failed
run47040850801; do not replay its six completed model cases):

```sh
gh workflow run ppocrv6-confidence.yml --ref qual/ppocr-confidence-20261203   -f capture=true -f reviewed_sha=REVIEWED_FULL_COMMIT_SHA
```

The original production sources/CMake/driver come from frozen9d7379e6c. Its
excluded observer generator alone is replaced with the declared build-owned
unique-panel overlay; original production bytes remain unchanged and the exact
test overlay delta is recorded. Original plain/observer OFF/ON output/report
neutrality is required, followed by candidate confidence-OFF and confidence-ON
plain/observer OFF/ON controls. Each case thus has nine bounded executions;
actual graph line also preserves debug OFF/ON decoded output. Every array and
native decision file must match original/newOFF/newON exactly before numerical
interpretation. Large arrays and raw logs stay in90-day remote artifacts.

`ppocrv6_confidence_qualification.py` executes that exact recipe, authenticates the
existing reference, preserves both line arms and two pages, runs the unchanged
routine tiny graph-gold, and retains per-caller index/parity reports. Source
archive generation, model conversion and original-backbone execution are absent.
The existing forced-CPU full-page profile preserves prior default64 pages;
actual panel branch names are reported. Separate paired mixed-width batch API
controls also run scalar and explicitly fused CPU paths and require fused
telemetry. These are batch behavior controls, not additional full-page or GPU
corpus qualification. Medium/small SVTR integration remains unqualified by this
tiny-model protocol even though its optional source observer is wired.

The model-free original-decoder arrays cover blank-only, blank-separated repeat,
first-index ties, extreme finite inputs, deterministic numeric arrays, explicit
space, `ä`, and multicodepoint vocabulary unit `xy`. The comparator rejects
duplicate/unexpected `CTC_MEAN` records and malformed decision row widths with
explicit diagnostics. Prepared tests have not run locally; only source parsing,
formatting and whitespace checks were performed under the memory restriction.


## Tightened preparation after source review

The reviewed line stage admission requires exactly the
prior frozen scalar15 and graph11 keys (including complete logits) before any
metrics. Missing or unexpected stages fail; no `continue` can omit a missing
capture. All three original/OFF/ON inventories are checked independently.

The explicitly separate `authored-three-lines-fused` and
`commons-example-receipt-fused` cases set existing diagnostic controls
`BATCH_GRAPH=1`, `GRAPH_ACCEPT=1`, `GRAPH_DEBUG=1`, `BENCH=1`, and
an existing `GRAPH_MAX_REGIONS=64` diagnostic alternate ONLY for the42-region
fused receipt. The3-region fused authored case and six-member batch controls
remain within the unchanged default8-region guard. The receipt alternate
prevents the existing default8-region performance fallback from silently turning
that diagnostic into scalar execution; it does not qualify or promote the
production default8 graph boundary and changes no default or quality threshold.
The original scalar42-region case leaves the default8 guard untouched.
Every plain/observer call must show actual `action=fused`. These cases retain
all45 additional complete panels, native decisions and maximum-per-score1e-6
same-logit parity, alongside the45 historical scalar-page panels. Fused text,
geometry, detector/legacy scores and arrays compare to the separately executed
original9d fused baseline; unchanged transcribed gold and CER≤0.1 also apply.
Historical scalar text/CER/WER remain exact to the preserved successful result;
a fused result never replaces that baseline. Any baseline/candidate failure
retains its original stdout/stderr and the failure report.

The batch behavior control now permutes the same six members/capacities while
preserving each width group's exact shape. It compares each returned mean back
to its original caller identity within1e-6, retains text/length/completion parity,
and requires distinguishable valid scores. It includes repeated widths,
truncation, invalid pixels, a valid-pixel/null-output uncopied slot, a synthetic
white crop, and stale/null-context resets. The synthetic crop supplies an order
control, not a new corpus-quality claim; no single-versus-fused numeric comparison
is used as the order oracle.

`protocol.json` now freezes the COMPLETE corpus SHA/gold/variant controls,
original/candidate source manifests, exact profiles, stage keys and authenticated
reference before the first configure/build or forward. Runtime child environments
strip inherited experimental switches and never receive the artifact token.
Only declared fixed controls are reintroduced. The manifest is not rewritten
with results; execution status remains in the separate final report.


Each frozen variant now records its complete declared runtime environment by
original/OFF/ON arm and an explicit graph-cap boundary. Fused authored retains
cap8; only fused receipt is labelled the existing cap64 diagnostic alternate,
with an explicit prohibition on default8 qualification or promotion.


## Retained native build boundary

After both builds succeed and before the first forward, the worker archives
only the declared original/candidate diagnostic executables and their
`ldd`-resolved dependencies owned by the corresponding build root. System
libraries, weights and full build caches are excluded. The separate
`diagnostic-native-manifest.json` records every file's relative loader path,
SHA-256 and size, each executable's owned runtime dependencies, and each compact
archive's SHA/size. Declared build-owned shared-library aliases are archived as
real authenticated file bytes, preserving loader names for restoration.
Original `ldd` stdout/stderr is retained too.

This post-build manifest is separate from the immutable pre-build
`protocol.json`. A later harness-only failure can authenticate and restore the
same executables and runtime library paths without an unchanged native rebuild.
Any such continuation still requires exact source/profile/weight/input guards;
the retained binaries do not waive qualification or permit model regeneration.

## Actual first capture and retained harness failures

[Model-free47039517377](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47039517377)
passed native edge controls, all7 manifest/admission controls and all6 original
CTC synthetic-array cases. Maximum score error5.98614e-8 and per-emission
error6.00750e-8 remain below the frozen1e-6 maxima. The [unit receipt](unit-receipt.json)
retains actual outputs, artifact identity and source.

[Capture47040850801](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47040850801)
at `ef14de1adea11ed1b75b87a801eb0836a65b2c88` passed its own model-free gate,
then completed all six declared native model cases before a trailing harness
failure. The [actual bounded result](capture-result.json) and
[artifact receipt](artifact-receipt.json) preserve that distinction.

| Actual completed case | Panels per original/OFF/ON arm | Maximum score error | Maximum emission error | CER / WER |
| --- | ---: | ---: | ---: | --- |
| Scalar line, exact15 stages | 1 | 1.70258e-10 | 2.38334e-7 | Exact German line |
| Accepted graph line, exact11 stages | 1 | 2.42126e-10 | 2.38166e-7 | Exact German line |
| Historical scalar authored page | 3 | 1.19583e-7 | 2.97863e-7 | 0 / 0 |
| Historical scalar receipt | 42 | 2.97600e-7 | 2.98149e-7 | 0.0221130 / 0.171429 |
| Fused authored, default cap8 | 3 | 5.99227e-8 | 2.38458e-7 | 0 / 0 |
| Fused receipt, diagnostic cap64 | 42 | 2.38565e-7 | 3.57767e-7 | 0.0221130 / 0.171429 |

Every completed case passed plain/observer OFF/ON output/report controls and
original/newOFF/newON logit, existing-head and actual timestep/ID/selection byte
neutrality before trace use. All92 panels per arm (90 page panels plus two line
panels) passed same-logit unchanged-original-decoder text and score comparison.
The existing reference cosine budgets and historical scalar decoded/metrics
passed unchanged. Fused receipt remains the explicit existing cap64 diagnostic
alternate, with no default8 graph or calibration promotion.

The run is nevertheless **failed**, not overall qualified: the new preservation
loop reused Python variable `line` for `ldd` output and overwrote the frozen image
Path. The trailing `batch-api-controls` received an ELF interpreter diagnostic
line as its image argument and returned3 during image loading, before its model
forward. Both stdout/stderr were empty; the exact original argv/status and hashes
remain in the artifact. Scalar/fused batch permutation controls and final routine
tiny graph-gold were not reached and remain pending.

Both native builds had already been preserved before any forwards. The
[exact native manifest](diagnostic-native-manifest.json), SHA
`4736a42132bdaf7eb403a67ce0cdb087282e00745c07bc6420791a08e7a029c4`, records:

- Original diagnostic archive11,300,794 bytes, SHA
  `07b47d2296b964a555780e591241abc12813435b9fc767bfae6cf9d9821c309b`.
- Candidate diagnostic archive16,555,168 bytes, SHA
  `68757dbf9874c8f053a598233035fa4381d4d62f4a2e538dc0927ce2f062ce93`.

The395,271,080-byte remote capture artifact15688623089 has SHA
`87a7fc13b74199e153053adb24cd013eb8ec9507712174746a59d9e6f4055df0`
and expires3 March2027. Full arrays/archives stay remote. Only small selected
reports/manifests were fetched by bounded ZIP byte ranges. Actual compiler was
GCC15.2.0, CMake4.5.1; the raw hardware receipt is hash indexed.

Separately, [PR static guards47039518934](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47039518934)
correctly rejected the model-free C++ test's missing `core_util::clean_exit`
entrypoint. The [failed guard receipt](static-guard-failure.json) preserves that
negative. The prepared correction adds only the required include/wrapper and
failure-exit helper; the guard is unchanged. The Python correction renames only
the dependency-loop variable. [Exact reverse-delta closure](harness-source-closure.json)
reconstructs both original ef14 files byte for byte and confirms every production,
scoring, native decoder driver and observer file unchanged. No model or build
replay followed these corrections.

The continuation authenticated retained native/archive/reference/input bytes
and executed **only** the three previously unrun trailing controls. It did not
repeat the six completed model cases or rebuild unchanged native sources. The
separate successful result below completes the declared qualification scope;
the original producer remains failed.


## Successful retained-native continuation

The separate closed workflow `ppocrv6-confidence-resume.yml` accepts only an
exact reviewed commit SHA, uses fixed Ubuntu and fixed reader packages, has its
own mandatory model-free native/manifest/original-decoder gate, and exposes a
read-only Actions token only to its exact continuation step. It does not configure
or rebuild a recognizer and does not replay the six completed model cases.
The mandatory standalone C++ unit compilation is model-free only.

`ppocrv6_confidence_resume.py` verifies original failed run47040850801 metadata
(source ef14, attempt1, workflow/event/repository and failed conclusion), exact
artifact15688623089 metadata,395,271,080-byte ZIP and SHA, native-manifest SHA,
candidate native archive SHA/size, and every restored executable/shared-library
SHA/size. It rejects duplicate ZIP/TAR entries, traversal, links, unexpected or
incomplete payloads. Runtime source/score/observer/routine files must retain their
exact ef14 hashes. Large archives remain in hosted execution; no local large
artifact download or build is required.

Only the immutable F32 recognizer at revision
`048985e2a4d59ba3cb3387c7b6580a6e8d11886d`, SHA
`68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04`,
is downloaded again for runtime input. Existing authenticated reference bytes
and candidate executables/runtime libraries come from the retained failed
capture. The line fixture is checked against SHA
`ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423`.
No original source model, detector, Q8 weights, converter or archive regeneration
is invoked. AVX2 CPU identity and restored loader dependencies are checked before
forwarding. A separate complete continuation manifest freezes all inputs and
fixed environments before the first previously unrun control.

The three permitted controls are scalar six-member paired batch permutation,
explicitly fused six-member paired batch permutation with actual fused telemetry,
and the unchanged routine tiny accepted-graph gold reader. Every raw output,
return code and restored native/reference bundle remains retained. The original
capture stays failed regardless of the continuation's eventual outcome.

Root approved and dispatched exactly one continuation at
`e6bc6072032db8bf6113ccfe607f7280b26bde6b` through workflow439220734:
[run47045893823](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47045893823).
The run/event/workflow/path/attempt1/source and artifact identities were
verified. Both its mandatory model-free gate and `resume` job completed with
SUCCESS. The [bounded result](resume-result.json), [authenticated protocol](resume-protocol.json)
and [receipt/SHA index](resume-receipt.json) retain actual outputs and native
identities. The run stayed immutably pinned to reviewed e6 despite intervening
documentation-only checkpoints.

The corrected primary capture worker also names and rechecks `line_image`
explicitly, in addition to renaming the dependency row. Its exact reverse-delta
closure to ef14 is retained, but this repaired full worker is not the continuation
entrypoint and must not be used to repeat completed model work.

The continuation workflow now registers through narrowly selected PR paths for
its own workflow/helper/test and the corrected standalone test wrapper. PR events
run model-free controls only; the `resume` job explicitly requires
`github.event_name == 'workflow_dispatch'` in addition to its mandatory gate and
exact reviewed-SHA admission.

Before any retained payload is fetched or forwarded, continuation source must
retain the producer's complete `src` Git tree
`28c45d07ce509bb98cac7bfd5bf754be8ca38827` and ggml gitlink
`3a27b6c665b191cb230be367db5c52d81dd3e2ac`, alongside individually pinned
scoring/observer/routine files. Both complete-tree identities are frozen in the
continuation protocol/result. This strengthens the no-rebuild source closure;
it does not relabel the failed producer as qualified.


The earlier runner-admission checkpoint at documentation head f9f72d3 recorded
the actual gate-success/resume-queued state while the singleton stayed alive.
That historical delay is resolved by the successful terminal result below.

## Final bounded result and integration

The continuation restored the exact candidate archive, native executable and
build-owned runtime-library hashes recorded in the failed producer's manifest.
It redownloaded only the immutable F32 runtime input and reused the exact retained
reference. No recognizer build, six-case replay or model/reference regeneration
occurred. Its mandatory gate passed native edges,7 manifest controls,6 retained
archive/source-closure controls and6 original CTC synthetic-array cases.

Both six-member scalar and explicitly fused batch controls returned0 and passed
legacy/new/permuted completion count4, text/length parity, score order,
truncation/invalid/uncopied sentinels, blank0 and stale/null-context reset.
Reported same-shape permutation score differences were0 for all six pairs in
each profile. Scalar full/narrow scores were0.988519490/0.955894172; fused scores
were0.988537788/0.955833495. These are separate matched-shape comparisons; the
scalar and fused values are not compared against the1e-6 order gate. The fused
control recorded three actual CPU width896/batch4 executions, tokens112 and
classes6906. Raw outputs are preserved under [resume-raw](resume-raw).

The unchanged routine tiny graph-gold returned0 with `accepted_graph=1`, logits
cosine0.999998838, max absolute0.15117836 and exact text:
`Die nächste Sitzung beginnt am Donnerstag um neun Uhr.` Its stderr was empty.
The frozen0.9999 cosine floor and exact decoded gate remain unchanged.

The final continuation artifact15692656430 is23,217,141 bytes, GitHub archive
SHA `506246cd3d805ca44d047685834d255456be3022e45fdf9647a484c022f73d18`,
expires3 March2027. Only small selected stdout/stderr/status/protocol receipts
were retrieved by ZIP byte ranges. The native manifest remained exactly SHA
`4736a42132bdaf7eb403a67ce0cdb087282e00745c07bc6420791a08e7a029c4`.
Every raw receipt's SHA/size is indexed in [resume-receipt.json](resume-receipt.json).

The aggregate combines six positive source-bound model cases with these three
successful previously unrun controls. Independent aggregate/release review
passed. PR281 subsequently completed exact-head checks and owner merge as
recorded below. Merged-source main and CI follow-up verification remain. No more
PPOCR model execution is needed for this declared scope.
The historical failed producer/static guard remain preserved, fused receipt
remains the cap64 diagnostic alternate, SVTR/other backends remain unqualified,
recognition probability remains uncalibrated vocabulary-unit confidence, and
no installed ABI/layout, version, app pin, default or release was changed.


## Integration — 3 December 2026

PR281 merged normally after the unchanged exact-head helper reported65 green
check/workflow states and completed its60-second settling period. Reviewed head
was `fd50a20b2070035121634983bf2454e75e7fc911`; merge commit is
`3296b68c72e3b61740fb3fce88f791d3a583568f`. Fetched main has exactly the
qualified `src` tree and ggml revision. Fourteen push workflows, including
[OCR regression47072183221](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47072183221),
passed all62 check/workflow states after60 seconds of settling. One macOS
counter job initially received no hosted runner; only that unexecuted job was
retried, at the same source/profile, and passed. The original failure and recovery
are retained. No completed model capture/rebuild was repeated to report integration.


## Main-push model-free coverage follow-up

The standalone CTC test is excluded from the ordinary build and ordinary
model-free target lists. Its dedicated workflow initially ran on PRs and
dispatches only. The bounded follow-up adds the same relevant paths on main
pushes, so the existing CTC edge/manifest/original-decoder controls also protect
relevant main updates. Main and explicit dispatch runs use unique concurrency
groups; superseded PR unit jobs can cancel. Model captures still require explicit
`workflow_dispatch` and `inputs.capture`. Runtime, native/reference sources,
permissions and quality gates are unchanged. This CI-only correction does not
repeat the six model cases or retained-native continuation. PR282 passed14
exact-head states after settling and merged normally as
`d53e496d3bc6072fe583bb36ba7eb93a65de64aa`. The automatic main-push CTC
model-free workflow47091960172 succeeded, proving the new coverage path.


## PCS/fullstop push result and input provenance

The terminal punct-parity job in main push47072183221 passes Q8,
registry-default mixed PCS and legacy PCS post/pre/segmentation/casing67/67
each and decoded6/6 EXACT. Legacy needed no recorded deviations on this runner;
its historical original-graph/AVX2 losses remain unchanged and unpromoted.
Fullstop is reached and passes token IDs6/6, predictions67/67 and decoded6/6
under its existing case-insensitive contract. Actual cos_min0.952923 and
max_abs3.2327 retain the existing0.90 floor. The
[raw-count/source/log-hash receipt](../qualification-20261203/pcs-main-3296-result.json)
keeps this terminal job distinct from all-main-workflow completion.

Default PCS used the immutable verified registry asset; the legacy contract
unconditionally checked its recorded content hash. The direct Q8/fullstop
downloads did not record an immutable revision or runtime hash. Their actual
counts are retained without retroactively authenticating the payloads. The
CI-only follow-up freezes exactly the existing accepted content bytes using
[registry/receipt and bounded Hub LFS identity evidence](../qualification-20261203/pcs-gate-model-identities.json),
streams and asserts each downloaded file's SHA before the unchanged comparisons,
and prints the immutable identities plus CPU/ISA/compiler information. It changes
no model artifact, reference, corpus, tolerance, default resolver, build profile
or legacy-loss contract. The completed pinned main push supplied its own
[actual identity/count receipt](../qualification-20261203/pcs-main-d53-result.json),
as recorded below.


## Pinned main verification complete

[Push47091960201](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47091960201)
at `d53e496d3bc6072fe583bb36ba7eb93a65de64aa` passed the unchanged PCS/fullstop
gates after all three actual downloaded files matched their accepted revision,
SHA and size. Q8, registry-default and legacy each report RAW67/67 across all four
heads and6/6 EXACT decoded. Legacy needed no deviations on this Intel8370C
runner; its original-graph/AVX2 negative boundary remains unpromoted. Fullstop
reaches6/6 token-ID fixtures,67/67 predictions and6/6 case-insensitive decoded,
with cos_min0.952923/max_abs3.2327 under its unchanged0.90 floor.

The [actual receipt](../qualification-20261203/pcs-main-d53-result.json) records
all three `PUNCT_MODEL_IDENTITY` lines, the verified default resolver, raw-log
SHA, GNU15.2.0, x86_64 IntelXeon8370C and reported AVX2/AVX512F support. This
new proof does not retroactively authenticate the earlier mutable fetch.
[All14 new check/workflow states across three push workflows](../qualification-20261203/main-d53-verified.json)
passed after settling. Production source/ggml remain byte-identical to the
qualified runtime and the earlier62-state/full14-push source verification.
Only documentation admission remains; no model replay, release or default change
is required.
