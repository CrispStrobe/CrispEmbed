# PP-OCRv6 portable CPU qualification — 3 December 2026

## Whole-page usage

The detector finds text regions on a page. CrispEmbed rectifies the crops,
applies optional line orientation, runs the recognizer in batches, and assembles
the regions in reading order. To select the tested tiny pair explicitly:

```sh
crispembed --ocr-pipeline page.png --ocr-engine ppocrv6 \
  --ocr-det ppocrv6-tiny-det --ocr-rec ppocrv6-tiny-rec --auto-download
```

For PDFs, the caller renders a page image for each OCR invocation. Structured
table and multi-column layout analysis are separate from recognizing the crops.
The CLI and server select the small pair when PP-OCRv6 is requested without
model names.

The December follow-up makes detection and cropping use the same page pixels
and binds each stage to its requested detector, recognizer, and orientation
models. A failed stage reports a diagnostic to the pipeline so a configured
fallback can run. A successful detector pass with zero text regions remains a
valid empty result.

The [whole-page replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50047566190)
passed at `b02fe112` with the production-default Q8-head recognizer. The
three-line page matched exactly across three detected regions. The receipt
retained 42 regions and 2.21% character error.
The [ordered-stage replay](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50047877615)
also passed at `a47dc32d`. A three-stage chain used a valid recognizer, a
missing recognizer, and the valid recognizer again. The middle stage produced
zero text and the last stage recovered the exact original page text.

The two whole-page cases and ordered-stage recovery also passed on Kaggle CPU
at `dbd5bffd85a43a9d68dbf2b7234553ecf7a163a1`, using two inference threads and the
pinned tiny F16 detector and Q8-head recognizer. The three-line page had three
regions and 0% character error (1.42 s). The receipt had 42 regions and 2.21%
character error (5.08 s). Recovery returned the exact baseline text (3.23 s).
The Kaggle run covered page inference and stage recovery.

## Original qualification

This bounded lane continues the 24 November tiny stride and Vulkan crop fixes.
It does not repeat those Windows GPU measurements. Production PCS, OCR weights,
defaults, original activation archives and existing quality scorers are unchanged.

## Declared protocol

The hosted driver is `tools/ci-heavy/ppocrv6_qualification.py`, dispatched through
`heavy-cpu.yml` with portable CPU, two build/inference threads and an isolated
lane. All compilation, model execution and reference generation run on hosted CI.

1. Authenticate the tiny official safetensors/config/inference dictionary and
   F32/Q8-head recognizer/tiny detector GGUFs against full immutable revisions
   and SHA-256 values declared in the driver before model execution.
2. Regenerate a new tiny activation archive using the existing torch reference
   dumper with the official `[2,1]` strides. Preserve old references. This dumper
   mirrors the official safetensor equations; it is not an independent full
   Paddle-backbone execution.
3. Build the production driver and explicitly selected test-only observer with
   exported compile commands. Require original versus observer OFF and OFF/ON
   decoded bytes and all existing diff reports to agree before using traces.
   Graph-debug OFF/ON must also retain decoded output.
4. Capture actual scalar/graph stage arrays and logits; compare dimensions,
   finite values, norms, maximum absolute errors, RMS and cosine to the new
   archive. Existing stage cosine0.999 and graph-logit0.9999 floors remain.
   The existing generated German long line must decode exactly through native
   and original Paddle CTC decoding of the observed probabilities.
5. Execute the unmodified pinned Paddle `BaseRecLabelDecode` and `CTCLabelDecode`
   classes on NumPy probability inputs. Record the mean selected CTC probability
   from source and native logits. This is diagnostic recognition confidence,
   not a calibration claim or a new production API.
6. Run the production orchestrator, detector-to-crop-to-recognizer, on a frozen
   three-line page authored from the existing line fixture and the existing
   manually transcribed Commons example receipt. Gold is fixed before outputs;
   casefolded, whitespace-collapsed CER≤0.1 uses the existing portfolio
   numerical budget with punctuation retained. This is stricter normalization
   than the portfolio scorer; its result is reported separately. Also report WER, exact
   text, region counts and each confidence's provenance. Any failure exits
   nonzero after retaining the actual report.

## Confidence boundary

The current PP-OCRv6 batch recognizer returns text only. Production
`rec_confidence` is explicitly unavailable (`-1`); the legacy confidence is the
separate detector score. The qualification driver checks this distinction on
actual page results. It must not relabel detector confidence as recognition
confidence or claim calibrated probabilities.

## Artifacts and status

The hosted run retains source/config/corpus identities, original stdout/stderr,
compile commands, regenerated reference and native F32 arrays for90 days. Large
payloads stay remote; only needed reports/logs are imported. Failed initial
attempts and every negative quality boundary remain preserved. No alias,
release, default promotion or cross-platform qualification follows from a
source-only preparation or a partial component result.

Initial [run47003895940](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47003895940)
at `1828df283e97ca742cf19e7fa3fadcfb267bfbfb` authenticated inputs and generated
the corrected activation archive (9,989,280 bytes, SHA-256
`d18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25`).
It then stopped before native inference because the test driver lacked the
`ggml/examples` include directory for `stb_image.h`. The original compiler
output and partial report remain preserved in artifact15670339015, ZIP SHA-256
`37bdf2b584414fbe3f285a86bef774e4c6e11f230c8eb7c68a15e1c98c7d1afb`.
The correction only supplies that test include directory; the next attempt
requires read-only artifact access and reuses the authenticated existing archive
without another reference-model execution. Production sources, inputs, gold,
normalization and budgets remain unchanged.


## Routine tiny graph-gold reader correction

The old CPU reader supplied `FORCE_CPU=1` without `BATCH_GRAPH=1`; current
`pp_graph_enabled()` therefore selected the scalar path. The accepted tiny
full-logits graph also returns before production's legacy final-logits diff
report, so parsing a `logits cos=` line cannot prove that path ran.

The tiny reader now selects the explicitly built excluded observer, enables the
actual CPU graph with `FORCE_CPU=1`, `BATCH_GRAPH=1`, `GRAPH_ACCEPT=1`, and graph
debug telemetry, and requires the `tokens=... classes=...` accepted-logits graph
record plus complete captured logits. It authenticates the exact F32 model,
image and corrected-reference hashes, measures those actual logits, retains the
existing0.9999 graph-logit budget, and requires the existing German line text
exactly. No production hook or arithmetic is changed. Tiny's older unsupported
Arabic/16-tensor reference remains historical; the new declared fixture uses
`PP-OCRv6_tiny_rec-long-line-ref-20261203.gguf`. This is a CPU-only proof;
other tiers' historical reader behavior and Metal are not newly qualified.

The routine reader requires the test-only observer target and authenticated
reference file. Source preparation alone is not routine-gate qualification.
The terminal hosted run below supplies that actual graph evidence and routine
reader integration result without regenerating the reference.


Corrected [run47004916499](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47004916499)
at `3463728f89909f8fdc26bcb47a288fea87931032` authenticated the model inputs but
stopped before configure/native inference on a401 from artifact blob storage.
The original report is retained. The transport correction handles the GitHub
redirect explicitly and sends the separately signed HTTPS blob request without
the GitHub Authorization header; artifact/ZIP/reference hashes stay exact.
Bounded controls reject plain HTTP and assert no Authorization on the blob
request. No additional permission or original reference generation is needed.
The next hosted attempt also executes the newly corrected tiny gold reader
against the same already built observer, without another build or broad sweep.


[Run47006860314](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006860314)
authenticated/reused the reference, compiled/linked both drivers, and executed
the default-bucket scalar controls. Original/observer OFF/ON decoded bytes and
existing diff reports were exact; all produced the correct German line. It then
stopped on a valid input inventory assertion: the source reference is natural
width852 (122,688 input floats), while the production default64 bucket gives
width896 (129,024 floats). The first differing boundary is input geometry;
flattened arrays with different padded widths cannot establish operator error.
Graph and page phases were not reached. Original raw files/report stay retained.

The line-stage and routine tiny gold-reader diagnostics now select the existing
`CRISPEMBED_PPOCRV6_WIDTH_BUCKET=0` control to match the unchanged official-source
width852 archive. This is input alignment, not an archive, arithmetic, gold or
budget change. Already collected default-bucket64 scalar text/neutrality controls
are preserved separately. That aligned line/graph and page execution subsequently passed in the terminal
run below; full-page production calls kept unchanged default64 bucketing.


## Terminal qualification and remaining scope

[Run47008561846](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47008561846)
succeeded at `2a272f8eceecf77a1e995eb5de5f00f43206c024`. The
[complete bounded report](qualified-report.json) retains immutable model,
source, corpus and original decoder identities, decoded outputs and per-stage
magnitudes. The [artifact receipt](qualified-receipt.json) identifies the retained
25,213,148-byte archive (artifact15673945462), including original stdout/stderr,
compile commands, configuration, source reference and native F32 arrays. Its
GitHub archive digest is
`cb07091025e49de49d76441b99784a7d90deff8b46bf0e9aff49f1b8732ea6f4`;
retention expires3 March2027. Large arrays remain remote.

Both aligned scalar and actual accepted graph arms proved original-driver versus
observer OFF and OFF/ON decoded bytes and all pre-existing diff reports exact;
graph-debug OFF/ON also preserved decoded output. Complete852-wide inputs differ
by at most1.19209e-7. The first captured convolution preactivation differs by at
most3.05176e-5. Every captured stage passes the unchanged0.999 cosine floor.

| Arm | Complete logits | Cosine | Max absolute error | RMS | Native and original CTC text |
| --- | ---: | ---: | ---: | ---: | --- |
| Scalar | 732,036 | 0.999998998695 | 0.1088523865 | 0.0147941460 | Exact German line |
| Accepted graph | 732,036 | 0.999998838259 | 0.1511783600 | 0.0151784526 | Exact German line |

Both exceed the unchanged0.9999 logits floor. The repaired routine reader also
returned0 and explicitly reported `accepted_graph=1`, cosine0.999998838 and the
exact line. The successful command, using the build/model/reference directories
already prepared by the hosted helper, is:

```sh
python tests/test_ppocrv6_graph_gold.py \
  --build-dir "$HEAVY_SCRATCH/build" \
  --model-dir "$HEAVY_SCRATCH/recognizer" \
  --ref-dir "$HEAVY_OUT" --backend cpu --variants tiny --require
```

The reader sets the aligned width control internally. This proves the newly
corrected tiny gate exercises actual graph logits; old scalar-reader results,
small/medium tiers and Metal remain separate boundaries.

Full-page calls retain production default64, detector-to-crop-to-recognizer and
existing heuristic orientation, with no supplied orientation-classifier model.

| Frozen page | Regions | Exact text | CER | WER |
| --- | ---: | --- | ---: | ---: |
| Authored three repeats of the German line | 3 | Yes | 0 | 0 |
| Commons example receipt, existing manual transcription | 42 | No | 0.0221130221 | 0.1714285714 |

Both pass the declared0.1 CER budget. Receipt errors remain visible in the report:
`2ty`, a missing quantity, `ToLal`, punctuation and spacing differences. The
receipt result is a two-page bounded qualification, not exact receipt decoding,
new table-layout or broad document/language coverage.

Production recognition confidence is `-1` for all45 regions. Detector scores are
recorded separately. Executing unchanged original Paddle CTC decoder classes on
matched logits gives reference confidence0.9901039004, scalar0.9901646972
(absolute difference6.07967e-5), and graph0.9901450872 (difference4.11868e-5).
These values qualify the diagnostic decoding comparison only; production
recognition confidence and calibration remain unavailable. A full independent
original Paddle-backbone execution remains outside this Torch-mirror reference
proof. No production arithmetic, model, gold, default or release was changed.


The hosted CPU was AMD EPYC7763 (Linux/X64, no AVX512F); the retained CMake cache
records portable AVX/AVX2 enabled, AVX512 and native tuning disabled, and the
`/usr/bin/c++` compiler with GCC15 tool companions. Exact compile commands and
original configure output remain in the artifact. A bounded post-run range
retrieval recovered build-mode/cache metadata and some small original outputs,
then encountered blob-service503, `Egress is over the account limit`. Retrieval
stopped; this did not affect the completed hosted result. The public bounded
report came from the job log; its SHA and the GitHub archive digest are indexed
in the receipt. No model execution or artifact regeneration followed.

## Final admission-only guard

The hosted helper now rejects execution unless `GITHUB_ACTIONS=true`,
`RUNNER_ENVIRONMENT=github-hosted`, and
`GITHUB_REPOSITORY=CrispStrobe/CrispEmbed` before importing NumPy or any heavy
package, creating outputs, downloading, configuring or building. Three bounded
rejection controls used invalid output locations and individually changed each
required identity. All rejected with the explicit admission error before heavy
imports or side effects. The [control receipt](hosted-guard-control.json) records
source hashes: removing only this guard reconstructs the successfully qualified
`2a272f8eceecf77a1e995eb5de5f00f43206c024` worker byte for byte. No model or build
replay was performed for this admission-only change.


## Model-free CI routing failure and transport-only repair

[Model-free controls47010339508](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47010339508)
at `564e50034bd96389a5542f7d3b981788c4db893a` actually failed one of28 unchanged
extractor controls: `test_current_workflow_routes_only_exact_selector_to_separate_permissions`
rejected `actions: read` in the ordinary job. The initial workflow had placed
read-only artifact permissions and a conditionally exposed token in that generic
job; its existing security guard correctly rejected the broadened boundary.

The repair restores ordinary permissions/token behavior, excludes the exact
PP-OCR selector from the generic job and appends a separately closed job after
the existing guarded spans. Only that fixed Ubuntu/portable job has
contents/actions read, and only its exact helper step receives the token.
Checkout does not persist credentials; there are no HF/Kaggle secrets. Empty
args/pip and the default runner/mode are checked before checkout. Dependencies
are the fixed four already used by the successful qualification; no arbitrary
package or argument inputs are accepted. Its future invocation therefore omits
`-f pip=...`; the job supplies its fixed packages. This job was not dispatched
to replay completed qualification.

The [failure and control receipt](closed-workflow-control.json) preserves the
actual failure/log digest and unchanged worker hash. Existing extraction controls
pass28/28 and4/4; four new stdlib routing controls pass, including executing the
actual admission shell against valid inputs and four individual invalid
overrides. The original security tests and hosted worker remain unchanged.
This is a workflow transport/admission repair with no new reference, native
build, inference or model-result claim. Successful run47008561846 remains the
source of decoded and numerical qualification evidence.
