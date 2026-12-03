# PP-OCRv6 portable CPU qualification — 3 December 2026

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
   normalized CER≤0.1 is the existing portfolio budget. Also report WER, exact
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


## Routine tiny graph-gold reader correction (source prepared)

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
The current corrected hosted run must first return actual graph evidence; any
new reader integration execution will be bounded to that newly changed gate,
without regenerating references or replaying already qualified page/line arms.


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
are preserved separately. Newly aligned line/graph and unrun page phases remain
to execute; full-page production calls keep the unchanged default64 bucketing.
