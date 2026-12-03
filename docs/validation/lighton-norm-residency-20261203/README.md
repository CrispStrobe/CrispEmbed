# LightOn first GPU RMS placement attribution — 3 December 2026

The frozen readiness panel reported one CPU `RMS_NORM` for both LightOn2 and
LightOn3, but did not retain an operator-specific name. It does not establish
that this is the final decoder norm or that a weight is host-resident. Current
LightOn loads all weights on its selected backend. Attribute the actual first
CPU node before changing placement.

This first phase names vision-input, decoder-input and final RMS nodes without
changing graph arithmetic, weights, defaults or backend assignments. The current
branch generates these names in a build-owned overlay; production
`src/lightonocr.cpp` is byte-identical to main and ordinary targets are unchanged. The narrow
private Kaggle kernel compiles the pinned source with CUDA, authenticates the
existing inventory-table PNG and model hashes, then collects one eight-token
scheduler probe per engine. Full scheduler logs remain remote; the small report
records named CPU nodes, backend, IDs/text/confidences and resource observations.
This phase is diagnostic, not model-quality or speed qualification.

- LightOn2: `cstr/lightonocr-GGUF@f7c097777d5e971df3813e6b28a4ab5647553ffd`,
  `lightonocr-1b-q4_k.gguf`, SHA-256
  `c162d1af62d24db1228fcbc3344e8aa3b572361240a5be741c738014e994536f`.
- LightOn3: original `lightonai/LightOnOCR-3-1B` revision
  `23d544085c886bbdace647bcfab91203299417e2`, existing F16 converter/contract;
  expected GGUF SHA-256
  `6d51c59f2c5a74100cba608759e18328059650070051cf27e58fedb86628589c`.
- Inputs: the existing immutable prepared archive and PNG hashes in
  `tests/results/qwen35-ocr/ovisocr2-f16-quality.json`.
- Execution: `tools/ci-heavy/lighton_norm_residency.py submit-probe` through the
  existing `heavy-cpu.yml` transport. Submission is asynchronous. Separate
  `status` and `fetch` calls inspect the same kernel and fetch only its summary;
  stale-source results are rejected.

After the actual misplaced supported op is known, declare a default-off
placement candidate. Require genuine scheduler placement with no hidden CPU
operation; the same three frozen documents must retain generated IDs, decoded
text, EOS/cap behavior and confidence comparisons in paired OFF/ON CUDA arms.
Preserve CPU controls and original CUDA confidence drift. A node-count win or
component metric alone does not establish decoded quality or a default change.
No new default, release, OvisOCR2 adoption, model publication or consumer pin
follows from this diagnostic phase.


## Actual submission

[Hosted transport47003664517](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47003664517)
completed successfully and the provider accepted private kernel version1 from
source `d54395596d980e6dd2913ed9f12498cde217128d`. The rendered code hash,
small transport-artifact identity and explicit evidence limits are preserved in
[the submission receipt](../../../tests/results/ocr-gpu-readiness/lighton-norm-residency-submission-20261203.json).
No actual misplaced-op or model-quality result has yet returned. The redundant
status transport47004530070 was cancelled while queued after an existing standard
authenticated local provider client became usable for bounded metadata reads.
No model/build ran in that status transport and no second kernel was submitted.

Three source/transport controls pass without compilation or model imports:
production source remains byte-identical to main and the generated alias source
matches the original hosted producer byte-for-byte; the probe contains only the
two specified LightOn engines and eight-token calls; and the prepared ID driver
uses the existing test-only observation ABI. That
separate driver is prepared, not compiled/linked or qualified yet. The historical
readiness driver's missing ID fields are not treated as proof of ID equality.


## Instrumentation relocation

The original probe producer `d54395596` added five graph aliases in its isolated
source file. Its immutable source and submission remain preserved. To avoid
changing historical production-source guards, the current branch restores that
production file exactly and generates the same alias-bearing translation unit
with `tools/lighton_norm_alias_overlay.py`. Its source/hash must match the old
producer exactly, and it is linked explicitly before the unchanged static
archive only for this diagnostic. Normal builds/installations contain neither
the overlay nor the prepared ID driver. The existing probe is not repeated just
to relocate instrumentation. A genuine placement change still requires a
separate source-bound, default-off qualification; no old guard is re-pinned.


## Current execution boundary

At 01:08:10 UTC on 3 December the one accepted private T4 request remained
`queued` (submitted 00:34:10). Read-only provider code readback matches the
accepted rendered-code SHA exactly, and provider metadata requests GPU-enabled
NvidiaTeslaT4 execution. Those checks establish source/request identity, not an
allocated GPU, a successful build or an executed model. Current external blocker:
provider GPU admission. Keep the one accepted attempt; do not generate duplicate
captures or replace it with an unqualified CPU/mock result.

When the existing attempt finishes, fetch only its source-bound summary and
necessary scheduler lines. Identify the actual named CPU operator, then freeze
and execute the default-off candidate/ordinary-driver/ID-driver OFF/ON protocol.
The prepared ID driver remains uncompiled/unlinked; CPU controls, actual generated
IDs/EOS/caps, confidence comparisons, zero CPU graph nodes and any speed claim
are pending. No placement/runtime fix has been implemented, no default changed,
and neither LightOn nor OvisOCR2 adoption is qualified by this preparation.

## OvisOCR2 residual assessment (existing evidence only)

The existing [precision receipt](../../../tests/results/qwen35-ocr/ovisocr2-gpu-precision.json)
is pinned to `26cd56a88165b098a5b3f5292b5b187178dfc167`. Both its T4 and P100
requests were actually served Tesla T4/compute75. Each of the three-case GPU
precision arms preserves IDs, text and stop status, but the confidence residual
is not closed:

| Arm | Maximum confidence absolute drift vs frozen CPU |
| --- | ---: |
| GPU baseline | 0.001491010 |
| GPU F32 vision | 0.001491010 |
| GPU F32 decoder | 0.001109123 |
| GPU F32 vision + decoder | 0.001109123 |
| That receipt's ggml CPU arm | 0.000067831 |

These are retained-panel measurements, not new execution at current source.
Do not substitute a different historical CPU panel's smaller drift figure.
F32 decoder matrices reduce the residual without a decoded benefit on these
cases. Per-op decoder residual attribution, independent second-architecture
execution, Metal/Vulkan qualification and a separate default decision remain.
Device-side selection also needs its own declared IDs/text/stops/confidence
comparison. This lane starts no additional Ovis GPU workload while the single
LightOn probe awaits admission and changes no Ovis/default/precision setting.

A future zero-CPU-node result applies only to the scheduled ggml graphs. Existing
host image preparation, projector preparation and token/confidence selection
must still be reported; a graph-node count cannot establish end-to-end GPU-only
execution or decoded quality.
