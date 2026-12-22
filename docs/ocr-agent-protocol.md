# OCR contribution and replay protocol

Use this for new ports, fixes, reference bakes, quantization and backend
work. Start with the [open lanes](../PLAN.md#ocr-work-lanes) and the
[measured portfolio](ocr-portfolio-status.md). Keep three questions
separate. Does native execution reproduce its pinned source? Is the
source itself accurate for the task? Does an alternative improve quality
at acceptable cost on the intended backend?

## Claim and handoff

1. Fetch main, read the [claims](../PLAN.md#ocr-claims), check relevant
   branches, PRs and active jobs, then choose one bounded model and variant.
   Use an isolated worktree. Record the base commit and ggml pin. Check
   existing artifact digests and avoid duplicate dispatches.
2. Add one claim row with a branch as owner, UTC date, exact paths or
   shared symbols, fixture prefix, next check and stop condition. Publish
   the claim to main through the repository's authorized workflow before
   starting. Fetch again and reconcile any race. A private branch alone
   cannot reserve a shared path.
3. Keep changes and receipts scoped to that row. For example, FIX-01 can
   own FireRed tokenizer serialization while QNT-01 tests Qwen vision
   tensors in a separate worker. If both need the same Qwen loader, one
   writer owns the shared patch. The other supplies a reproducer and
   consumes its commit. Use INT-01 for overlapping changes to shared
   runtimes, quantizers, registries, manifests, CMake or bindings.
4. Push coherent checkpoints on the feature branch. Update only your
   claim with the tested SHA, public job or sanitized run identifier,
   receipt location, next action and any dependency. Mark waiting work
   **blocked** and name what will unblock it. Before taking over, verify
   the branch, last checkpoint and job state. Preserve unfinished work.
5. Before integration, fetch main, merge the current baseline, preserve
   other claims and retest touched consumers. Never force-push shared
   history. Remove the claim only after recording the outcome and any
   remaining scope. A negative experiment can finish a lane without
   qualifying the candidate.

Example claim for a new run, with placeholders to replace:

| ID and variant | State | Branch and base SHA | Files, symbols and artifact prefix | Job or dependency | UTC checkpoint and next action |
|---|---|---|---|---|---|
| FIX-01 Q8 | Blocked | `audit/firered-bpe` at `<sha>` | FireRed converter BPE export and `tests/results/ocr-portfolio/firered/<run>/` | Waiting for INT-01 on shared loader | `<date>` reproduce numeric CLI output, stop before upload |

Use a distinct run directory per source, model and backend. Keep model
weights, caches, large original arrays and private pages off Git. Do not
put host paths, credentials, operator identities or restricted text into
public logs or documentation.

## Freeze the source and task

- Identify the exact checkpoint, inherited components, license and allowed
  use. A prior research replay grants no general redistribution rights.
  Confirm the actual registry file, converter revision, source and output
  SHA-256, byte size and GGUF metadata. Resolve mutable links to commits.
- Read the authors' inference code, model card, processor, tokenizer and
  demo or evaluation script. Pin framework and dependency versions,
  dtype, attention implementation, template, prompt bytes, patch/pixel
  limits, stop IDs, decoding policy, cache precision and token cap.
  State which path is authoritative for the task. Cite differences between
  demo, benchmark and library defaults. Where useful, run a second fork
  such as ONNX, MLX, llama.cpp or vLLM under the same contract. Label
  mirrors and NumPy reconstructions separately from upstream execution.
- Pin input bytes, decoded RGB hash, resize and crop geometry, annotation
  source, split, normalization and scorer. Start with a smoke sample and
  a known failure. Include independent held-out examples before a quality
  claim. Keep frozen negatives, development examples and holdouts distinct.
  No tuning against withheld labels. Use [document scoring](ocr-document-evaluation.md)
  for order, boxes and cells. Record exact and normalized text separately.

## Bake, compare and isolate

1. Check the [fixture dataset](https://huggingface.co/datasets/cstr/crispembed-regression-fixtures),
   the [saved reference index](../tests/results/ocr-portfolio/reference-index.json),
   model repos and CI artifacts. Verify revision, SHA-256, inputs, shapes
   and tap names before reuse. A filename or an available dumper alone
   proves no coverage.
2. Bake missing intermediates by hooking the pinned original forward pass.
   Save the original prompt, processor arrays, generated IDs through EOS,
   raw text, task postprocessing and relevant logits. Capture detector maps
   before filtering, recognizer crops, embeddings, vision blocks, merger,
   decoder inputs, layer states, positions and caches as applicable.
   Preserve a versioned tap list, shapes, layouts, types and array hashes.
   Check unchanged anchors against earlier captures. Keep new bakes
   separate until readback verifies them. Never overwrite a failing oracle
   with the native output.
3. Run the F32 or F16 native control with identical prepared inputs, then
   run the real file-to-CLI path independently. Use `crispembed-diff` via
   the model's `test-*-diff` harness or its documented equivalent. Record
   expected and observed names/counts, missing, duplicate, nonfinite,
   length-mismatched and failed checks. Treat an absent optional reference,
   zero comparisons or a timeout as incomplete. Inspect the emitted
   verdicts even when the process exits successfully.
4. Report the first divergence and worst row, minimum and global cosine,
   maximum and mean absolute error, norms, magnitudes, budget and layer
   index. Compare decision logits on identical histories. Record the first
   differing token, both top candidates and margins. After a split, use
   teacher forcing for matched positions and free generation for actual
   outputs. Keep prompt mismatch, truncation, EOS, repetition and loader
   refusal distinct.
5. Substitute one reference boundary at a time and verify the preceding
   measurements stayed fixed. Compare native and original operations on
   the same input. Reset graph and KV state between controls. Repeat an
   untouched baseline. Report injected and ordinary runs separately.
   Preserve earlier failures and thresholds even when a diagnostic is
   parked. Keep instrumentation in test targets or disposable workers.
6. Compare F16, Q8 and Q4_K where available. Record actual storage types
   per tensor, block alignment, silent fallback, excluded tensors, KV and
   compute precision. Restore one group at a time and report added bytes,
   runtime and peak memory alongside output changes. Test paired pages
   before choosing a mixed recipe. A high cosine on one token, a correct
   short string or a successful restoration alone cannot justify promotion.

## Run and score

Use a private worker from the [CPU replay guide](../tools/kaggle/ocr-portfolio-cpu/README.md)
or a pinned GitHub workflow. Use heartbeats, bounded phase timeouts,
per-case logs and partial results. Reuse an available compatible ccache
dataset and report cold builds and hits. Use portable builds for comparable
results. Log hardware, threads, placement, fallback and peak RAM/VRAM.
Do not present software Vulkan as device evidence. Verify current resource
and license restrictions before selecting any worker.

From the repository root, these checks serve different purposes:

```sh
# Model-free reducer tests with their Python dependencies installed
python -m unittest discover -s tools/kaggle/ocr-portfolio-cpu
# Public Hub metadata, no weight downloads
python tools/kaggle/ocr-portfolio-cpu/inventory.py --check
# Hosted example only, may fetch models and requires built binaries
BUILD_DIR=build python tests/regression/run_one.py --name glm-ocr
```

Read the [driver instructions](../tests/regression/README.md) and check
the selected [manifest entry](../tests/regression/manifest.json).
`--rebake` captures a candidate transcript. It does not bake upstream
intermediates. The driver resolves `diff.ref` from the manifest. Pin the
reference location it actually consumes and verify the log shows the
expected comparisons. Record dataset and model-repo copies separately.

## Decisions and publication

- Apply the [precision policy](precision-acceptance.md) to the decisive
  outputs over all frozen cases and generated positions. An internal
  0.003 absolute deviation and a 3% character error rate are different
  measurements. Retain stricter diagnostic gates and protocol-specific
  restrictions. Record unmeasured positions as missing evidence.
- Apply the [compact eligibility and quality gates](../PLAN.md#compact-ocr-support-and-quality-gates)
  per model, precision and class. Include all required companions in
  the package size. Report per-page CER/WER, digit edits, completion and
  task-specific failures. Score box recall, reading order, table cells,
  formula meaning or musical events independently where relevant.
  Report a sample-specific result without extrapolating across classes.
- Gate alternative runtime paths with the [shared helpers](../CLAUDE.md).
  Compare off, on and default behavior, including rollback, a negative
  test and affected siblings. Update the environment variable inventory
  and run the [contribution checks](contributing.md). A speed change
  needs paired accuracy and repeatable timing.
- Publish only eligible, authorized artifacts. Check the expected parent
  revision, read back the immutable file and hash, then wire the precise
  URL, alias, filename and digest. Preserve legacy access. Test a real
  clean-cache CLI download, offline replay, wrong hash and missing model.
  Keep conversion, publication, default selection, release and app pin
  as distinct decisions. A claim authorizes none of them on its own.

## Handoff record

Put compact machine-readable results and replay instructions beside the
lane's tests. Link them from [HISTORY](../HISTORY.md), with stable performance
numbers in [PERFORMANCE](../PERFORMANCE.md). Keep only open steps and live
claims in [PLAN](../PLAN.md). Update the [portfolio report](ocr-portfolio-status.md)
and user-facing caveats when measured behavior or availability changes.

```text
Lane / scope / branch / source and ggml commits / status / UTC
Upstream model, processor, fork, task, terms and artifact digests
Cases, split, input and label hashes, reference URI/revision and expected taps
Worker, versions, flags, commands, job, logs, peak memory and timings
Baseline and candidate per case, first drift, worst stage, final decision and EOS
Decoded quality, independent holdouts, regressions, missing and skipped evidence
Decision, unchanged gates, rollback, publication/readback and consumer status
Next bounded action, dependency, responsible branch and artifact retention
```
