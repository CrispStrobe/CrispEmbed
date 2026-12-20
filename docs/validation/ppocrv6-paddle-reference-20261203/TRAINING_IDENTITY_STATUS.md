# PP-OCRv6 training candidate identity — actual status

Checkpoint: 3 December 2026. This is a source-control and operator-admission receipt, not a candidate-model or numerical result.

## Completed

[PR #291](https://github.com/CrispStrobe/CrispEmbed/pull/291), exact head `508dce2e333c28238b005db69a8790fb0289d339`, merged normally as `5180e26ed8376cae28d9c2772c3776dbe22224b6` after all four known exact-head states remained successful across an 82-second settling interval. No failed check was waived.

- [Hosted model-free run 47157485693](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47157485693), job `144436944180`: **12/12 synthetic controls passed**. The acquisition step was skipped because this was a PR event. Parameters loaded: zero; trained/synthetic/native forwards: zero.
- [Secret scan 47157485472](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47157485472): success on that exact head.
- Retained source/control artifact: `ppocrv6-training-identity-47157485693`, ID `15754550461`, ZIP 8,208 bytes, service-reported SHA-256 `3eaecbc969c61f18bafafa3578b79c619acf80a5d454e056afde8302288366d6`, expiration 3 March 2027. No candidate parameters are present in this artifact. The small archive has not been downloaded in this continuation.
- Resolved hosted actions: checkout `11d5960a326750d5838078e36cf38b85af677262`, setup-python `a26af69be951a213d495a4c3e4e4022e16d87065`, upload-artifact `ea165f8d65b6e75b540449e92b4886f43607fa02`.

The merge's [main-push secret scan 47169453245](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47169453245) was queued at the last observation; its completion is unqualified here. No runtime source, release or app pin changed.

## Acquisition result (recorded 14 December 2026)

[workflow_dispatch 47170209323](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47170209323) completed successfully at exact source `508dce2e333c28238b005db69a8790fb0289d339` (job `144481172691`, 59 seconds, `driver_exit` 0, empty stderr, 4/4 identity unit tests passed). Its receipt `candidate-identity.json` reports:

- Candidate: `https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams`, upstream PaddleX source `d4505dd6ae878c7ce73d0d35e5dddd57095e625d`.
- **71,528,759 bytes** (equal to the declared length), **SHA-256 `960cb4aa5276e3ac235b7f671fb8c9a7c1c1423617da0f96da66a33d0ed53f84`**; service `Last-Modified` 10 June 2026, ETag `"-3693e4a8bdcd339702772b2e4fca2015"`.
- `status: passed`, `identity_receipt_complete: true`, `candidate_accepted_as_model: false`, `provenance_match_tested: false`; parameter deserializations and trained/synthetic/native forwards are all **0**; no model artifact saved.
- Retained artifact `ppocrv6-training-identity-47170209323`, ID `15757413360`, ZIP 10,176 bytes, service-reported SHA-256 `fb182f62b7239d3c4c532aa1e0e4e182949804ef429b9ac28579a1a4612037d2`.

This freezes candidate byte identity only. It does not show that these bytes correspond to the frozen safetensors file or to the historical conversion. Parameter correspondence, provenance and numerical gates remain unqualified.

## Exact blocker and next operation

**The single acquisition has completed (above).** Earlier record, kept unchanged: one acquisition was queued as [workflow_dispatch 47170209323](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47170209323), exact reviewed source `508dce2e333c28238b005db69a8790fb0289d339`. A duplicate-dispatch check returned no previous acquisition. The small CLI fallback completed after resource admission; no local model download or alternate acquisition trigger was introduced. Candidate size, SHA-256, parameter identity and historical conversion provenance remain unknown. No completed acquisition, parameter load or forward is claimed.

The following command has already been submitted successfully. **Do not replay it**; inspect the retained run above:

```sh
gh workflow run ppocrv6-training-identity.yml \
  --repo CrispStrobe/CrispEmbed \
  --ref diag/ppocr-pretrained-identity-20261203 \
  -f reviewed_sha=508dce2e333c28238b005db69a8790fb0289d339
```

The branch and absence of an existing acquisition were checked before dispatch. Preserve the run's actual stdout/stderr, exit code, source, CPU, artifact identity and candidate length/hash when available. Do not retry or promote a failed result automatically. The job hashes a single fixed public candidate without storing or loading parameters; details and admission controls are in [TRAINING_IDENTITY_PROTOCOL.md](TRAINING_IDENTITY_PROTOCOL.md).

Review and freeze the actual length/hash before any separately reviewed hosted, in-memory parameter correspondence test against all 150 frozen safetensors entries. Do not call conversion/export routines that save a regenerated model. Exact matching, complete coverage and failure propagation remain required. Only a qualified correspondence can reopen original-Paddle reference execution.

## Source-only review for the next gate

At immutable PaddleX revision `d4505dd6ae878c7ce73d0d35e5dddd57095e625d`, the declared tiny conversion path is `WeightConverter._convert_weights` in `paddlex/modules/base/weight_converter.py` (blob `1b7d7aa90e37732997c7de2d3a7926a19118fb29`). It drops only the declared `head.gtc_head.` and `head.before_gtc.` prefixes, renames BatchNorm keys, preprocesses tensors, fuses recognizer RepDW groups, applies `PPOCRV6_TINY_REC_MAPPING`, then applies model-specific postprocessing. `_preprocess_tensors` explicitly upcasts Paddle float16/bfloat16 parameters and transposes selected 2D linear weights; this must be recorded as the declared upstream operation, never added as an adaptive matching workaround.

The pure transform closure is `paddlex/modules/base/utils/pdparams2safetensors/mapping.py` (blob `ea63115f0906c7a47f22d5ca9e8b740c9056fb83`) and `fusion.py` (blob `54189d7a7b6bc3411e1520778390dc07c7119351`). The recognizer fuser collapses only `backbone.blocks{N}.*.token_mixer.rep_dw` groups, using the official staged BatchNorm folds, padded 1x1 branch and identity branch. The tiny head maps FC1/FC2 and four parameter-bearing guide-layer components directly. Do not call `convert()` or `_save_safetensors()`; the eventual comparison must retain transformed arrays only in memory and emit hashes, inventories and numerical differences only.

Source inspection also found that the upstream rename/mapping helpers assign directly into result dictionaries. A comparison wrapper must reject key collisions and account for every source key, every declared training-only drop, all consumed fusion-group inputs, and every final target key before making any coverage claim. Full shape/dtype/value/byte correspondence against all 150 frozen safetensors entries remains required. These source files were read only; no transform or parameter load was executed. No evidence currently establishes that this revision produced the historical safetensors file. Even a future candidate match would not validate or replace the known-negative `0736086f72f666350ebcdc0c3a504eeac89cdfad` original deployment.

## Hosted parameter correspondence — 17 December 2026

The official training candidate and the frozen safetensors payload passed their
SHA-256 checks. The CPU run used the pinned PaddleX rename, preprocessing,
RepDW fusion and mapping rules without running a model forward or writing
converted weights. It accounted for 290 source parameters, including 84
official training-only exclusions, and produced all 150 expected target keys.

All 136 non-folded tensors and four of 14 folded tensors are byte-exact. The
remaining ten are RepDW weights or biases, with matching shapes and F32 dtypes.
The largest absolute difference is 3.58e-7. The exact qualification gate remains
failed. The retained deployment mismatch and current production default are
unaffected. [Run identity and counts](../../../tests/results/ppocrv6-training-correspondence-20261217.json)

An independent zero-forward comparison also invoked PaddleOCR's own
`RepDWConv.rep()` with the authenticated training tensors. It matched zero
of the 14 folded tensors byte for byte, with a maximum absolute difference
of 9.54e-7. The published safetensors payload predates both commits that
introduce this PaddleOCR source file. The exact qualification depends on the
publisher's original fold implementation and environment, or a separately
published deployment with a complete matching tensor ledger.

## Unchanged numerical boundary

The original checkpoint negative remains authoritative: [run 47115427744](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47115427744), **0/90** original-to-safetensors parameters exact, including **0/50** non-folded parameters; **84/84** safetensors-converter-to-GGUF tensors exact. [PR #287](https://github.com/CrispStrobe/CrispEmbed/pull/287) stays blocked at `daf3bf35e539a4978215df5c41f61dbe70bcf909`. No new reference/native forwards, stage comparison, decoded-quality evidence, checkpoint substitution, gate changes, production fix or model regeneration occurred. Exact training/export/conversion history remains unproven.
