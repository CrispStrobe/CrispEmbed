# PP-OCRv6 training candidate identity — actual status

Checkpoint: 3 December 2026. This is a source-control and operator-admission receipt, not a candidate-model or numerical result.

## Completed

[PR #291](https://github.com/CrispStrobe/CrispEmbed/pull/291), exact head `508dce2e333c28238b005db69a8790fb0289d339`, merged normally as `5180e26ed8376cae28d9c2772c3776dbe22224b6` after all four known exact-head states remained successful across an 82-second settling interval. No failed check was waived.

- [Hosted model-free run 47157485693](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47157485693), job `144436944180`: **12/12 synthetic controls passed**. The acquisition step was skipped because this was a PR event. Parameters loaded: zero; trained/synthetic/native forwards: zero.
- [Secret scan 47157485472](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47157485472): success on that exact head.
- Retained source/control artifact: `ppocrv6-training-identity-47157485693`, ID `15754550461`, ZIP 8,208 bytes, service-reported SHA-256 `3eaecbc969c61f18bafafa3578b79c619acf80a5d454e056afde8302288366d6`, expiration 3 March 2027. No candidate parameters are present in this artifact. The small archive has not been downloaded in this continuation.
- Resolved hosted actions: checkout `11d5960a326750d5838078e36cf38b85af677262`, setup-python `a26af69be951a213d495a4c3e4e4022e16d87065`, upload-artifact `ea165f8d65b6e75b540449e92b4886f43607fa02`.

The merge's [main-push secret scan 47169453245](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47169453245) was queued at the last observation; its completion is unqualified here. No runtime source, release or app pin changed.

## Exact blocker and next operation

**One acquisition is now queued:** [workflow_dispatch 47170209323](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47170209323), exact reviewed source `508dce2e333c28238b005db69a8790fb0289d339`. A duplicate-dispatch check returned no previous acquisition. The small CLI fallback completed after resource admission; no local model download or alternate acquisition trigger was introduced. Candidate size, SHA-256, parameter identity and historical conversion provenance remain unknown. No completed acquisition, parameter load or forward is claimed.

The following command has already been submitted successfully. **Do not replay it**; inspect the retained run above:

```sh
gh workflow run ppocrv6-training-identity.yml \
  --repo CrispStrobe/CrispEmbed \
  --ref diag/ppocr-pretrained-identity-20261203 \
  -f reviewed_sha=508dce2e333c28238b005db69a8790fb0289d339
```

The branch and absence of an existing acquisition were checked before dispatch. Preserve the run's actual stdout/stderr, exit code, source, CPU, artifact identity and candidate length/hash when available. Do not retry or promote a failed result automatically. The job hashes a single fixed public candidate without storing or loading parameters; details and admission controls are in [TRAINING_IDENTITY_PROTOCOL.md](TRAINING_IDENTITY_PROTOCOL.md).

Review and freeze the actual length/hash before any separately reviewed hosted, in-memory parameter correspondence test against all 150 frozen safetensors entries. Do not call conversion/export routines that save a regenerated model. Exact matching, complete coverage and failure propagation remain required. Only a qualified correspondence can reopen original-Paddle reference execution.

## Unchanged numerical boundary

The original checkpoint negative remains authoritative: [run 47115427744](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47115427744), **0/90** original-to-safetensors parameters exact, including **0/50** non-folded parameters; **84/84** safetensors-converter-to-GGUF tensors exact. [PR #287](https://github.com/CrispStrobe/CrispEmbed/pull/287) stays blocked at `daf3bf35e539a4978215df5c41f61dbe70bcf909`. No new reference/native forwards, stage comparison, decoded-quality evidence, checkpoint substitution, gate changes, production fix or model regeneration occurred. Exact training/export/conversion history remains unproven.
