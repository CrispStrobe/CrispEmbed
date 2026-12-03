# PP-OCRv6 training candidate identity gate

The original checkpoint correspondence failure remains authoritative: [run 47115427744](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47115427744), 0/90 original-to-safetensors parameters exact; 84/84 safetensors-to-GGUF tensors exact. [PR #287](https://github.com/CrispStrobe/CrispEmbed/pull/287) remains blocked at `daf3bf35e539a4978215df5c41f61dbe70bcf909`. No model forwards were reached. See [CHECKPOINT_BLOCKER.md](CHECKPOINT_BLOCKER.md).

[The candidate source](TRAINING_CHECKPOINT_CANDIDATE.md) identifies one public training checkpoint URL through immutable PaddleX source `d4505dd6ae878c7ce73d0d35e5dddd57095e625d`. Its bytes and relation to the frozen safetensors model have not yet been established.

## Executable phase 1

[PR #291](https://github.com/CrispStrobe/CrispEmbed/pull/291) adds `.github/workflows/ppocrv6-training-identity.yml` and the stdlib-only driver `tools/ci-heavy/ppocrv6_training_identity.py`. PR events execute synthetic controls only. Candidate acquisition requires explicit `workflow_dispatch` with the exact reviewed source SHA. The driver additionally checks the actual Git HEAD in an isolated hosted worktree, event, repository, runner class, Linux x86_64 and CPython 3.11 before network access. No dependency installation, Paddle import, parameter loading, native execution or model serialization occurs.

The job streams one candidate from the fixed official URL, caps response size at 256 MiB and total execution at ten minutes, validates redirects and content length, and computes SHA-256 without saving candidate bytes. Small receipts preserve source, host identity, length/hash, HTTP metadata, stdout/stderr and the actual exit code. Nonzero acquisition status fails the workflow. A successful identity receipt establishes the bytes received in that run only; the upstream URL remains mutable.

## Remaining gates

1. Review the actual phase-1 receipt and freeze exact length/SHA before deserialization. Acquisition is pending at this source checkpoint.
2. Separately review a hosted parameter-only correspondence job using the declared official PaddleX transformations in memory. Require exact full coverage against all 150 frozen safetensors entries. Preserve all differences and fail without export or model regeneration. Historical conversion provenance remains unproven even if values match.
3. Only a qualified parameter correspondence can reopen the original-Paddle reference execution lane. Retain the original checkpoint negative and all probe-neutrality, native input, decoded output and stage acceptance gates.

No production, thresholds, baselines, release versions, app pins, vendor lanes or existing reference artifacts change here. Candidate identity is not numerical parity or a production fix.
