# MoGe-3 M0 complete-model evaluation

The hosted driver `tools/ci-heavy/moge3_m0.py` executes the pinned
Apple-capable LibreYOLO ViT-L depth graph, including sparse refinement and
camera recovery. It records zero, one and three refinement steps on the pinned
Microsoft indoor example, a declared 256×192 input and 64-token smoke profile.

This is evaluation of a third-party implementation, not native ggml inference,
Microsoft-reference numerical parity, full-resolution qualification or a
CrispMesh reconstruction-quality result. The driver reports actual MPS
availability and selected parameter device; CPU execution must not be called
Apple GPU execution. Camera least-squares remains CPU, as in the source.

The immutable checkpoint, source, image/RGB/preprocessing identities, tensor
keys, output arrays, invalid support classes, camera, timing and memory are
retained remotely. Retrieve small reports/images only. Record actual hosted
outcomes here before any claim of completion. No model alias/default/release
or artifact publication is authorized by this protocol.


## Actual execution

[Supported-profile47004775887](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47004775887)
executes all569 strictly loaded depth tensors on MPS at1,200 tokens and0/1/3
refinement steps. [Receipt](apple-supported-profile-20261203.json).
All49,152 pixels are valid/positive/finite; invalid-support cases are not covered.
The [earlier64-token smoke](apple-smoke-20261203.json) is below the checkpoint
range and is not supported-profile qualification. The
[initial runner refusal](initial-macos14-runner-refusal.json) predates any model
execution. Raw arrays remain remote; no unchanged forward is needed to review
these reports. Original-source numerical parity, native ggml runtime, full-size
inputs and actual mesh quality remain future gates.
