# Original training-checkpoint candidate — source-only follow-up

The [failed deployment comparison](CHECKPOINT_BLOCKER.md) remains unchanged:
the selected official inference deployment has 0/90 exact declared correspondences,
while the retained safetensors-to-GGUF conversion is exact for all84 tensors.
PR287 stays blocked at source `daf3bf35e539a4978215df5c41f61dbe70bcf909`.
No additional parameter download, model execution or artifact regeneration has
been performed for this follow-up.

## New primary-source pointer

Official PaddleX source at immutable commit
[`d4505dd6ae878c7ce73d0d35e5dddd57095e625d`](https://github.com/PaddlePaddle/PaddleX/tree/d4505dd6ae878c7ce73d0d35e5dddd57095e625d)
provides a concrete training-state conversion route:

- [weight_converter.py](https://github.com/PaddlePaddle/PaddleX/blob/d4505dd6ae878c7ce73d0d35e5dddd57095e625d/paddlex/modules/base/weight_converter.py),
  Git blob `1b7d7aa90e37732997c7de2d3a7926a19118fb29`, explicitly resolves
  `.pdparams` inputs, loads them with `paddle.load`, applies named preprocessing
  and model-specific pre-map fusion, then maps keys into safetensors.
  Its resolver rejects a direct file without the `.pdparams` suffix.
- [PP-OCRv6_tiny_rec.yaml](https://github.com/PaddlePaddle/PaddleX/blob/d4505dd6ae878c7ce73d0d35e5dddd57095e625d/paddlex/configs/modules/text_recognition/PP-OCRv6_tiny_rec.yaml),
  Git blob `b39b7d9f421500166be2541c7acdc0aa530202a5`, names the same published
  pretrained checkpoint for training initialization and export.

That published candidate is
[PP-OCRv6_tiny_rec_pretrained.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_tiny_rec_pretrained.pdparams).

This identifies the input format and one official candidate. It does **not**
prove that this file produced the retained safetensors revision, explain the
90-row discrepancy, establish a matching checkpoint, or supply an immutable
model identity. Its bytes, length, dtype inventory and SHA-256 are unverified.
The current converter source does not prove which historical converter or input
produced safetensors revision `6f2d2d51b4b4226d7a2329a02f416f4994106f3a`.

## Concrete next operation

Prepare a separate, reviewed hosted **parameter-only** protocol after resource
admission permits code work in an isolated worktree. Keep the failed deployed
profile and all existing native/Torch data intact.

1. Acquire only the one named public candidate, anonymously, with a predeclared
   256MiB streamed size cap and ten-minute deadline. Record actual URL/redirect
   origin, length, SHA-256 and available object metadata. Import no numerical
   framework and do not deserialize it in this identity-acquisition phase.
   Retain only the small receipt; do not publish or regenerate learned weights.
2. Freeze the actual length/SHA-256 in a reviewed protocol before any
   `paddle.load`. A filename or source-config URL alone admits no model.
   A changed payload must fail authentication, not select a replacement.
3. In a separate parameter-only phase, authenticate that exact checkpoint and
   the existing immutable safetensors file. Freeze the complete official
   preprocessing/fuser/key-mapping dependency closure at the cited source.
   Invoke only the in-memory transformations, with every input key accounted
   for and any auxiliary-training exclusion explicitly tied to the official
   rule. Do not call conversion/export/save methods or write a new model.
4. Require complete exact finite-value correspondence against all150 actual
   safetensors tensors. Record original dtype, transformations, shapes, hashes,
   byte equality and numerical discrepancies. Preserve any mismatch and exit
   nonzero. No tolerance, rounding search, arbitrary key omission or source
   weight substitution may manufacture a match.
5. Only a successful ledger permits designing the original-Paddle execution and
   owning-probe controls for that matched training state. It does not qualify
   inference automatically. Preserve the existing 15/11-stage floors, exact
   German text, immutable corpus and original source/observer neutrality gates.

No trained or synthetic forward, native build/forward, quantization experiment,
old-reference regeneration, model publication, default change or runtime release
is part of this source-only note. This candidate is not an automatic fallback
inside the failed deployment recipe.
