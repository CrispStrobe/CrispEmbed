# Independent original Paddle reference protocol

This is a prepared, undispatched follow-up to the constructor-only [PR285](https://github.com/CrispStrobe/CrispEmbed/pull/285). The bootstrap succeeded at source `1f966aa32eb100f99b1959fc789128873adec09b`, [run47107806750](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47107806750), with 90 finite loaded parameters and zero forwards. That result establishes API and parameter-load feasibility only. This protocol introduces no runtime changes, release, model regeneration, baseline updates or numerical-budget changes.

## Admission and immutable inputs

The new [workflow](../../../.github/workflows/ppocrv6-paddle-reference.yml) uses one fixed Ubuntu 24.04/Python3.11 job. Mandatory source/schema/admission controls run first on PR and explicit dispatch. Only dispatch can enter the model step, which requires an exact reviewed SHA matching both checkout and `GITHUB_SHA`. It uses CPU2, GPU/XPU disabled, oneDNN and predictor IR optimizations disabled, and records actual CPU/ISA, runner image, package inventory and thread environment. This is a declared hosted CPU profile; it does not assert that the physical CPU matches the archived AVX2 runner. The narrow model step alone receives an `actions: read` token for the existing artifact. All subprocesses, including pip, receive a sanitized environment without artifact/HF tokens. Public immutable model/source downloads receive no credentials.

The 19-wheel [lock](../../../tools/ci-heavy/ppocrv6_paddle_reference.lock.json) preserves all 15 bootstrap records and adds exact OpenCV-headless, PyYAML, GGUF reader and tqdm wheels. Every wheel authenticates size and SHA before offline, no-dependency, hash-required installation in an isolated venv. There is no native configure/build, native model forward, detector, quantized model, page batch, Torch installation or reference regeneration.

| Input | Immutable identity | Bytes / SHA-256 |
| --- | --- | --- |
| Official deploy JSON | PaddlePaddle/PP-OCRv6_tiny_rec @ `0736086f72f666350ebcdc0c3a504eeac89cdfad` | 108959 / `b5b14770c7dcf092781e92f4278a2ae5f95048f08b4b8a04140e88cb2745f147` |
| Official deploy parameters | Same revision, inference.pdiparams | 4420410 / `bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57` |
| Official inference YAML | Same revision, inference.yml | 55571 / `66170210bad538e83fff3c4a3867e547d6bf20b50d64b20347c4b913f3034ea1` |
| Safetensors checkpoint | PaddlePaddle/PP-OCRv6_tiny_rec_safetensors @ `6f2d2d51b4b4226d7a2329a02f416f4994106f3a` | 4474264 / `cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7` |
| Safetensors config | Same revision, config.json | 788 / `d8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969` |
| Native F32 GGUF | cstr/PP-OCRv6_tiny_rec-GGUF @ `048985e2a4d59ba3cb3387c7b6580a6e8d11886d` | 4573856 / `68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04` |
| Frozen German line | tests/regression/images/ppocrv6_tiny_long_line.png, 799×45 | `ddeeae4067877a79a1c4eb3f860c6184c3619c89aaaa5f368a8f76c9433c4423` |
| Original preprocessing source | PaddleOCR @ `dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf`, tools/infer/predict_rec.py | 38731 / `3ad2fbb57772e51d68401ba17dc9d90da8f4642f4b230c97970a7abb2139cbd2` |
| Original CTC source | Same revision, ppocr/postprocess/rec_postprocess.py | 58614 / `a5e5376514991656f7c7977f4a51ac61224ca6939f8ba41bc18e32ce9d15c872` |

Before importing numeric frameworks, the worker reauthenticates these inputs. Original preprocessing runs the unchanged AST method `TextRecognizer.resize_norm_img` with `[3,48,320]`, standard `SVTR_LCNet` branch, `use_onnx=False`, and batch maximum ratio `max(320/48,799/45)`. It uses OpenCV BGR uint8 decode/linear resize, then F32 CHW `/255`, minus0.5/divide0.5, normalized-zero padding. The method retains original `int` target-width flooring and `ceil` content-width capping. No training/evaluation resize function is substituted. For this frozen image, expected output geometry is `[1,3,48,852]`. The official-image input is compared and hashed separately from the archived native float-bilinear input; any difference remains visible and cannot be attributed to an arithmetic operator.

## Archived native admission

The existing **failed** producer [run47040850801](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47040850801) remains failed; its six positive captures are distinct from the trailing harness error. Exact source is `ef14de1adea11ed1b75b87a801eb0836a65b2c88`. Authenticate repository, run, attempt, workflow, artifact and complete ZIP: artifact15688623089, 395271080bytes, SHA-256 `87a7fc13b74199e153053adb24cd013eb8ec9507712174746a59d9e6f4055df0`. A signed-redirect request carries no Authorization header. Only the closed array/reference/index allowlist is extracted. No old executable, runtime library, tar or build cache is restored or executed.

Require exact archived original/OFF/ON panel-index equality, pinned scalar/graph index hashes, actual 106×6906 logit size, decision inventory and exact decoded German text. Before trained forwards, argmax IDs derived from those retained logits must match every stored decision ID; the independently derived blank-zero/raw-repeat-suppression mask must match every stored emitted bit. Both full ID/mask inventories and their decision-file hash are reported. Scalar logit SHA is `420928eb2ff3d4b16a9decab21a87f4f464f5c516c7b470076ca074f2f81bfd5`; graph is `7b8a0a93270dca0586517936c6fbb335fc49dff0e009d1ac16c1f8534e14bd08`. Both raw inputs must be byte-identical before a single shared archived-input arm is admitted. Reference GGUF `d18093b9dbafc8101f4c98d3a45ad6dfbc4d3e9c4c673b54693f1cbfa7021a25` is reused for authenticated flat counts, never regenerated. Its flat header does **not** establish semantic shapes; those come from source-bound PIR types, native layout code and exact declared element counts.

## Weight ledger before any trained forward

A complete ledger enumerates every original loaded parameter (exactly90), every safetensors key and every F32 GGUF tensor, including explicit missing/extra mappings. There is no assumed safetensors or native tensor count. It records source names, shapes, dtype, raw SHA, transforms, exact F32 value equality and numerical errors. Original Conv OIHW storage remains OIHW; FC weights transpose original `[in,out]` to safetensors/native `[out,in]`. Original stems retain Conv/BN constituents; deployed block weights/biases compare to the pinned converter's F32 folding formula where appropriate. Already deployed parameters are not folded twice. All native tensors must match the exact converter-derived arrays and names; conversion does not write a new model.

Any omitted safetensors SE bias is admitted only by an explicit ledger row proving that **every actual original value is finite and exactly zero**, with shape/raw SHA and signed-zero information retained. Learned nonzero omissions, missing inventories, nonfinite values, name collisions, wrong layouts, unexplained folding-rounding differences and non-F32 storage fail before forwards. Two five-tensor stem Conv/BN groups becoming two W/B groups remove six tensors total; this arithmetic does not justify assuming a particular native count. A failed ledger means no same-weights or decoded-quality claim, even if the architectures/YAML agree.

## Observer controls and two arms

Before trained execution, one small synthetic Paddle program copies a value with `assign`, then mutates its original storage using `assign_out_`. The producer-time snapshot must retain the original value while a late borrowed alias observes the mutation. This single primitive execution is counted separately and has no model weights.

Then execute at most **six trained forwards**, archived-native-input arm first and official-image arm second. Each arm has exactly:

1. Unmodified original inference predictor, final probability output copied immediately.
2. Original serialized program loaded into a separate static Scope, observer OFF, same final probability output.
3. A cloned serialized program with persistent `assign` copies inserted immediately after the source producers and separately named fetches, observer ON. Every original operation, operand, type and original probability fetch is preserved. No arithmetic operator is replaced. Captured arrays are immediately owned CPU copies.

Final probabilities must match byte-for-byte, with identical argmax ID sequence, original CTC decoded text and emitted-vocabulary-unit confidence. Failure at the ledger, synthetic control or any neutrality check stops all remaining trained forwards; raw failed outputs are retained as unqualified. An Executor/predictor difference is an integration blocker, not permission to change numerical budgets. A separately reviewed same-profile predictor-based fetch extension could be considered later, without silently replaying or broadening this recipe.

The probe binds raw SSA310 bias-add logits separately from SSA311 softmax probabilities and SSA312 original fetch. Probability outputs are never treated as logits or softmaxed twice. CTC uses the unchanged original classes and exact YAML dictionary, checked against GGUF token order including blank/space conventions. It does not claim Unicode-character alignment or confidence calibration.

## Mandatory stages and quality gates

Scalar inventory has exactly15 names: input, stem1_pre, stem1, stem2, block0_dw, block0_cm1, stage1–4, head_conv1, head_conv2_pre, head_norm2, head_input, logits. Graph inventory has exactly11, omitting block0_dw, block0_cm1, head_conv2_pre and head_norm2. Producer identities are bound to immutable graph def-use and struct_name scopes: stem1_pre93; stem1 GELU99; **stem2 BN101 with no following GELU**; first depthwise bias-add110; first channel GELU128; stage outputs133/147/201/269; head HSwish290; head second-conv squeeze298; head BN299; head-input transpose306; raw logits310. Source-derived planar `CxHxW` / `CxT` and token-major `TxC` layouts remain distinct. A shape mismatch forbids flattened comparison.

Only after neutrality, compare all scalar15 and graph11 archived stages against actual independent Paddle snapshots, with unchanged cosine floors `.999` and logits `.9999`. Preserve max absolute error, MAE, RMS, both norms/minima/maxima, actual shape, IDs and decoded output. Both arms require exact text `Die nächste Sitzung beginnt am Donnerstag um neun Uhr.`. Official-image differences retain preprocessing attribution; only the archived-input arm isolates operator/weight behavior. Any failed gate exits nonzero and preserves the actual negative. Derived native probabilities from retained logits are explicitly labeled F64 stable-softmax calculations; cross-backbone probability/CTC-mean drift is measured separately. The existing native **same-logit** `1e-6` confidence contract is not repurposed as a cross-backbone threshold.

Full new arrays and retained stdout/stderr remain in the hosted artifact, with per-array shape/dtype/size/hash index. Only small summaries should be imported into Git. The six old captures are never replayed, no production defaults change, and no page/other-backend/calibration qualification follows from one successful line.
