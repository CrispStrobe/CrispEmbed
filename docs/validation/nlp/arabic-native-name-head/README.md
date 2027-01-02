# Arabic PROPN training on native GGML activations

The [MASSIVE comparison](../arabic-massive-names/README.md) expanded proper-name candidate coverage on PUD. The [adjacent-name guards](../arabic-name-phrase-guard/README.md) did not qualify for written POS changes. This trial tests whether the native POS classifier can learn a contextual proper-name decision directly from the same permissive entity supervision.

## Matched fits

Both arms use the archived [one-pass distilled splitter](../arabic-single-pass/README.md) and its actual GGML UPOS activations. One receives matched positive contexts sampled from the permissive IAHLT entity training split. The other receives the screened singleton name contexts used in the MASSIVE fit. All added examples come from name slots or entity spans on tokens whose released class is X, NOUN or ADJ. These are positive name proxies. Unlabelled words in the added contexts contribute no supervised loss. The matched IAHLT sample excludes exact and five-word overlaps with the literary and modern development folds. [Source permissions and screening](../arabic-massive-names/README.md)

The training loop adjusts only the PROPN weight row and bias. The shared written replay includes both literary and modern text, with extra sampling of labelled non-name tokens whose native PROPN score is competitive. The loss combines replay POS supervision, released written-tag retention, distilled nonrepresentative clitic retention and matched weak name supervision. Four continuation lengths and three update scales use the same calibration folds. The parent model has seen the modern replay. It serves as a safeguard against register regressions.

Checkpoint selection compares written POS with the published Q8 and nonrepresentative clitic decisions with the frozen distilled splitter. A qualifying checkpoint needs positive total written gain, nonnegative net change on all three folds and at least 99% clitic decision agreement in every fold. Each arm exports F32, F16 and Q8 classifier weights. The native calibration selects precision and `crispembed-diff-arabic` compares the selected export against its own F32 head. The converter verifies the other 43 tensors byte for byte. The untrained F32 classifier export controls for precision changes alone.

The fit seals both selected exports before evaluating PADT, PUD, QCRI WikiNews and NoorGhateh. The treebank report uses full scores, the original replay screen and an additional exact and five-word screen against the new name contexts. Both holdout treebanks score written POS and literal clitic span and tag F1.

## Results

The shared replay contains 67,999 written words. The matched name batches each supply 857 positive contexts after screening. The IAHLT development overlap screen removes 43 candidate sentences. Both arms select 100 updates at half scale and choose Q8. Both add 7, 22 and 16 correct tags across the three development folds and preserve every nonrepresentative clitic decision there. [Sealed fit](fit.json)

| Arm | PADT written POS / 23,537 | PUD written POS / 20,747 | PADT literal span and tag F1 | PUD literal span and tag F1 |
| --- | ---: | ---: | ---: | ---: |
| Published Q8 | 22,310 | 16,430 | 92.799% | 74.268% |
| Distilled splitter, frozen head | 22,308 | 16,423 | 93.640% | 74.823% |
| Distilled splitter, untrained F32 head | 22,310 | 16,424 | 93.647% | 74.828% |
| IAHLT name head, Q8 | 22,307 | 16,425 | 93.643% | 74.828% |
| MASSIVE name head, Q8 | 22,307 | 16,424 | 93.643% | 74.828% |

Relative to the frozen distilled head, the IAHLT fit recovers two PUD tags and the MASSIVE fit recovers one. Both lose one PADT tag. The untrained F32 control alone recovers one PUD and two PADT tags. The added-context overlap screen finds zero further overlaps on both treebanks. Both heads preserve the distilled splitter's gains on WikiNews and tie the 57.36% NoorGhateh coarse F1. The trained heads miss the joint written and clitic improvement required for release. [Full, screened and independent scores](scores.json)

Kaggle CPU passed the Arabic contract, classical and dependency tree tests in both runs. The native diagnostics reproduced all 988 written logit rows for both splitters. Each Q8 name head keeps all 988 decoded tags from its F32 export. The maximum absolute logit drift is 0.6538, and the minimum cosine is above 0.999996 for both exports. Two clean runs produced byte-identical fits, scores and selected GGUF checksums. The native build used CrispEmbed `08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6` with the activation diagnostic from PR #472 and ggml `1954f130d2ba20a40cd026b321edb61603b67906`.

## Reproduce

Restore the native evaluator, published Arabic Q8, POS replay, verified `distilled-3.pt` splitter, WikiNews and NoorGhateh inputs from the [native adaptation experiment](../arabic-native-pos/README.md#reproduce). Stage the same IAHLT training and validation and the pinned MASSIVE training files used by the [MASSIVE comparison](../arabic-massive-names/README.md#reproduce). The fit emits a local checksum index of the sampled name contexts for the additional holdout overlap screen.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/nlp/arabic_native_name_head.py
seal=$(sha256sum ar-native-name-head/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_native_name_head.py --evaluate-seal "$seal"
```
