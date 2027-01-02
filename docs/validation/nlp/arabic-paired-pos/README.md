# Paired native Arabic POS and clitic traces

The [one-pass distilled splitter](../arabic-single-pass/README.md) improves literal clitic spans and tags on PADT and PUD. Its contextual expansion changes written tags. A [proper-name head fit](../arabic-native-name-head/README.md) recovers at most two of the lost PUD decisions. This comparison checks whether paired native traces can retain a separate written decision and still avoid most redundant encoding work.

## Native comparison

The evaluator accepts the released and distilled Arabic Q8 models as a pair. It compares all POS tensors byte for byte and checks the vocabularies and tagger settings before inference. For each sentence it prepares both full expansion plans, including the byte-preserving groups and representative indices. Identical plans share one recurrent POS pass. Different plans run both recurrent passes and share the character-derived embeddings for repeated word forms within the sentence.

The exhaustive control always runs the two recurrent passes with separate embedding caches. The routed and exhaustive paths must return exactly the same written spans, literal flags, parts, component tags and representative indices. A separate control compares the paired output against independent original evaluator processes. On full and overlap-screened PADT and PUD, both native traces must also reproduce the archived released and distilled scores. The mismatch fixture changes one POS bias and checks that pair setup rejects it.

## Written tag selection

The `preserve_written` arm attaches each released written tag to the representative component in the corresponding distilled trace. This keeps the distilled clitic boundaries and nonrepresentative tags. The `selected` arm can also take a distilled tag on words where the pair disagrees. Its candidate rules consider whether components were added, removed or held at the same literal partition, or allow any change. They can accept content or function tags separately. X, PROPN, punctuation and symbols stay protected.

The fit allows a rule only when it gains written tags overall and has nonnegative net change on both Hindawi folds and the modern replay fold. It seals the rule before the independent comparisons. Full and overlap-screened PADT and PUD report written POS and literal span-and-tag F1. WikiNews and NoorGhateh remain independent clitic checks under their published segmentation conventions.

The timing panel uses 180 fixed WikiNews windows. Each measurement starts a fresh process and includes model loading, inference and output parsing. After a warm-up, five interleaved runs compare the single distilled pass, the exhaustive pair and the routed pair.

## Results

The label-preserving composition recovers two PADT and seven PUD written
tags over the distilled Q8. It matches the released written tags by
construction and retains most of the clitic improvement on both treebanks.
The table reports exact written UPOS counts on supplied tokens and literal
component span-and-tag F1 on raw text.

| System | PADT POS / 23,537 | PADT clitic F1 | PUD POS / 20,747 | PUD clitic F1 |
| --- | ---: | ---: | ---: | ---: |
| Released Q8 | 22,310 | 92.799% | 16,430 | 74.268% |
| Distilled Q8 | 22,308 | 93.640% | 16,423 | 74.823% |
| Preserve written POS | 22,310 | 93.516% | 16,430 | 74.692% |
| Calibrated tag rule | 22,313 | 93.632% | 16,416 | 74.780% |

After overlap screening, the label-preserving composition scores 21,834
of 23,046 on PADT and 16,221 of 20,485 on PUD, matching the release.
Clitic F1 rises from 92.795% to 93.511% on PADT and from 74.244% to
74.675% on PUD.

The selected rule accepts every unprotected disagreement. It gains 10, 8
and 7 correct written tags on the calibration folds. On the full held-out
panels it gains 3 PADT tags and loses 14 PUD tags against the release. On
the screened panels the changes are +4 and −14. This outcome fails the
joint improvement gate. The diagnostic remains experimental.

| System | Screened WikiNews span and tag F1 | NoorGhateh span and coarse tag F1 |
| --- | ---: | ---: |
| Released Q8 | 49.402% | 57.362% |
| Distilled Q8 | 50.188% | 57.362% |
| Preserve written POS | 50.056% | 57.106% |
| Calibrated tag rule | 50.178% | 57.362% |

The routed and exhaustive traces agreed exactly on the full treebanks and
both independent panels. On supplied PADT and PUD, routing avoids 458 of
1,360 and 914 of 2,000 contextual passes. The three native contracts pass.
A deliberately modified POS bias is rejected before inference.

The Kaggle Xeon CPU panel covers 4,539 words with fresh evaluator processes.
Median wall times are 1.527 seconds for single distilled inference, 3.035
for the exhaustive pair and 2.106 for the routed pair. Routing avoids 130
of 360 contextual passes on those windows and takes 30.6% less wall time
than exhaustive pairing.

[Calibration seal and inputs](fit.json) · [Full evaluation and work counts](scores.json) · [Interleaved timing samples](timing.json)

## Reproduce

Restore the exact released Arabic Q8, POS replay, verified `distilled-3.pt` splitter, pinned treebanks, WikiNews and NoorGhateh from the [single-pass inputs](../arabic-single-pass/README.md#reproduce). The native pair is exposed through evaluator diagnostics `--paired-component-trace` and `--paired-supplied-component-trace`. Add `--force-two-passes` for the exhaustive comparison on the same pair.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_paired_pos.py
seal=$(sha256sum ar-paired-pos/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_paired_pos.py --evaluate-seal "$seal"
python tools/nlp/arabic_paired_pos.py --timing-seal "$seal"
```
