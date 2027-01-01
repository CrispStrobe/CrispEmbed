# Choosing Arabic literal clitic splits

The [archived Arabic splitter chooser](../arabic-split-choice/README.md) selected among POS predictions. This comparison selects a native component trace and measures both exact written boundaries and representative POS. The components must concatenate to the original spelling, including any vowel marks.

The comparison starts with the published Arabic Q8 and reproduces the ordinary and affix-favoring splitter checkpoints. Both keep all 42 POS and syntax tensors byte-identical to Q8. The released splitter already uses a zero confidence margin.

## Calibration and held-out comparisons

The gate selects an alternate trace when its split differs from the release. The candidate rules vary the splitter, whether a split is added or removed, whether to require the same representative POS and whether a second arm must agree on the new boundaries. For each tested rule, the fit counts exact written-token partitions and correct representative POS on two permissible Hindawi development works and a modern IAHLT teacher replay sample. Each fold contributes up to 9,000 written tokens. The literary samples exclude sentences overlapping the training replay by normalized sentence or five-word sequence. The released model has seen the modern replay, which serves as a calibration safeguard.

A rule must gain exact partitions on at least one fold and preserve both metrics on every fold. Among eligible rules, select the greatest total boundary gain and then the greatest POS gain. The fit seals the rule and all model, evaluator and training inputs before reading PADT, PUD, WikiNews or NoorGhateh.

On the treebanks, supplied-word POS uses the established surface projection. For raw scoring, literal components come from CoNLL-U word ranges and their UPOS fields. A fused group with a spelling change, deletion or reinsertion is masked because its supplied components cannot be expressed as literal byte spans. Predictions use each model's native written spans and component tags. Full and replay-screened comparisons use the same predicted traces.

## Align the determiner convention

The [Arabic UD tokenization guide](https://universaldependencies.org/ar/index.html) treats the definite article as a bound morpheme attached to the nominal. [QCRI WikiNews](../arabic-wikinews/README.md) and [NoorGhateh](../arabic-noorghateh/README.md) supply article splits. In addition to scoring those original reference boundaries, attach only an explicitly annotated article to the following component, preserving every written byte. For WikiNews an article must have the DET label and one of the recorded article spellings. NoorGhateh supplies an explicit article descriptor in its XML. The inference outputs and screen remain the same for both reference projections.

## Held-out results

| Panel | Released supplied POS | Selected supplied POS | Released literal span-and-tag F1 | Selected literal span-and-tag F1 |
| --- | ---: | ---: | ---: | ---: |
| PADT | 22,310 / 23,537 | 22,326 / 23,537 | 92.80% | 94.62% |
| PADT, replay overlap screened | 21,834 / 23,046 | 21,851 / 23,046 | 92.80% | 94.60% |
| PUD | 16,430 / 20,747 | 16,426 / 20,747 | 74.27% | 75.40% |
| PUD, replay overlap screened | 16,221 / 20,485 | 16,218 / 20,485 | 74.24% | 75.40% |

Calibration selects the affix trace when ordinary and affix-favoring variants agree on a different partition. On the two literary folds and the modern replay fold this gains 54, 35 and 189 exact partitions and 9, 28 and 39 representative POS decisions, respectively. On the held-out tests it gains literal component accuracy on both treebanks. Written POS improves on PADT and loses four tags on PUD. [Sealed fit](fit.json) · [Paired counts](scores.json)

| Independent panel | Reference article convention | Released boundary F1 | Selected boundary F1 | Released span-and-tag F1 | Selected span-and-tag F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| WikiNews, overlap screened | Published | 62.18% | 63.63% | 49.40% | 50.78% |
| WikiNews, overlap screened | Article attached | 90.38% | 91.80% | 74.49% | 75.84% |
| NoorGhateh, 261 aligned words | Published | 64.02% | 66.24% | 57.36% | 60.13% |
| NoorGhateh, 261 aligned words | Article attached | 88.80% | 91.09% | 80.95% | 83.84% |

Attaching the reference article reduces the WikiNews split-word count from 6,809 to 3,209 and the NoorGhateh count from 145 to 92. This comparison measures a change in the reference projection separately from the effect of the fitted splitter rule.

The native contract, dependency-tree and classical-ranking checks passed on Colab CPU. The evaluator was compiled from CrispEmbed `39392307bf22826fc73ec9d58cc06127389c0ee9` and ggml `1954f130d2ba20a40cd026b321edb61603b67906`.

### Combine clitic selection with the archived written POS selector

A second comparison uses the strongest archived written POS decisions in both arms. Attach each archived tag to the corresponding native trace and its representative component. Both traces retain their own byte spans and other component tags. This compares the two clitic policies at the same written POS accuracy.

| Panel | Archived supplied POS | Released splits with archived POS | Selected splits with archived POS |
| --- | ---: | ---: | ---: |
| PADT | 22,348 / 23,537 | 92.54% | 94.37% |
| PADT, replay overlap screened | 21,873 / 23,046 | 92.54% | 94.34% |
| PUD | 16,448 / 20,747 | 74.14% | 75.26% |
| PUD, replay overlap screened | 16,238 / 20,485 | 74.12% | 75.25% |

The final two columns report literal span-and-tag F1. The scorer verifies the archived supplied-token counts and raw written-span F1. The combined result improves literal component accuracy on both full and overlap-screened panels at the established 94.95% PADT and 79.28% PUD written POS. It remains a multi-pass experiment. [Composition receipt](composition.json)

### Inapplicable splitter rules

The released decoder falls back to one written token if its highest-ranked edit cannot apply to the spelling. Across 26,956 permitted calibration words, 34 top-ranked edits are inapplicable. Ten have an admissible, higher-than-identity literal replacement under the released margin. Six of those replacements have usable reference segments. They recover two partitions and lose two. The rule fallback remains a diagnostic. [Tensor-verified audit](validity.json)

## Reproduce

Restore the native evaluator, published Arabic Q8, pinned Arabic replay, and archived `ar.refresh.pt` and `ar.affix.pt` checkpoints using the [splitter input recipe](../arabic-split-choice/README.md#reproduce). Retain the pinned primary [WikiNews POS reference](../arabic-wikinews/README.md#reproduce) and [NoorGhateh XML](../arabic-noorghateh/README.md#reproduce).

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_literal_selection.py
seal=$(sha256sum ar.literal-selection-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_literal_selection.py --evaluate-seal "$seal" \
    --wikinews WikiNews.pos.ref --noorghateh NoorGhateh_wordsxml.xml
```

To reproduce the incompatible-rule audit, also restore the archived `ar.split.pt` release checkpoint and run `python tools/nlp/arabic_literal_validity.py`. The program checks all three F32 splitter tensors against the released GGUF before comparing logits and native traces on the permitted development panels.

To reproduce the composition, also restore the published contextual GGUF, ChainBank CSV, verified inflections and lexical selector receipts used by the [catalog scorer](../arabic-catalog-pos/README.md#reproduce). Place the lexical fit, evidence and scores under `ar.lexical-pos-{fit,evidence,scores}.json`. Run `python tools/nlp/arabic_literal_composition.py "$seal"` with the same sealed clitic fit.
