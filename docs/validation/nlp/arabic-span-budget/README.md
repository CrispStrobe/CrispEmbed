# Arabic split routing and remaining span errors

The [paired native evaluator](../arabic-paired-pos/README.md) provides the released and distilled analyses on identical UTF-8 input. This comparison selects a clitic partition for each written word while fixing its released POS decision. It also measures how many gold spans could benefit from tag changes at the predicted boundaries.

## Fit

Each candidate chooses between released and distilled partitions. It can accept any change, require an increase in component count or require a decrease. Each choice can additionally require agreement on the written POS or restrict the distilled nonrepresentative components to function tags. When using the distilled partition, the rule assigns the released written tag to the distilled representative. The file pins both GGUFs, the replay, native evaluator and both scorers.

The fit considers up to 9,000 written tokens apiece from two Hindawi development works and the modern replay sample used in the original comparison. The literary folds are screened against training. The modern sample comes from the earlier permitted replay and measures retention. It does not provide an independent generalization estimate. A rule qualifies if it improves the total number of exact literal partitions and has nonnegative change on each fold. The best eligible rule by total gain, then worst-fold gain, is sealed before evaluation.

## Scoring

The full and phrase-screened UD comparisons report supplied written POS and raw span and tag F1. The scorer rechecks the three previously published trace baselines and requires the routed arm to preserve written tags and spans exactly. Screened WikiNews and NoorGhateh use their original reference conventions.

PUD additionally reports screened news and Wikipedia subsets using the
published sentence ID prefixes. These are descriptive held-out slices.
[Arabic PUD source notes](https://github.com/UniversalDependencies/UD_Arabic-PUD/tree/c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87)

The error budget counts each labelled gold word as correct, missing an exact written span, or having the wrong tag on an exact span. Each gold component is counted as correct, missing an exact parent word, missing a matching component span within a matched parent, or having the wrong tag on a matched component span. The attribution requires the parent to match. Conventional global component F1 can give credit across a different parent partition. The report keeps both measurements. Nonliteral reference decompositions are masked in both component measures.

## Results

The sealed rule accepts the distilled partition whenever it differs from
the release. It keeps all released component tags if the partition agrees.
On a changed partition it keeps the released written tag and takes the
remaining tags from the distilled trace. This improves the number of exact
partitions by 8, 24 and 72 across the two literary folds and modern replay.

| System | PADT clitic F1 | PADT screened | PUD clitic F1 | PUD screened |
| --- | ---: | ---: | ---: | ---: |
| Released Q8 | 92.799% | 92.795% | 74.268% | 74.244% |
| Distilled Q8 | 93.640% | 93.636% | 74.823% | 74.808% |
| Distilled with released written POS | 93.516% | 93.511% | 74.692% | 74.675% |
| Routed components | 93.587% | 93.583% | 74.780% | 74.764% |

The routed arm preserves all released written predictions, including
22,310 correct tags of 23,537 on PADT and 16,430 of 20,747 on PUD with
supplied words. It gains 19 correct component tags on PADT and 18 on PUD
over the earlier composition at identical component boundaries. It raises
screened WikiNews span and tag F1 from 49.402% to 50.126% under the original
reference convention and ties NoorGhateh at 57.362%.

| Routed error count | PADT | PUD |
| --- | ---: | ---: |
| Written tag wrong on exact written span | 1,231 | 3,638 |
| Reference written span missing | 3 | 4,984 |
| Component tag wrong on exact span, any parent | 1,012 | 3,943 |
| Reference component span missing, any parent | 719 | 1,448 |
| Component F1 ceiling with perfect tags at current spans | 97.369% | 93.981% |

A component can match the reference even when its written parent is grouped
differently. On PUD, 3,300 of 15,356 correct component tags match across
a different written grouping. Of the 3,638 written errors on exact spans,
1,068 are PROPN tagged X and 449 are PROPN tagged NOUN. Tagging those cases
requires reviewed name and common-noun contexts. Even perfect component
tags would miss 95% F1 on PUD at these boundaries.

Screened PUD news improves from 74.367% to 74.925% and Wikipedia from
74.130% to 74.615%. With perfect tags and fixed boundaries, news reaches
at most 93.240% and Wikipedia reaches 94.631%. In the exact written-span
scoring, the model labels 448 news proper nouns and 609 Wikipedia proper
nouns as X. Reviewed names would help both slices. News has less reliable
component boundaries and needs a separate boundary check.

Kaggle CPU passed the three native contracts and the archived parity
checks. The first run failed the supplied-score assertion because in-memory
error tuples were compared directly to JSON lists. The replay compares
canonical JSON and reproduced the archived counts.

[Sealed calibration](fit.json) · [Evaluation and error counts](scores.json)

## Reproduce

Restore the native evaluator and pinned inputs from [the paired comparison](../arabic-paired-pos/README.md#reproduce). Keep PADT, PUD, WikiNews and NoorGhateh outside the calibration inputs.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tools/nlp/arabic_span_budget.py
seal=$(sha256sum ar-span-budget/fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_span_budget.py --evaluate-seal "$seal"
```
