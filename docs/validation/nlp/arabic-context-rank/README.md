# Contextual Arabic POS reranking

The local neural ranker gains four correct tags on PADT and four on PUD.
Adding neighbor context improves selection on development and costs nine
correct PADT tags and five PUD tags against the published Q8. The contextual
ranker gains five tags on the separate passage audit. The 95% release gate
remains open.

## Hosted results

| Supplied-token panel | Scored tags | Released Q8 | Linear | Local neural | Contextual neural |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindawi, two reserved works | 27,997 | 26,093 | 26,086 | 26,099 | 26,083 |
| PADT | 23,537 | 22,310 | 22,309 | 22,314 | 22,301 |
| PUD | 20,747 | 16,430 | 16,440 | 16,434 | 16,425 |

On PADT, the contextual model repairs 59 tags and introduces 68 errors.
The local model repairs seven and introduces three. The contextual versus
local difference is −0.055 percentage points, with a paired 95% sentence
bootstrap interval of −0.145 to +0.034 points. The local model reaches
94.80% on supplied PADT tokens and 94.76% raw span and POS F1. The earlier
splitter chooser reaches 94.93% on supplied PADT tokens. [Full and overlap-screened results](scores.json) · [Splitter chooser comparison](../arabic-split-choice/README.md)

The independent passage audit contains 7,386 matched written spans across
57 overlap-screened passages. The published Q8 scores 5,762 correct tags,
the linear fit scores 5,762, the local fit scores 5,760 and the contextual fit
scores 5,767. The contextual fit adds three correct classical tags and two
modern tags. This small gain uses a matched-span comparison. [Passage evidence](passages.json)

The trained rankers see the same tag inventory and supervision as the frozen
tagger. A longer context window within that training setup improves the
development fit. The results point to independently annotated modern
sentences and clitic boundaries as the next source of signal. [Annotation packet](../arabic-split-distillation/README.md#modern-arabic-annotation-panel)

## Training

The released Arabic Q8 supplies three candidate POS tags for each written token.
The rankers learn to choose among those candidates while keeping the frozen
tagger and its splitter. The training sample contains up to 48,000 written
tokens per register. The book register comes from the permitted Hindawi works.
The modern register comes from IAHLT texts with teacher-projected POS labels.
Selection uses deterministic whole-sentence sampling from the training
partition. The receipt pins the training export and the selected row IDs by
digest. The released tagger previously trained on these sources, and the
reference POS labels are teacher-derived. They can preserve its errors and
annotation conventions. [Arabic source and training register](../distilled/README.md)

The sampled 5,412 sentences contain 95,999 written tokens. The fit uses the
83,557 tokens with a reference tag among the three candidates and an
eligible fallback. Of these, 3,558 have a reference tag below the original
top choice. [Sampling and label counts](fit.json)

The linear and local neural controls share the same spelling, score and
Camel Morph features. The contextual neural arm adds the frozen POS
distribution and spelling shape of up to two neighbors on either side.
A sentence boundary masks its neighbors. The native raw evaluator emits
those boundaries alongside each token's original UTF-8 span.

All arms optimize the same three-candidate loss on the same tokens, giving
threefold weight to examples whose reference tag differs from the original
prediction. A ranker adds a learned residual to the two alternatives'
native logit margins. The two neural models use one 48-unit GELU layer.
Each arm uses two seeds, eight epochs, and the mean of both models'
residual scores. Punctuation and symbol predictions are preserved.

Selection uses the two separate permitted Hindawi development works. It
requires a gain over the released Q8 across both works combined and no
loss on either work. The chosen setting is the earliest epoch with the
largest combined gain, with ties at that epoch favoring the larger margin.
A ranker with no qualifying setting backs off to the release. All settings
and model digests are sealed before opening external benchmarks.

| Reranker | Chosen epoch | Minimum residual-adjusted margin | First work gain | Second work gain |
| --- | ---: | ---: | ---: | ---: |
| Linear | 2 | 2.00 | 6 | 7 |
| Local neural | 6 | 1.50 | 9 | 9 |
| Contextual neural | 4 | 0.75 | 8 | 21 |

## Evaluation

The evaluation compares each selected ranker against the published model
and reports a direct contextual versus local neural comparison. The
reserved Hindawi test uses separate works. PADT, PUD and Al-Ansari are
evaluation-only, with their previous use recorded in the related reports.
The overlap screen drops whole sentences or audit passages with normalized
sentence or five-word sequence overlap against the permitted train or
development rows. The Al-Ansari results condition on matched native byte
spans. [Independent passage data and alignment protocol](../arabic-morph-rerank/README.md#independent-classical-and-modern-passage-audit)

## Reproduce

Use the [native POS and morphology setup](../arabic-morph-rerank/README.md#reproduce)
and the pinned `ar.soft.jsonl`, `ar.cmorph` and `baseline/ar.gguf`. The updated
native evaluator needs to be rebuilt for sentence-grouped raw diagnostics.
Colab CPU ran the native POS and morphology contract checks, training, and
inference using CrispEmbed `fc65481cbde6512205c968c2059f6527d1ea9a1f` with
the diagnostic and training changes in this comparison. The raw protocol
check confirms the grouped and original span modes return the same tags,
offsets and logits for the checked inputs.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_context_rank.py
seal=$(sha256sum ar.context-rank-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_context_rank.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```

Save the original Al-Ansari version 2.0 ZIP as `arabic-audit.zip`.
[Versioned archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)
