# Arabic POS reranking with morphological evidence

Morphology improved the reranker's development score by two additional tags
over the confidence control. On held-out PADT it lost two correct tags
against the released Q8. On PUD it gained three. Both rerankers remain experimental.

## Hosted results

| Supplied-token panel | Scored tags | Released Q8 | Confidence | Morphology | Top-three oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindawi, two reserved works | 27,997 | 26,093 | 26,083 | 26,085 | 27,778 |
| PADT | 23,537 | 22,310 | 22,309 | 22,308 | 23,434 |
| PUD | 20,747 | 16,430 | 16,430 | 16,433 | 17,910 |

Morphology repaired three PADT tags and introduced five errors. On PUD it
repaired five and introduced two. Both paired 95% sentence-bootstrap
intervals contain zero. Raw span and POS F1 is 94.73% on PADT and 62.23%
on PUD for the morphology arm, compared with 94.75% and 62.23% for the
released Q8. [Full, overlap-screened and paired results](scores.json)

The correct tag is among the Q8 model's top three for 1,124 of its 1,227
PADT errors. That gives a 99.56% ceiling with perfect selection. On PUD,
perfect selection reaches 86.33%. The analyzer proposes the reference tag
for 1,467 additional PUD errors outside the top three. Even the combined
ceiling on PUD reaches only 93.40%. Better modern Arabic labels would help
test where the model needs a different ranking and where it needs new
candidate tags. [Blind modern Arabic annotation packet](../arabic-split-distillation/README.md#modern-arabic-annotation-panel)

## Fit and controls

The released Arabic Q8 supplies the three highest scoring POS classes for each
written token. We fit two logistic rerankers on the same permitted Hindawi
development works. One uses POS scores, class pairs and simple spelling shape.
The other adds the native Camel Morph candidate count and support for the two
tags in each comparison. Both consider the same alternatives and preserve
punctuation and symbol predictions. The analyzer uses the pinned CC BY 4.0
proofing database with backoff disabled.

The fit compares the top tag with each of the next two tags when exactly one
matches the permitted reference. The reranker chooses the alternative with the
highest fitted score above its threshold, or retains the top tag. Work-level
cross-validation holds out each Hindawi work in turn. We drop any development
sentence sharing a normalized sentence or five-word sequence with the full
training partition or the other work.

Threshold selection maximizes aggregate cross-work gains while requiring
nonnegative change on each work. Ties favor the higher threshold. The
confidence model chose 0.60 and gained 11 decisions across the two held-out
development folds. The morphology model chose 0.55 and gained 13. Both
rerankers were refit on the two screened works and sealed before independent
evaluation. The released Q8 had already seen these development works during
earlier model selection. [Fit and threshold grid](fit.json)

We evaluate both choices against the same released model on two reserved
Hindawi works, PADT and PUD. PADT and PUD are evaluation-only and have been
used in earlier experiments. The overlap screen drops whole sentences with
a normalized sentence or five-word sequence shared with the permitted
training or development data. Raw F1 counts a prediction as correct only
when its UTF-8 span and POS both agree with the reference. The oracle uses
the reference labels to measure what selection among the same three tags
could recover.

## Independent classical and modern passage audit

Rayhana Al-Ansari's version 2.0 evaluation deposit contains manually reviewed
POS case tables generated around each system's tokenization. We use its
single-class Stanza reference rows, including corrected cases, and require
their surface forms to align with original source byte ranges. Ambiguous or
compound reference rows are excluded. The comparison retains only exact
byte spans from CrispEmbed's native tokenizer and reports how many such
spans it finds. CCONJ and SCONJ both map to the deposit's CONJ. The audit
measures conditional accuracy on common spans. [Dataset and citation](https://doi.org/10.5281/zenodo.25401656)

| Overlap-screened passages | Passages | Aligned references | Matched written spans | Written-span POS | Matched component spans | Component POS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Arabic | 33 | 5,785 | 3,380 | 73.31% | 5,414 | 79.81% |
| Modern Arabic | 24 | 6,010 | 4,006 | 81.98% | 5,622 | 84.45% |
| Combined | 57 | 11,795 | 7,386 | 78.01% | 11,036 | 82.18% |

Literal component output matches 3,650 more reference spans than written-token
output, increasing coverage from 62.62% to 93.57% on the screened passages.
The accuracy columns use their own matched subsets. On the hadith subset,
the component path scores 932 of 1,232 matched spans. It scores 767 of 950
in the jurisprudence subset. Both rerankers lose one correct written-span
tag across the combined screened passages. [Counts by subject and screen](passages.json)

The publisher releases the case tables under CC BY 4.0, with separate terms
for third-party source passages. The evaluator reads those passages only to
verify source alignment and publishes counts. The audit archive and its POS
reference are outside training and threshold selection. It covers excerpts
across five classical subject areas, including hadith and jurisprudence, and
five modern subject areas. The selected passages and alignment policy limit
what can be inferred about broader genre accuracy.

## Reproduce

Restore the verified `ar.soft.jsonl` and the released Q8 from the
[web model manifest](../../../../examples/wasm-nlp/models.json) as
`baseline/ar.gguf`. Restore `ar.cmorph` from the pinned proofing artifact.
The scripts verify the native model, corpus and database hashes. Use a hosted
Linux worker. [Corpus preparation](../../../../tools/nlp/V3.md) · [Proofing database](https://huggingface.co/cstr/camel-morph-msa-v1.0/resolve/d5364e04af7a40b0c9044ed127606e585be15272/proofing-bin/camel_morph_msa_v1.0.proofing.cmorph)

```sh
git submodule update --init ggml
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree
cmake -S tools/arabic_morph -B build-morph -DCMAKE_BUILD_TYPE=Release
cmake --build build-morph --parallel 2 --target crispembed-ar-morph-cli test-arabic-morph
python -m pip install gguf==0.17.1 scipy
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_morph_rerank.py
seal=$(sha256sum ar.morph-rerank-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_morph_rerank.py --evaluate-seal "$seal"
python tools/nlp/arabic_passage_audit.py arabic-audit.zip --evaluate-seal "$seal"
```

For the final command, save the original version 2.0 Zenodo ZIP as
`arabic-audit.zip`. [Versioned archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

Colab CPU built the tools from CrispEmbed `97463180d445398a265ae59d423354377b57340d`
and ran both native NLP suites and the morphology contract. The experiment
uses the existing released Q8 and analyzer database. Both fits are diagnostic
postprocessors.
