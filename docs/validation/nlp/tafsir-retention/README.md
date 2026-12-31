# Qurʾanic Arabic POS retention across spellings

The retention fit reaches **91.59% and 91.95%** agreement on the six projected categories over 10,264 pointed words from 22 reserved surahs. It gains 186 and 242 correct decisions over the prior grammar fit, and 56 and 101 over the new matched continuation. [Fit receipt](fit.json) · [Native scores](scores.json)

| Benchmark | Published contextual | Seed 301230 prior | Matched continuation | Retention | Seed 301231 prior | Matched continuation | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointed, all six groups | 74.86% | 89.78% | 91.05% | **91.59%** | 89.59% | 90.97% | **91.95%** |
| Vowels removed, all six groups | 87.28% | 90.09% | 89.51% | **90.63%** | 90.68% | 89.42% | 90.66% |
| Pointed, nominal and finite verb | 87.79% | 89.14% | 90.01% | **90.67%** | 89.19% | 90.07% | **91.10%** |
| PADT, supplied-token UPOS | 94.63% | 94.71% | 94.63% | 94.68% | 94.66% | 94.70% | 94.71% |
| PUD, supplied-token UPOS | 78.90% | 78.78% | 79.12% | 79.14% | 78.72% | 79.23% | 79.24% |
| PADT, raw span and POS F1 | 94.55% | 94.68% | 94.58% | 94.67% | 94.61% | 94.66% | 94.68% |
| PUD, raw span and POS F1 | 62.26% | 62.23% | 62.12% | 62.16% | 62.23% | 62.24% | 62.20% |

On the six-group panel, the paired 95% surah intervals over the matched continuations are +0.24 to +0.92 and +0.68 to +1.45 percentage points for pointed words. With vowel marks removed, the fits gain 115 and 127 decisions over the matched continuations. They gain 55 and lose two decisions, respectively, against the prior grammar fits.

Among the 2,334 test words without a labelled normalized spelling in the Tafsir training fold, the retention arm gains 31 and 39 pointed decisions over the matched continuations. It gains 24 and seven over the previous grammar fits. With vowels removed, it loses 11 and 31 decisions against those previous fits.

Targeted replay in the follow-up raises agreement on those unpointed words to 89.93% and 89.97%. [Rare unpointed replay](../tafsir-rare-forms/README.md)

Both continuations recover most of the prior grammar fits' PUD losses on supplied tokens. The retention arm adds three and one PUD decisions over the matched continuation. The general Arabic release scores 94.79% on PADT and 79.19% on PUD. On the screened Al-Ansari passages, the retention fits score 73.64% and 73.85% across 3,380 classical spans and 81.90% and 82.08% across 4,006 modern spans. The published contextual model scores 74.47% and 82.38%. The two new checkpoints remain experimental after those transfer losses and the shortfall against 95% on the Qurʾanic panel.

## Tensor precision

| Recipe | Bytes | Seed 301230 maximum logit error | Seed 301231 maximum logit error | Exact decisions across both seeds |
| --- | ---: | ---: | ---: | ---: |
| All Q8 | 12,961,888 | 1.09351 | 0.89387 | 1,759 / 1,760 |
| Published mixed recipe | 13,985,472 | 0.26329 | 0.15072 | 1,759 / 1,760 |
| Mixed with Q8 character encoder | 13,927,872 | 0.76409 | 0.65458 | 1,759 / 1,760 |
| Mixed with Q8 sentence encoder | 13,094,592 | 0.50692 | 0.64671 | 1,759 / 1,760 |
| Mixed with Q8 UPOS projections | 13,919,008 | 0.50494 | 0.50637 | 1,759 / 1,760 |
| Mixed with F16 character lookup | 13,993,792 | **0.02372** | **0.03207** | **1,760 / 1,760** |

This compares PyTorch with C++ on 48 development verses per seed in each spelling view. Adding F16 for `pos.char.weight` costs 8,320 bytes and recovers the first seed's missing pointed decision. The F16 arithmetic matrices stay in place for that recipe. The word table stays Q8 and the syntax, entity and splitter payloads match the published contextual model byte for byte. The held-out accuracy rows use the existing mixed recipe. The fixed 79-token `crispembed-diff-arabic` probe remains in the receipts, and the native Arabic contract and dependency tree tests passed on Colab.

## Training

The first grammar experiment improved four Qurʾanic word categories by supervising aligned Tafsir Center syntax labels. It lost about two points on pointed nominal and finite-verb labels against the matched continuation. This follow-up compares a new continuation with a fit that uses the best supported prediction across two spellings of each training word. [First grammar experiment and Tafsir Center credits](../tafsir-grammar/README.md)

Each new arm starts from its seed's previous grammar checkpoint and uses the same 512 updates, 8,000 screened replay sentences and training verses. Ordinary replay uses the hard labels and the published general Arabic model's probability distribution at temperature 2. On the Qurʾanic words, the original marginal losses use weights 0.5 for the nominal and finite-verb categories and 0.35 for the four new groups. The word embedding table stays frozen.

The retention arm adds a loss on the matched continuation's predictions for nominal and finite-verb labels and on the prior grammar fit's predictions for the four new groups. Each teacher must predict an allowed tag and place at least 0.7 probability on that target group. The fit uses the prediction with higher target mass across pointed and unpointed versions of the same word. It maps both predictions through their own splitter decisions, then aligns them by original word index. Identical targets are used for both spellings. The additional losses have weights 0.6 and 0.35, respectively. All teacher forwards use screening-approved training rows. Both GGUFs run a single native POS forward pass.

The data, labels and surah folds come from PR #427. CrispFolio's recent Arabic demonstrative and genitive work supplies reader rules and annotated checks for those constructions. The fit uses the existing Tafsir alignment. [CrispFolio reader documentation](https://github.com/CrispStrobe/CrispFolio/blob/2559338cafbd1add4ad3f2b4790badac2d3204b8/docs/crispnlp.md)

## Evaluation

Native tests use both spellings on the 22 previously reserved surahs. A second report measures the subset whose normalized whole-word forms have no label in the screened Tafsir fit. PADT and PUD measure supplied-token UPOS and raw span and tag F1. The independent Al-Ansari case archive tests transfer on classical and modern passages separately. That evaluation scores shared native UTF-8 spans with exact aligned reference labels, collapsing both conjunction tags to the source's CONJ. It excludes normalized overlaps against the original replay inputs and the Tafsir training verses. [Independent archive](https://doi.org/10.5281/zenodo.25401656)

## Reproduce

Use the CUDA and C++ setup and pinned inputs from the first grammar experiment. Restore its four `tafsir-grammar/SEED/ARM/final.pt` and `ar-mixed.gguf` pairs, which the continuation verifies against the published fit receipt. Save the original Al-Ansari 2.0 archive as `arabic-audit.zip`. [Versioned archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u tools/nlp/tafsir_retention.py tafsir-aligned.jsonl
seal=$(sha256sum ar.tafsir-retention-fit.json | cut -d' ' -f1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python -u tools/nlp/tafsir_retention.py tafsir-aligned.jsonl --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
