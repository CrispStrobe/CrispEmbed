# Qurʾanic Arabic with explicit grammatical labels

Adding four grammatical categories raised pointed agreement to **89.78% and 89.59%** across two seeds, from **77.63% and 77.26%** in the matched continuations. The comparison covers 10,264 labelled words in 1,110 verses from 22 reserved surahs. The candidate checkpoints remain experimental. [Training receipt](fit.json) · [Native scores](scores.json)

| Benchmark | Published contextual | Seed 301230 control | Seed 301230 grammar | Seed 301231 control | Seed 301231 grammar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointed, all six groups | 74.86% | 77.63% | **89.78%** | 77.26% | **89.59%** |
| Vowel marks removed, all six groups | 87.28% | 89.52% | **90.09%** | 89.74% | **90.68%** |
| Pointed, nominal and finite verb | 87.79% | **91.21%** | 89.14% | **91.33%** | 89.19% |
| Vowel marks removed, nominal and finite verb | 88.36% | **90.75%** | 89.39% | **91.20%** | 90.05% |
| PADT, supplied-token UPOS | 94.63% | 94.63% | 94.71% | 94.65% | 94.66% |
| PUD, supplied-token UPOS | 78.90% | 78.71% | 78.78% | 78.61% | 78.72% |
| PADT, raw span and POS F1 | 94.55% | 94.61% | 94.68% | 94.62% | 94.61% |
| PUD, raw span and POS F1 | 62.26% | 62.21% | 62.23% | 62.20% | 62.23% |

On the pointed six-group panel, the paired gains over control were +12.15 and +12.33 percentage points, with 95% intervals of [+10.66, +13.30] and [+10.61, +13.65]. With vowels removed, the gains were +0.57 and +0.94 points, with intervals of [−0.09, +1.09] and [+0.29, +1.41].

| Pointed category | Test words | Published contextual | Seed 301230 grammar | Seed 301231 grammar |
| --- | ---: | ---: | ---: | ---: |
| Preposition | 795 | 122 | 770 | 775 |
| Coordinating conjunction | 122 | 0 | 120 | 119 |
| Explicit particle | 280 | 15 | 249 | 219 |
| Pronominal form | 507 | 32 | 446 | 448 |
| Nominal | 5,325 | 4,682 | 4,686 | 4,712 |
| Finite verb | 3,235 | 2,833 | 2,944 | 2,923 |

Most of the pointed gain comes from the added groups. Each grammar fit loses at least 3.04 points on pointed nominals against its matched continuation. Each loses 24 or more PUD tags against the published contextual model. The general Arabic release scores 94.79% on PADT and 79.19% on PUD. The projected six-group score remains below 95% in both spelling views.

The follow-up uses confidence-gated training targets shared across the two spelling views and reaches 91.59% and 91.95% on the pointed six-group panel. [Matched follow-up](../tafsir-retention/README.md)

## Tensor precision

Both Q8 exports match the PyTorch checkpoint on the existing 79-token panel. Each misses two of 440 pointed decisions on the wider development panel. Mixed precision recovers all 440 pointed decisions and matches all 440 decisions with vowels removed in both seeds. The maximum absolute logit difference on the pointed development panel falls from 1.5801 to 0.2778 in the first seed and from 0.7857 to 0.1715 in the second. The mixed file occupies 13,985,472 bytes, up from 12,961,888 bytes for Q8. One matched control still differs from its reference on one pointed decision after mixed quantization. The experiment measures this tensor recipe as a group. It leaves individual tensor necessity unresolved.

## Sources and labels

The experiment uses the two pinned CrispFolio exports of Tafsir Center for Qurʾanic Studies' morphology and word syntax annotations, licensed under CC BY 4.0. The alignment verifies both file hashes and matches verse, word ordinal, spelling and index term before joining the two sources. [Input manifest](../../../../tools/nlp/tafsir_sources.json) · [Tafsir Center dataset](https://huggingface.co/datasets/tafsircenter/tafsir-mcp-data) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Projected group | Allowed Universal POS tags |
| --- | --- |
| Nominal | ADJ, NOUN, NUM, PROPN |
| Finite verb | AUX, VERB |
| Preposition | ADP |
| Coordinating conjunction | CCONJ |
| Explicit particle | PART |
| Pronominal form | DET, PRON |

Each added label requires one morphology anchor covering the full written word and an explicit opening syntax description. If the description quotes an expression, it must quote that same written word. The rules omit prefixed components whose anchors cover only a stem and descriptions with explicit alternatives. The particle group includes selected negative, prohibitive, interrogative, emphatic and attention particles. The pronominal group includes selected independent or separation pronouns, relative forms and demonstratives. The first two groups use the previously published stem projection. Agreement is measured on these projected labels. Full UPOS, syntax and entity quality require separate gold annotations. [Original stem projection](../tafsir-encoder/README.md)

## Matched training and native verification

Both arms start from the published contextual Tafsir GGUF. Each seed uses the same fixed draws of 8,000 screened replay sentences and both spelling views of 2,919 training verses. The second view strips short vowels, tanwīn, shadda, sukūn and superscript alif. Whole-sentence and five-word fingerprints screen against both reserved surah folds. Surah numbers ending in 0 or 5 supply the test set. Those ending in 1 or 6 supply development. The remaining surahs supply training. Both arms update the contextual encoder and POS classifier for 384 AdamW steps, with supervised replay, temperature-2 KL replay against the starting model and a nominal and finite-verb loss at weight 0.5. The grammar arm adds a loss over the four new groups at weight 0.35. Both arms freeze the word embedding table.

The score uses the fixed endpoint of each arm. The evaluation verifies the fit and GGUF digests before loading the test labels. The mixed GGUFs retain the POS linear matrices and the arc projection in F16. The word and learned character embeddings use Q8_0. The comparison checks the word table and non-POS payloads byte for byte against the published model. Native UPOS logits are measured against the PyTorch checkpoint on the existing precision panel and 48 development verses in both spelling views. The paired intervals use 10,000 resamples of complete surahs or treebank sentences. Raw treebank scores measure simultaneous UTF-8 span and POS agreement on the alignable subset.

## Reproduce

Use the [continuation setup](../../../../tools/nlp/V3.md), including the exact `ar.soft.jsonl`, `ar.split.pt` and `ar_v2_md-f32.gguf` hashes recorded in the fit. Save the general Arabic model from [models.json](../../../../examples/wasm-nlp/models.json) as `baseline/ar.gguf` and the contextual Tafsir variant from [variants.json](../../../../examples/wasm-nlp/variants.json) as `baseline/ar-tafsir-encoder.gguf`. The fit uses CUDA PyTorch. The native build targets are `eval-crisp-ar`, `crispembed-quantize` and `crispembed-diff-arabic`.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python -u tools/nlp/tafsir_grammar.py tafsir-aligned.jsonl
seal=$(sha256sum ar.tafsir-grammar-fit.json | cut -d' ' -f1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python -u tools/nlp/tafsir_grammar.py tafsir-aligned.jsonl --evaluate-seal "$seal"
```
