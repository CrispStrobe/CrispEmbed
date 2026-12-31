# Rare unpointed words in Qurʾanic Arabic POS

Targeted replay reaches **92.76% and 93.01%** agreement on the six projected categories after removing vowel marks, up from 90.63% and 90.66% in the starting checkpoints. The better fit needs 204 more correct decisions to reach 95% on the 10,264-word panel. [Fit receipt](fit.json) · [Native scores](scores.json)

| Benchmark | Seed 301230 prior | Uniform | Rare | Seed 301231 prior | Uniform | Rare |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vowels removed, all six groups | 90.63% | 92.35% | **92.76%** | 90.66% | 92.43% | **93.01%** |
| Vowels removed, unseen normalized forms | 86.72% | 88.52% | **89.93%** | 86.50% | 88.90% | **89.97%** |
| Pointed, all six groups | 91.59% | 91.63% | **91.70%** | 91.95% | **92.44%** | 92.24% |
| Pointed, unseen normalized forms | **88.52%** | 87.83% | 88.17% | 88.05% | 88.86% | **88.95%** |
| PADT, supplied-token UPOS | 94.68% | 94.68% | 94.66% | 94.71% | 94.68% | 94.68% |
| PUD, supplied-token UPOS | 79.14% | 79.08% | 79.09% | 79.24% | 79.15% | 79.09% |
| PADT, raw span and POS F1 | 94.67% | 94.64% | 94.60% | 94.68% | 94.63% | 94.63% |
| PUD, raw span and POS F1 | 62.16% | 62.15% | 62.26% | 62.20% | 62.13% | 62.20% |

The rare arm adds 42 and 60 correct unpointed decisions over uniform replay. The 95% paired surah intervals are −0.36 to +0.92 and +0.28 to +0.99 percentage points. On the 2,334 test words without a labelled normalized spelling in the Tafsir training fold, it adds 33 and 25 decisions over uniform replay and 75 and 81 over the starting checkpoints. The intervals for the gains over uniform replay in that subset are +0.54 to +2.39 and +0.56 to +1.66 points. The pointed comparison against uniform replay gains seven and loses 20 decisions.

On the independent Al-Ansari passages, the rare arms score 73.61% and 73.85% across 3,380 classical spans and 82.03% and 82.10% across 4,006 modern spans. The published contextual model scores 74.47% and 82.38%. Both rare arms also lose supplied-token PADT and PUD decisions against their starting checkpoints. The checkpoints remain experimental after those transfer losses.

## Tensor precision

The mixed exports preserve all 1,760 development decisions across the two rare fits. Q8 changes six pointed decisions on the wider panel and reproduces all 79 decisions per seed on the older `crispembed-diff-arabic` probe. The widest development-panel logit error falls from 0.97886 in Q8 to 0.02579 with the F16 arithmetic matrices and character lookup table. The mixed files occupy 13,993,792 bytes each. The native Arabic contract and dependency tree tests passed on Colab.

## Matched training

The preceding spelling transfer experiment improved pointed agreement and lost accuracy when vowels were removed from words whose normalized spellings had no labels in the Tafsir training fold. This experiment starts both arms from the same seed's retention checkpoint and tests an auxiliary replay batch focused on that gap. [Prior experiment](../tafsir-retention/README.md)

Each update draws 12 nominal and 12 finite-verb targets in their unpointed sentence contexts. Both arms use the same sequence of target categories and expanded-sentence length bands. The uniform arm draws from all examples within each band. The rare arm draws from words seen at most twice in the labelled Tafsir training fold where the initial model predicts outside the projected group or assigns the group less than 0.8 probability. Both arms mask the selected word's lookup ID while preserving its characters and sentence context. The splitter runs before lookup masking. This scope measures the combined effect of targeting rarity and difficulty.

Each arm uses 512 updates, the same general Arabic replay and teacher distribution, and the same ordinary Tafsir batches in both spelling views. The added unpointed batch has weight 0.6. A second loss of weight 0.25 preserves the starting model's distribution on ordinary Tafsir training words where its prediction is allowed and the projected group mass is at least 0.8. The word table stays frozen. All training and difficulty selection use the original screened 2,919 training verses and permissible Arabic replay. The 22 test surahs supply the recurring held-out evaluation.

The native GGUF uses the previous F16 arithmetic matrices and adds F16 for the learned character table. Both seeds compare the export to PyTorch on the fixed precision panel and 48 development verses in both spellings. Plain Q8 participates in the precision comparison. The raw treebank pass reuses the already computed supplied-token decisions and runs native span inference on the original text.

## CrispFolio corpus review

The rights-reviewed Hallberg supplement provides editor-supplied Arabic text for theology, sciences, adab and philosophy. The corpus screen verifies each edition against the immutable CrispFolio mirrors and counts candidate sentences after normalized whole-sentence and five-word overlap checks against the Arabic replay and the Tafsir fit and reserved folds. Its counts measure source availability for annotation. Editorial introductions, quotations and work boundaries need human review before accepting passages. [CrispFolio edition and licence record](https://github.com/CrispStrobe/CrispFolio/blob/23b9730076370b8290b3dc8d6918f888ab253207/docs/hq-arabic-etexts.md#hq-ar-06--three-additional-classical-editions)

| Work | Sentences after screening | Word occurrences | Occurrences outside the labelled Tafsir vocabulary |
| --- | ---: | ---: | ---: |
| Al-Ḫwārizmī, *Mafātīḥ al-ʿulūm* | 2,193 | 27,018 | 18,473 |
| Ibn al-Ǧawzī, *Aḫbār al-ḥumqā* | 1,741 | 22,343 | 12,591 |
| Cheikho, *Four Graeco-Arabic Treatises* | 554 | 9,530 | 5,839 |
| Total | 4,488 | 58,891 | 36,903 |

The count uses the source tokenizer and excludes headings and fragments only where the existing length and citation filters catch them. The 4,488 sentences are an annotation pool. The matched fit uses its original pinned data. [Screening receipt](source-screen.json)

The follow-up trains on automatic agreement labels from a screened subset of al-Ḫwārizmī and Ibn al-Ǧawzī. It reserves Cheikho as a separate work for annotation. [Classical prose replay](../tafsir-classical-replay/README.md)

The new Averroes Müller 1859 witness adds unproofread, page-indexed CC BY 4.0 Arabic OCR. The Latin Pococke 1671 and Baeumker 1892–95 acquisitions provide public-domain facsimiles. ALCorpus witnesses supply alignment and lexical-equivalence data. These are candidates for separate Arabic and Latin reviews with explicit POS labels and whole-work splits. [Averroes OCR receipt](https://huggingface.co/datasets/cstr/crispfolio-sources/blob/a2cf35f988c9de4d749cb30ab536916581b87616/audit/historical-etext-25c08563d591059c7ca338c810b0f5ca0336d43782cbe42de5e712cccf1c03a1.json) · [Arabico-Latin edition pins](https://github.com/CrispStrobe/CrispFolio/blob/0d76f0d9bf7505d4be6a1e49db506102dc84ac91/tool/publish_arabico_latin.py) · [ALCorpus lexical evaluation](https://github.com/CrispStrobe/CrispFolio/blob/23b9730076370b8290b3dc8d6918f888ab253207/docs/alcorpus-evaluation.md)

## Reproduce

Restore the two retention `tafsir-retention/SEED/retention/final.pt` and `ar-mixed.gguf` pairs and the pinned CUDA, replay, alignment and C++ inputs from the previous experiment. Save version 2.0 of the independent Al-Ansari case archive as `arabic-audit.zip`. [Versioned archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -u tools/nlp/tafsir_rare_forms.py tafsir-aligned.jsonl
seal=$(sha256sum ar.tafsir-rare-forms-fit.json | cut -d' ' -f1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python -u tools/nlp/tafsir_rare_forms.py tafsir-aligned.jsonl --evaluate-seal "$seal" --audit-archive arabic-audit.zip
python tools/nlp/tafsir_source_screen.py tafsir-aligned.jsonl ar.tafsir-source-screen.json
```
