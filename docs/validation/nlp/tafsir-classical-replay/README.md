# Classical Arabic prose replay for Qurʾanic POS

Classical replay reaches **91.79% and 93.04%** agreement on the six projected categories over 10,264 pointed words in 22 reserved surahs. It gains 67 and 28 correct decisions over the matched Tafsir continuations. [Fit receipt](fit.json) · [Native scores](scores.json)

| Benchmark | Seed 301230 prior | Matched Tafsir | Classical | Seed 301231 prior | Matched Tafsir | Classical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointed, all six groups | 91.70% | 91.13% | **91.79%** | 92.24% | 92.77% | **93.04%** |
| Pointed, unseen normalized forms | **88.17%** | 86.98% | 87.06% | 88.95% | 88.56% | **88.99%** |
| Vowels removed, all six groups | **92.76%** | 92.69% | 91.68% | 93.01% | **93.25%** | 92.62% |
| Vowels removed, unseen normalized forms | **89.93%** | 89.46% | 86.80% | 89.97% | **90.10%** | 89.29% |
| PADT, supplied-token UPOS | 94.66% | 94.73% | 94.67% | 94.68% | 94.63% | 94.62% |
| PUD, supplied-token UPOS | 79.09% | 78.93% | 79.10% | 79.09% | 78.90% | 79.08% |
| PADT, raw span and POS F1 | 94.60% | 94.69% | 94.62% | 94.63% | 94.57% | 94.57% |
| PUD, raw span and POS F1 | 62.26% | 62.02% | 62.16% | 62.20% | 62.07% | 62.17% |

With vowels removed, the classical fits lose 104 and 64 decisions against their matched Tafsir controls. On 2,334 unlabelled normalized spellings they lose 62 and 19 decisions. The stronger Tafsir control adds 24 unpointed decisions to its starting checkpoint and needs 180 more to reach 95% on the full panel.

The paired 95% surah intervals for the gains over the matched controls on all pointed groups are +0.10 to +1.64 and +0.07 to +0.48 percentage points. With vowels removed the intervals are −1.97 to −0.45 and −0.87 to −0.40 points.

On 3,380 screened classical spans from the independent Al-Ansari archive, the classical arms add 19 and 13 correct decisions over the controls. Both add seven over their starting checkpoints. On 4,006 modern spans they add 13 and 18 over the controls. The published contextual model scores 2,517 classical and 3,300 modern decisions. The classical fits score at most 2,503 and 3,295, respectively. All new checkpoints remain experimental.

## Tensor precision

The mixed exports preserve all 1,760 development decisions across the two classical fits. All-Q8 differs on eight pointed decisions. Both recipes reproduce all 79 decisions per seed in the older `crispembed-diff-arabic` probe. Maximum absolute logit drift on the wider development panel falls from 1.12244 to 0.02383 with the F16 arithmetic matrices and character lookup table. The mixed files occupy 13,993,792 bytes each. C++ Arabic contract and dependency-tree checks passed on Colab.

## Training sources

The experiment uses the original Arabic texts of al-Ḫwārizmī's *Mafātīḥ al-ʿulūm* and Ibn al-Ǧawzī's *Aḫbār al-ḥumqā* from the pinned CrispFolio Hallberg supplement. The source authors' texts are identified as public domain in the Hindawi colophons. Hallberg's corpus release is CC BY 4.0. The comparison uses lines 75–1567 and 98–2364, respectively, in the verified TXT editions. These ranges begin with the main text after the front matter. The filter removes leading footnotes and indented lines and strips inline editorial note markers. The surviving passages can include unmarked quotations or verse. The whole Cheikho edition is reserved for a future annotation comparison. [CrispFolio edition and licence record](https://github.com/CrispStrobe/CrispFolio/blob/23b9730076370b8290b3dc8d6918f888ab253207/docs/hq-arabic-etexts.md#hq-ar-06--three-additional-classical-editions) · [Hallberg v1](https://doi.org/10.5878/7rbh-gy93)

Candidate sentences are screened by normalized whole-sentence and five-word fingerprints against Arabic replay, the Tafsir fit and reserved surahs, Cheikho, PADT/PUD test strings and the independent Al-Ansari passage texts. Only the test strings and token surfaces enter the exclusions. Later evaluation uses their annotations. The two training editions contribute automatic labels on normalized forms absent from the labelled Tafsir fit. Three predictors must agree on the exact UPOS tag with at least 0.8 confidence each. They are the published general Arabic model and the two previous rare-form fits, which share a training lineage. The accepted tags are mapped to the nominal and finite-verb groups used by the Tafsir experiment. [Rare-form checkpoints](../tafsir-rare-forms/README.md)

| Work | Sentences after screening | Eligible word occurrences | Nominal labels | Finite-verb labels |
| --- | ---: | ---: | ---: | ---: |
| Al-Ḫwārizmī | 1,419 | 13,268 | 6,796 | 1,308 |
| Ibn al-Ǧawzī | 1,242 | 10,438 | 2,996 | 1,516 |
| Total | 2,661 | 23,706 | 9,792 | 2,824 |

The 12,616 labels are automatically supervised target occurrences. The receipt pins the source bytes, the three predictors, and the full sequence of accepted labels used to construct the auxiliary pools. [Corpus receipt](corpus.json)

The reserved Cheikho collection has since supplied a model-blind 27-passage review packet with a separate 11-passage model-assisted pilot. [Independent review packet and diagnostic scores](../cheikho-pos-review/README.md)

## Matched comparison

Each seed starts from its previous rare-form checkpoint. The control draws auxiliary contexts from difficult rare words in the screened Tafsir fit. The classical arm draws from the new agreement labels. They use the same 512 updates, ordinary Tafsir batches, general replay examples, loss weights and preserved starting-model probabilities. The auxiliary batch contains 12 nominal and 12 finite-verb targets in both arms. Identical class and expanded sentence-length bands are drawn from strata present in both pools. The selected word's lookup ID is masked and its characters and sentence context remain visible.

The evaluation repeats the original 22 held-out surahs with and without vowel marks, the subset of unlabelled normalized spellings, and the PADT, PUD and Al-Ansari cross-checks. The data-source contrast includes the quality of automatic labels. These results measure the value of the classical source and its labels as a training package.

## Reproduce

Use the prior rare-form continuation setup and its two verified `tafsir-rare-forms/SEED/rare/final.pt` and `ar-mixed.gguf` pairs. Save version 2.0 of the independent Al-Ansari archive as `arabic-audit.zip`. [Versioned archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python -u tools/nlp/tafsir_classical_replay.py tafsir-aligned.jsonl --audit-archive arabic-audit.zip
seal=$(sha256sum ar.tafsir-classical-replay-fit.json | cut -d' ' -f1)
python -u tools/nlp/tafsir_classical_replay.py tafsir-aligned.jsonl --audit-archive arabic-audit.zip --evaluate-seal "$seal"
```
