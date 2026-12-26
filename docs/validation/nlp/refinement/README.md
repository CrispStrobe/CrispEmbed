# Compact POS refinement

These experimental files use the existing CrispEmbed v3 architecture. The original model IDs and files remain available. [Measurements](candidates.json) compare each candidate with the corresponding published compact Q8 model. The same test sentences, masks and supplied boundaries were used for both predictions.

| GGUF | Previous POS | Candidate POS | Raw span and POS F1 | Fixed | Regressed | Change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| grc_v3_expanded-q8_0.gguf | 85.25% | 87.50% | 87.44% | 1,083 | 612 | +2.25 [1.79, 2.70] |
| grc_v3_expanded-mixed.gguf | 85.25% | 87.48% | 87.41% | 1,081 | 615 | +2.23 [1.77, 2.67] |
| he_v3_components-q8_0.gguf | 90.62% | 91.27% | 90.28% | 28 | 16 | +0.65 [−0.05, 1.33] |

## Training and interpretation

The [expanded Greek input](grc.expand.jsonl.receipt.json) uses the same pinned training works by Plato and Aristotle and MACULA SBLGNT. Removing the training caps increased the supply to 505,609 Greek words. Including punctuation and other tokens, 108,145 targets were supplied and 483,102 came from the teacher. The development and test rows remained byte-identical. The character and sentence tagger trained from scratch for [14 epochs](grc.pos.json). Both the amount of data and the training schedule changed. On 20,924 scored Perseus tokens the expanded Q8 model made 471 additional correct predictions.

The [Hebrew experiment](he.components.jsonl.receipt.json) retained the original vocabulary and added 58,613 component targets. It replayed 1,939 sentences with predicted expansions, including human-labelled Knesset examples. [Development selection](he.refined.json) used the deployed splitter. The measured gain on 1,844 Knesset tokens is uncertain. This parliamentary test does not measure biblical usage.

The intervals use 10,000 paired sentence resamples with seed 261226. They describe sampling uncertainty on these corpora. Neither candidate meets 95%. Check unfamiliar genres independently. These weights are MIT licensed. Preserve the source credits with redistributions, including the original compact release notices.

## Precision

The Greek F32 output matched all 143 reference decisions. Q8 kept the arc projection in F16 and matched 142. Preserving the character matrices in F16 restored all 143 decisions for 63,968 extra bytes. The mixed file scored five fewer correct tokens on Perseus. Hebrew Q8 matched 45 of 45 panel decisions. Panel agreement measures numerical fidelity separately from accuracy.

[Training recipe](https://github.com/CrispStrobe/CrispEmbed/blob/feature/crisp-arabic/tools/nlp/V3.md) · [Original models and credits](https://huggingface.co/cstr/CrispNLP-GGUF/tree/87678f0c067aca28ae0e8730777e9a775290ea35)

## Downloads and desktop selection

[GitHub prerelease](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-refinement) · [Hugging Face snapshot](https://huggingface.co/cstr/CrispNLP-GGUF/tree/b077e72a6a20e0814ed8a4982213e0e1cd4d6127/refinement) · [SHA-256](SHA256SUMS)

CrispEmbed recognizes `nlp-grc-v3-expanded`, `nlp-grc-v3-expanded-mixed` and `nlp-he-v3-components`. CrispFolio and CrispOffice select the experimental Q8 files when launched with `CRISPNLP_REFINED=1`. Install the selected files before going offline. Unset the variable and restart to use the original files again. Both desktop apps require the standalone `crisp-ar` executable.

## What improved accuracy?

The [complete experiment record](refinement.json) includes the development curves, per-tag errors, source hashes and paired comparisons. All five continuation runs used six additional epochs. Projecting each run back to the original data format reproduced its v3 training input hash. Epoch selection used development scores with the original checkpoint as epoch zero. The [Arabic](ar.components.jsonl.receipt.json), [Persian](fa.components.jsonl.receipt.json) and Hebrew runs added component targets and replayed predicted splits. Greek and Latin continued on their original samples.

| Continuation | Selected epoch | Original POS | Q8 POS | Raw F1 | Net correct | Change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Arabic | 5 | 85.58% | 85.10% | 85.12% | −114 | −0.48 [−0.69, −0.28] |
| Ancient Greek | 6 | 85.25% | 85.24% | 85.19% | −2 | −0.01 [−0.27, 0.25] |
| Hebrew | 6 | 90.62% | 91.27% | 90.28% | +12 | +0.65 [−0.05, 1.33] |
| Persian | 6 | 92.46% | 92.54% | 92.49% | +19 | +0.08 [−0.06, 0.23] |
| Latin | 4 | 95.72% | 95.80% | 95.27% | +26 | +0.09 [−0.01, 0.18] |

**Greek coverage.** A fresh 14-epoch run on the original capped input scored 17,965 of 20,924 (85.86%), 127 more than the released 12-epoch baseline. With the same seed and schedule the expanded run scored 18,309. It fixed 986 decisions and lost 642 against that control, a gain of 1.64 points [1.19, 2.07]. The expanded run also learns a new vocabulary and performs more optimizer updates per epoch. This test cannot separate those effects.

**Arabic augmentation.** A separate 14-epoch run from scratch used 14,098 original sentences plus 8,285 unvocalized variants. Q8 scored 84.63% POS and 84.63% raw F1. It fixed 622 decisions and lost 845 against the released baseline, a change of −0.95 points [−1.31, −0.59]. Both Arabic experiments regressed.

**Release decision.** Only the expanded Greek pair and experimental Hebrew file are offered as additional downloads. The Latin and Persian intervals include zero. Their small point estimates need replication. All defaults stay unchanged. These tests measure POS on the named corpora. They do not establish parsing or entity quality, or accuracy on scripture, hadith, philosophy or theology.
