# Biblical Hebrew with expanded POS supervision

This optional 11 MB Q8 GGUF continues the 31-book CrispNLP tagger with 37,829 additional labels. It explicitly predicts `PART` and learns from supplied particle, conjunction, article, preposition, gentilic and participle morphology. It includes the released name dictionary and uses the original splitter and dependency model. From the CrispEmbed CLI, select `nlp-he-v3-biblical-expanded`. In the sentence explorer and Linux desktop previews, select **Biblical Hebrew (expanded POS)**.

The [clitic-supervised checkpoint](../hebrew-clitics/README.md) improves word tagging and adds scores for literal component spans.

## Accuracy

| Panel | Spelling | Expanded targets | Previous names model | Expanded model |
| --- | --- | ---: | ---: | ---: |
| Five held-out books | Pointed | 12,037 | 80.12% | 93.68% |
| Five held-out books | Bare | 12,037 | 78.86% | 90.97% |
| Overlap-screened Judges and Malachi | Pointed | 9,889 | 79.05% | 95.90% |
| Overlap-screened Judges and Malachi | Bare | 9,889 | 78.25% | 93.67% |

The five-book panel covers Esther, Jonah, Song of Songs, Amos and Nehemiah. Both checkpoints see the same supplied word boundaries and projected labels. The expanded comparison scores 12,037 of 12,339 words on that panel. The projection preserves existing labels and adds high-confidence morphology categories. It leaves out ambiguous analyses and punctuation. It also leaves out all Aramaic rows. These results measure written words and omit full clitic and syntactic annotation.

We keep the same screened split as the 31-book release and select the checkpoint on Ruth. The neural weights are Q8 with existing floating-point bias and scale tensors. No additional precision overrides were needed on the 45-word reference panel. The native tokenizer and the supplied-word evaluator agree on the tags and offsets of 12,558 word positions in four books and two spelling views.

The [cantillation check](hebrew-expanded-accents.json) matches the pointed control at all 5,028 UTF-8 word spans with source cantillation restored.

## Training and credits

The original 31-book model supplies initialization and the fit continues for six epochs with modern Hebrew replay. The expanded projection adds labels on the same permitted training verses. The [Open Scriptures Hebrew morphology documentation](https://hb.openscriptures.org/parsing/HebrewMorphologyCodes.html) defines the source categories. The training source is [MACULA Hebrew](https://github.com/Clear-Bible/macula-hebrew/tree/47db250bd55d0d8577f2a94fba114ef16c35b23c/WLC/lowfat), © Biblica, Inc. and the Open Scriptures Hebrew Bible contributors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Westminster Leningrad Codex text is public domain.

The proper-name lexicon uses TBESH headwords and grammatical labels, omitting definitions and verse references. The source is [STEPBible.org](https://www.stepbible.org/) and Tyndale House Cambridge under CC BY 4.0. [Source data](https://github.com/STEPBible/STEPBible-Data/tree/5de0a47f35f0fc13dfe1430d104e5db8a4285f9c/Lexicons) · [Earlier dictionary release](../hebrew-biblical-library-names/README.md)

## Matched control

Both continuations add the particle output row and use the same word-dropout schedule, modern replay and development criterion. Only the expanded fit uses the additional labels. Table values score the broader morphology projection with the released name dictionary shown separately from the trained checkpoints.

| Panel | Targets | Prior release | Original-label continuation | Expanded continuation | Expanded with names |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five held-out books, pointed | 12,037 | 80.12% | 79.68% | 92.66% | 93.68% |
| Five held-out books, bare | 12,037 | 78.86% | 78.28% | 90.26% | 90.97% |
| Judges and Malachi, pointed | 9,889 | 79.05% | 79.10% | 95.59% | 95.90% |
| Judges and Malachi, bare | 9,889 | 78.25% | 78.49% | 93.57% | 93.67% |

On the original five-book pointed targets, correct decisions change from 9,345 to 9,348 of 9,974. On the additional 2,063 pointed targets, the new model gets 1,928 correct, up from 299. It correctly labels 674 of 681 particles. The original-label control keeps pos.l*, pos.chars.* in F16.

The [training receipt](hebrew-expanded-pos.json) records paired resampling by verse and the original, expanded and additional targets for each book. [Release verification](hebrew-expanded-release.json) records the exact GGUF, the source offsets and the modern controls. [Lexical lookup experiment](hebrew-lexical-pos.json) records the separate non-name dictionary trial.

| Modern panel | Targets | Prior biblical model | Expanded biblical model |
| --- | ---: | ---: | ---: |
| Knesset | 1,844 | 92.03% | 91.59% |
| Hebrew Treebank | 8,494 | 81.92% | 82.45% |

## Independent training seed

Without the name dictionary, seed 291232 reaches 92.66% on the expanded five-book pointed panel and seed 291233 reaches 92.52%. On overlap-screened Judges and Malachi the two fits reach 95.59% and 95.56%. The repeat also matches 45 of 45 reference decisions in Q8. The shipped model uses the first seed with the released name dictionary. [Second-seed receipt](hebrew-expanded-repeat.json)

## Reproduction

Follow the [31-book setup](../hebrew-library/README.md#reproduction) for the permitted modern replay, splitter and syntax GGUF. Save the [original](../hebrew-library/README.md) and [name dictionary](../hebrew-names/README.md) checkpoints as `baseline/library.gguf` and `baseline/names.gguf`. The expanded source script checks the original partition fingerprints and preserves every previous label.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
curl -fL https://codeload.github.com/Clear-Bible/macula-hebrew/tar.gz/47db250bd55d0d8577f2a94fba114ef16c35b23c -o macula.tar.gz
python tools/nlp/hebrew_expanded_source.py
python tools/nlp/hebrew_expanded_fit.py expanded original
bash tools/nlp/eval_hebrew_expanded.sh
python tools/nlp/hebrew_expanded_pack.py expanded/he-q8.gguf baseline/names.gguf he_v3_biblical-expanded-q8_0.gguf expanded-pack.json
python tools/nlp/hebrew_expanded_release_eval.py he_v3_biblical-expanded-q8_0.gguf hebrew-expanded-pos.json expanded-pack.json
```

Use the published runtime for the exact release check. A new fit creates a new POS weight digest. The runtime recognizes the measured release digest for cantillation handling and the optional name dictionary.

Run `bash tools/nlp/eval_hebrew_expanded_repeat.sh` after the matched comparison to reproduce the second seed.
