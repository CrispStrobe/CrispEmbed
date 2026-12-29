# Biblical Hebrew POS trained on 31 books

This optional checkpoint uses the compact sentence tagger in CrispEmbed. Use `nlp-he-v3-biblical-library` in the CLI or **Biblical Hebrew (31 books)** in the sentence explorer. General Hebrew stays the default for modern prose.

A later [dictionary-assisted variant](../hebrew-names/README.md) keeps the neural weights and adds evidence for proper names from STEPBible headwords.

## What the numbers measure

The biblical rows measure agreement on eight projected stem classes with word boundaries supplied. Of 12,339 written words in five held-out books, 9,974 carry an eligible label. Each spelling view covers the same verses. The combined row weights each scored word equally. The comparisons use the [three-book model](../hebrew-broader-books/README.md) as the previous release. All scores below come from the exported native models.

| Panel | Targets | General | Three books | 31 books | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jonah, pointed | 553 | 32.01% | 75.59% | 93.67% | 94.39% |
| Esther, pointed | 2,420 | 35.08% | 70.62% | 88.22% | 87.44% |
| Nehemiah, pointed | 4,335 | 35.41% | 65.58% | 95.22% | 94.72% |
| Amos, pointed | 1,648 | 33.25% | 70.87% | 94.48% | 95.08% |
| Song of Songs, pointed | 1,018 | 29.86% | 62.28% | 88.31% | 89.78% |
| All five, pointed | 9,974 | 34.22% | 67.90% | 92.61% | 92.49% |
| Unseen forms, pointed | 2,664 | 33.52% | 56.38% | 79.84% | 78.79% |
| Jonah, unpointed | 553 | 70.52% | 81.19% | 92.04% | 91.14% |
| Esther, unpointed | 2,420 | 69.13% | 73.18% | 86.86% | 87.19% |
| Nehemiah, unpointed | 4,335 | 63.60% | 70.87% | 93.43% | 92.92% |
| Amos, unpointed | 1,648 | 63.53% | 71.72% | 93.33% | 93.33% |
| Song of Songs, unpointed | 1,018 | 58.45% | 67.19% | 86.15% | 85.95% |
| All five, unpointed | 9,974 | 64.79% | 71.77% | 91.00% | 90.79% |
| Unseen forms, unpointed | 1,651 | 52.63% | 61.30% | 75.89% | 74.38% |
| iahlt-knesset | 1,844 | 91.81% | 91.32% | 91.97% | 91.92% |
| he_htb | 8,494 | 81.48% | 82.25% | 81.99% | 82.63% |

Unseen forms are exact written strings absent from both spellings of the biblical training verses. The modern replay and upstream teacher may have seen some of them. The [full report](hebrew-library.json) records per-class counts, largest confusions, corrected and broken tags and paired 95% intervals from 10,000 verse resamples per book. These intervals describe variation within each book. Knesset and HTB are modern controls with their own POS conventions.

The biblical projection preserves written words and maps unambiguous morphology to noun, proper noun, finite or nonparticipial verb, adjective, number, adverb, pronoun and standalone adposition. Participles and ambiguous or unsupported labels are omitted. The comparison does not establish accuracy on all POS labels, on raw-text segmentation, on cantillated editions or on dependency parsing.

## Where errors remain

Pointed agreement improves on all five books in both runs. Unseen pointed forms account for 537 of the first seed’s 737 errors. Esther and Song of Songs remain below 90% in both spelling views. The small modern gains on Knesset and the mixed HTB results provide little evidence for changing the modern default.

## Data and training

The [pinned MACULA Hebrew release](https://github.com/Clear-Bible/macula-hebrew/tree/47db250bd55d0d8577f2a94fba114ef16c35b23c/WLC/lowfat) provides public-domain Westminster Leningrad Codex text and MACULA Hebrew Linguistic Datasets morphology, © 2022–2024 Biblica, Inc. and Open Scriptures Hebrew Bible contributors, under [CC BY 4.0](https://github.com/Clear-Bible/macula-hebrew/blob/47db250bd55d0d8577f2a94fba114ef16c35b23c/LICENSE.md). We join morphemes by written word, omit cantillation and glosses, derive both spellings and project the morphology to coarse classes. The loader verifies a manifest of 929 chapter files, including names, blob identifiers and sizes.

Ruth is the sole biblical development book. Esther and Jonah repeat the earlier tests. Nehemiah, Amos and Song of Songs add independent book splits. Judges and Malachi stay unused. The screen removes complete normalized sentences and five-word sequences matching the reserved books, existing Hebrew sources or an earlier accepted verse. It keeps 18,367 of 21,288 eligible training verses, with 230,184 words and 185,194 projected labels. It also excludes the reserved phrases from modern replay. We cannot rule out earlier exposure in the general model or its teacher.

Both runs start from [general distilled Hebrew](../distilled/README.md). Only training forms extend the vocabulary. The model gains 18,048 word embeddings for forms with at least three occurrences and 15 character entries. New pointed entries inherit the existing unpointed word vectors where available. Training updates the full compact POS network and keeps the splitter, syntax and entity weights fixed. Each update uses up to 64 biblical examples and 16 modern replay examples. The replay loss includes a temperature-2 penalty for diverging from the parent. Both fits use ten passes, AdamW and cosine decay. The first maximum of combined pointed and unpointed Ruth correct counts selects epochs 8 and 10. The first seed is the release candidate. The second measures repeatability.

## Precision and runtime

The native diff compares logits to the PyTorch checkpoint on the fixed 45-word Hebrew panel. A mismatch triggers a groupwise F16 sweep. The [additional precision check](hebrew-library-precision.json) compares native F32 with each selected export at all 2,590 Ruth word positions. Fixes and losses count only the 1,968 labelled positions across both spellings.

| Seed | Precision | Fixed panel matches | Ruth changes | Fixes | Losses |
| --- | --- | ---: | ---: | ---: | ---: |
| 291229 | Q8_0 | 45/45 | 8 | 3 | 1 |
| 291230 | Q8_0 | 45/45 | 4 | 1 | 0 |

The [browser test](runtime-qa.json) checks native UTF-8 offsets and identical Chromium and native JSON for 57 tokens across 9 passages. Download [the model](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-library) and [the checksum](SHA256SUMS).

```sh
shasum -a 256 -c SHA256SUMS
crisp-ar --language he --model he_v3_biblical-library-q8_0.gguf 'וַיְהִי בִּימֵי אֲחַשְׁוֵרוֹשׁ'
crispembed --nlp he nlp-he-v3-biblical-library 'דברי נחמיה בן חכליה'
```

## Cantillated text

The [updated standalone and browser runtime](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3-hebrew) ignores U+0591 through U+05AF when preparing Hebrew words for the 31-book POS network. The original text, byte offsets and vowel points are preserved. The check is restricted to this checkpoint by its stored POS weight digest. Other models use their original input. The same checkpoint tags standalone maqaf (־), paseq (׀) and sof pasuq (׃) as punctuation. When a maqaf directly joins two words and has no dependents, the decoder attaches it to the following word. This convention resolves a native and browser disagreement on an accented example. The first 31-book offline bundle predates this change.

| Book | Targets | Earlier runtime | Updated | Fixed | Broken | Paired 95% interval in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ruth | 984 | 81.40% | 91.46% | 126 | 27 | +7.84 to +12.34 |
| Jonah | 553 | 89.87% | 93.67% | 42 | 21 | +0.39 to +7.10 |
| Esther | 2,420 | 79.13% | 88.22% | 279 | 59 | +7.24 to +10.96 |

The [source-accent check](accents.json) restores the original cantillation to the same written forms from MACULA. Ruth is development material. Jonah and Esther are repeat tests. The native tokenizer and the supplied-word path agree at all 5,028 UTF-8 word spans, including unscored words. Every resulting POS tag matches the point-preserving control with cantillation removed. The test isolates accent handling and omits verse punctuation. Reordering vowel marks to Unicode NFC can still change the prediction. The [runtime comparison](accents-runtime.json) checks 35 unchanged cases across ten models and 27 tokens across five additional cantillated inputs in native and browser builds.

## Reproduction

Follow [the v3 training setup](../../../../tools/nlp/V3.md) for the permitted Hebrew replay, splitter, F32 syntax model and native build. Store the pinned general and three-book Hebrew models from the browser catalogues at `baseline/he.gguf` and `baseline/broader.gguf`. The two modern treebanks are used for screening and evaluation. The fit requires a CUDA device by default.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
python -m unittest test_hebrew_library test_hebrew_biblical_source
python tools/nlp/fetch_ud.py iahlt-knesset data
python tools/nlp/fetch_ud.py he_htb data
python tools/nlp/hebrew_library_source.py
python tools/nlp/hebrew_library_fit.py
bash tools/nlp/eval_hebrew_library.sh
```

To reproduce the accent check, compare `eval-crisp-ar` at [the first model release](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-v3-hebrew-biblical-library) with the current native build, using the same Q8 file for both.

```sh
python tools/nlp/hebrew_library_accents.py previous/eval-crisp-ar build/eval-crisp-ar he_v3_biblical-library-q8_0.gguf accents.json
```
