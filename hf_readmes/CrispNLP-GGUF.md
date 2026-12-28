---
license: mit
language: [ar, grc, he, fa, la]
tags: [gguf, crispembed, token-classification, experimental]
---
# CrispNLP v3 compact models

Experimental offline document analysis for [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed/tree/main). Each GGUF contains a character LSTM, two bidirectional sentence layers, a POS classifier, and medium v2 syntax and entity heads. Arabic, Hebrew and Persian also predict clitic expansions. These files require the CrispEmbed NLP runtime. General text generation runtimes cannot run this architecture.

For Arabic use [ar_v3_continued-q8_0.gguf](followup/ar_v3_continued-q8_0.gguf). Continued training improved supplied-token POS on PADT from 93.97% to 94.79%. See the [overlap check and limitations](followup/README.md) and [SHA256SUMS](followup/SHA256SUMS). For the other languages the desktop applications use expanded Greek and distilled Hebrew, Persian and Latin.

The [Qurʾanic Arabic contextual encoder](arabic-tafsir-encoder/README.md) is an optional mixed-precision checkpoint with two-seed validation on reserved surahs.

The [Tafsir Arabic checkpoint](arabic-tafsir/README.md) uses the alias `nlp-ar-v3-tafsir`. Coarse agreement on pointed words from 22 reserved surahs rose from 20.30% to 77.10% with the mixed export. For modern Arabic, use the general checkpoint.

The [broader-book Biblical Hebrew checkpoint](hebrew-biblical-broader/README.md) is an optional Q8 checkpoint with two-seed validation on Esther and Jonah.

The [optional Biblical Hebrew checkpoint](hebrew-biblical/README.md) uses the alias `nlp-he-v3-biblical`. Pointed Jonah stem-tag agreement rose from 32.01% to 64.38% in the first seed and reached 64.20% in the second. Modern Hebrew retains its existing default.

## Ancient Greek weighted POS

The [optional model](greek-loss/grc_v3_weighted-q8_0.gguf) gains 1.16 percentage points on Perseus relative to the expanded Greek Q8. Its screened PROIEL score is nearly identical. The second seed lost 0.52 points on Perseus against its own control. Use the CrispEmbed alias `nlp-grc-v3-weighted`. The [training recipe and credits](greek-loss/README.md) document the loss, reports and limits.

## Arabic entity recognition

The [updated CrispEmbed decoder](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-wasm-v3/docs/validation/nlp/arabic-registers) calibrates entity thresholds for the continued Arabic GGUF. On held-out Arabic IAHLT text, entity token F1 rose from 80.03% to 81.61%. Precision fell from 86.91% to 83.66%. The [IAHLT dataset](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) is credited to the Israeli Association of Human Language Technologies under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The decoder uses thresholds fitted on validation data. No GGUF changed. Use `CRISPEMBED_NLP_LEGACY_DECODE=1` for the prior entity and dependency decisions.

## Latin charters and chronicles

Try [Latin editions Q8_0](latin-editions/la_v3_editions-q8_0.gguf) with the CrispEmbed alias `nlp-la-v3-editions`. This experimental continuation uses 237,846 automatically tagged tokens from four openMGH volumes. Monumenta Germaniae Historica and Bayerische Staatsbibliothek provide the TEI editions under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted, normalized, filtered and tagged passages, then applied a capitalization heuristic to possible proper names. See the [edition credits and hashes](latin-editions/la.expand.jsonl.receipt.json).

On supplied tokens, Latin ITTB POS rose from 96.07% to 96.18% and LLCT from 79.16% to 79.96%. ITTB proper noun F1 fell from 65.91% to 60.67% on 49 gold proper nouns. Keep the distilled default for continuity. See the [controlled comparison](latin-editions/result.json) and [checksum](latin-editions/SHA256SUMS).

For closer agreement with the PyTorch checkpoint, try the [mixed GGUF](latin-editions/la_v3_editions-mixed.gguf) with `nlp-la-v3-editions-mixed`. Keeping character tensors in F16 reduced disagreements from 34 to 18 on 32,505 development tokens. This [precision comparison](latin-editions/precision.json) measures agreement with the original model. It does not measure linguistic correctness.

## Current defaults

[Run in the browser](https://crispstrobe.github.io/CrispEmbed/nlp/) or [download the offline bundle](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3). The Linux previews for [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-4) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-4) offer the Qurʾanic Arabic and Biblical Hebrew checkpoints in the desktop model picker and via the CLI selectors `ar-tafsir` and `he-biblical`.

| Model | Benchmark | POS | Correct head | Correct head and relation |
|---|---|---:|---:|---:|
| [Arabic](followup/ar_v3_continued-q8_0.gguf) | PADT | 94.79% | 55.73% | 39.25% |
| [Ancient Greek](refinement/grc_v3_expanded-q8_0.gguf) | Perseus | 87.50% | 58.43% | 48.92% |
| [Hebrew](distilled/he_v3_distilled-q8_0.gguf) | IAHLT Knesset | 91.81% | 65.75% | 55.79% |
| [Persian](distilled/fa_v3_distilled-q8_0.gguf) | PerDT | 93.10% | 71.18% | 63.50% |
| [Latin](distilled/la_v3_distilled-q8_0.gguf) | ITTB | 96.07% | 63.84% | 56.28% |

The [C++ decoder](https://github.com/CrispStrobe/CrispEmbed/blob/f27e00e5d/docs/validation/nlp/trees/README.md) chooses a complete dependency tree for the predicted root. It recovered a net 11,695 correct heads over 99,980 positions using the same weights. Hebrew entity token F1 rose from 46.55% to 54.05% while precision fell from 84.38% to 62.50%. For the previous native decisions set `CRISPEMBED_NLP_LEGACY_DECODE=1`.

These [POS measurements](https://github.com/CrispStrobe/CrispEmbed/blob/f27e00e5d/docs/validation/nlp/context/README.md) use supplied surface tokens. The attachment tests score a different set of positions and use a reduced relation inventory. We have evaluated these splits repeatedly. Accuracy on historical books remains uncertain.

## Original compact files

| Language | File | Test | POS on supplied tokens | Raw span and POS F1 |
|---|---|---|---:|---:|
| Arabic | ar_v3_md-q8_0.gguf | PADT | 85.58% | 85.55% |
| Ancient Greek | grc_v3_md-q8_0.gguf | Perseus | 85.25% | 85.20% |
| Hebrew | he_v3_md-q8_0.gguf | IAHLT Knesset | 90.62% | 89.74% |
| Persian | fa_v3_md-q8_0.gguf | PerDT | 92.46% | 92.38% |
| Latin | la_v3_md-q8_0.gguf | ITTB | 95.72% | 95.18% |

The additional Latin mixed file preserves character matrices at F16 and scored 95.70% on ITTB. Plain Q8 is the default comparison. POS percentages use the 16-tag surface protocol with punctuation. The separate 17-tag raw check requires the exact UTF-8 byte interval and label on alignable sentences. See the compact entries in [scorecard.json](scorecard.json) for coverage and hashes. The reference entries measure third-party conversions excluded from this release.

## Run locally

Build the standalone target from a recursive checkout of main with the ggml submodule initialized. Download the matching file to your working directory and check SHA256SUMS before loading.

```sh
cmake -S tools/arabic_nlp -B build-nlp -DCMAKE_BUILD_TYPE=Release
cmake --build build-nlp --target crisp-ar
build-nlp/crisp-ar --language ar --model ar_v3_continued-q8_0.gguf 'وقال الفيلسوف إن العقل جوهر.'
```

The output is document JSON with token offsets, POS, segments, heads, relations and entity spans. Supply the correct language. Use the default desktop build for the server and bindings. The model alone does not provide complete lemmatization or diacritization.

## Training, credits and limitations

CrispStrobe trained the POS weights from random initialization on permitted texts with available human labels and predictions from Stanza 1.11. The syntax and entity weights come from our v2 training. No Stanza tensors or CoNLL17 vectors ship here. Training included normalization, tokenization and surface projection. Experimental weights are MIT licensed. Source editions retain their own licenses. Preserve the [credits](credits) with redistributions.

* Arabic uses Andreas Hallberg's Arabic E-Book Corpus, Hindawi Foundation editions (CC BY 4.0). See [source credits](credits/ar.sources.json) and the [v2 data and transformations](credits/arabic-training.md), including MASAQ, hadith, IAHLT and public-domain scans.
* Hebrew uses IAHLT Knesset and its contributors (first-party CC BY 4.0 snapshot), with public-domain medieval material. See [Hebrew receipts](credits/he.expand.jsonl.receipt.json).
* Ancient Greek uses John H. Boyer's CC0 works and MACULA SBLGNT fields (CC BY 4.0). Latin uses selected Latin Library editions via CLTK. See the Greek and Latin expansion receipts for work and transcription credits.
* Persian uses pesOPV and [Tatoeba contributors](credits/fa-credits.tsv) under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Sentence links use https://tatoeba.org/en/sentences/show/ followed by the sentence ID.

Restricted treebanks were used for evaluation only in our training pipeline. Upstream teachers have separate histories. Teacher errors propagate. Entity supervision varies by language, including small seed lists for Greek and Latin. Scores on news, parliament and specific classical authors do not establish accuracy on other periods or religious texts. Review output before scholarly or editorial use. No automatic corrections are intended.

The [31-book Biblical Hebrew model](hebrew-biblical-library/README.md) includes two-seed results on five held-out books and additional native precision checks on Ruth.

## Optional refinements

The [refinement folder](refinement) contains separate experimental Greek and Hebrew checkpoints. Expanded Greek Q8 scored 87.50% POS on Perseus. Hebrew with component supervision scored 91.27% on Knesset, with a confidence interval for the gain that includes zero. See the [paired comparisons and source notes](refinement/README.md). The root files remain unchanged.

## Distilled taggers

The [distilled release](distilled/README.md) adds Arabic (93.97% on PADT), Hebrew (91.81% on Knesset), Persian (93.10% on PerDT) and Latin (96.07% on ITTB, 96.08% mixed). For Greek keep the expanded model above. See the [distilled checksums](distilled/SHA256SUMS). Training drew on the sources listed above and additional Arabic training text from the Israeli Association of Human Language Technologies [Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER), CC BY 4.0. The [expanded Arabic credits](distilled/ar.sources.json) record the Hindawi titles, source hashes and processing. The supplied-token scores do not establish accuracy on unseen genres.
