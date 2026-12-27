---
license: mit
language: [ar, grc, he, fa, la]
tags: [gguf, crispembed, token-classification, experimental]
---
# CrispNLP v3 compact models

Experimental offline document analysis for [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed/tree/feature/crisp-arabic). Each GGUF contains a character LSTM, two bidirectional sentence layers, a POS classifier, and medium v2 syntax and entity heads. Arabic, Hebrew and Persian also predict clitic expansions. These files require the CrispEmbed NLP runtime. General text generation runtimes cannot run this architecture.

For Arabic use [ar_v3_continued-q8_0.gguf](followup/ar_v3_continued-q8_0.gguf). Continued training improved supplied-token POS on PADT from 93.97% to 94.79%. See the [overlap check and limitations](followup/README.md) and [SHA256SUMS](followup/SHA256SUMS). For the other languages the desktop applications use expanded Greek and distilled Hebrew, Persian and Latin.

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

Build the standalone target from the linked branch with the ggml submodule initialized. Download the matching file to your working directory and check SHA256SUMS before loading.

```sh
cmake -S tools/arabic_nlp -B build-nlp -DCMAKE_BUILD_TYPE=Release
cmake --build build-nlp --target crisp-ar
build-nlp/crisp-ar --language ar --model ar_v3_continued-q8_0.gguf 'وقال الفيلسوف إن العقل جوهر.'
```

The output is document JSON with token offsets, POS, segments, heads, relations and entity spans. Supply the correct language. Use the full build with the optional NLP module for the server and bindings. The model alone does not provide complete lemmatization or diacritization.

## Training, credits and limitations

CrispStrobe trained the POS weights from random initialization on permitted texts with available human labels and predictions from Stanza 1.11. The syntax and entity weights come from our v2 training. No Stanza tensors or CoNLL17 vectors ship here. Training included normalization, tokenization and surface projection. Experimental weights are MIT licensed. Source editions retain their own licenses. Preserve the [credits](credits) with redistributions.

* Arabic uses Andreas Hallberg's Arabic E-Book Corpus, Hindawi Foundation editions (CC BY 4.0). See [source credits](credits/ar.sources.json) and the [v2 data and transformations](credits/arabic-training.md), including MASAQ, hadith, IAHLT and public-domain scans.
* Hebrew uses IAHLT Knesset and its contributors (first-party CC BY 4.0 snapshot), with public-domain medieval material. See [Hebrew receipts](credits/he.expand.jsonl.receipt.json).
* Ancient Greek uses John H. Boyer's CC0 works and MACULA SBLGNT fields (CC BY 4.0). Latin uses selected Latin Library editions via CLTK. See the Greek and Latin expansion receipts for work and transcription credits.
* Persian uses pesOPV and [Tatoeba contributors](credits/fa-credits.tsv) under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). Sentence links use https://tatoeba.org/en/sentences/show/ followed by the sentence ID.

Restricted treebanks were used for evaluation only in our training pipeline. Upstream teachers have separate histories. Teacher errors propagate. Entity supervision varies by language, including small seed lists for Greek and Latin. Scores on news, parliament and specific classical authors do not establish accuracy on other periods or religious texts. Review output before scholarly or editorial use. No automatic corrections are intended.

## Optional refinements

The [refinement folder](refinement) contains separate experimental Greek and Hebrew checkpoints. Expanded Greek Q8 scored 87.50% POS on Perseus. Hebrew with component supervision scored 91.27% on Knesset, with a confidence interval for the gain that includes zero. See the [paired comparisons and source notes](refinement/README.md). The root files remain unchanged.

## Distilled taggers

The [distilled release](distilled/README.md) adds Arabic (93.97% on PADT), Hebrew (91.81% on Knesset), Persian (93.10% on PerDT) and Latin (96.07% on ITTB, 96.08% mixed). For Greek keep the expanded model above. See the [distilled checksums](distilled/SHA256SUMS). Training drew on the sources listed above and additional Arabic training text from the Israeli Association of Human Language Technologies [Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER), CC BY 4.0. The [expanded Arabic credits](distilled/ar.sources.json) record the Hindawi titles, source hashes and processing. The supplied-token scores do not establish accuracy on unseen genres.
