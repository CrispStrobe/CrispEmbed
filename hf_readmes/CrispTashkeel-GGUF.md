---
license: cc-by-4.0
language: [ar]
tags: [gguf, crispembed, diacritization, experimental]
library_name: crispembed
pipeline_tag: token-classification
---
# Crisp Tashkeel neural pilot

This experimental model predicts Arabic vowel signs on a copy of plain text. The 3.08 MB Q8_0 file runs offline in the [CrispEmbed C++ diacritizer](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md). The [Crisp Tashkeel Prose font](https://github.com/CrispStrobe/crisp-diacritics) uses separate OpenType rules. The two can give different readings.

**Prefer Ichkil for general use.** This pilot is for comparing a small, reproducibly sourced model with the font. On the same every-twentieth-report sample it matched 2,227 of 4,155 marked words (53.60%) and [Ichkil Q8](https://huggingface.co/cstr/ichkil-GGUF) matched 2,461 (59.23%). The input was normalized to bare letters and spaces. These are agreements with partially vocalized editions. Review endings, proper names and quotations against an authoritative edition. Never use a prediction to establish the text of scripture.

## Use

[Compare the neural model with both fonts](https://crispstrobe.github.io/crisp-diacritics/arabic.html) or use the [CrispEmbed evaluation and setup guide](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/validation/nlp/vowels/README.md). Crisp Arud scans vowelled verse for metre. Its rules do not predict prose vowels.

Download a file and run the CLI. Keep supplied vowels intact with the skip option. Add `--json` to see word readings and model confidence. The confidence is uncalibrated.

```sh
crispembed --diacritize ./arabic-q8_0.gguf --skip-marked-words 'قَال محمد إنما الأعمال بالنيات'
```

## Method and credit

CrispStrobe trained a character model from random initialization on 96,390 words of al-Māwardī’s *Adab al-dunyā wa-l-dīn* and al-Kulaynī’s *al-Kāfī* (volume 8 and volume 1, books 1 and 2). The inputs come from [ClArTTS](https://doi.org/10.21437/Interspeech.2023-2224) by Ajinkya Kulkarni, Atharva Kulkarni, Sara Abedalmon’em Mohammad Shatnawi and Hanan Aldarmaki, and [Stichting Thaqalayn](https://thaqalayn.com/book/1) via [CrispFolio](https://huggingface.co/datasets/cstr/crispfolio-sources). The accompanying arabic_sources.json records credits, revisions, roles and digests. Normalization removes punctuation, collapses spaces and separates letters from vowel classes. Weights and source texts are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep these credits and describe changes when sharing an adaptation.

Two bidirectional LSTMs of width 192 sum the two directions and predict 15 classes including shadda combinations. Training used 128-character windows, word-final weight 1.5 and 24 epochs. Only development results on volume 1, book 3 selected the epoch. Entirely unmarked words supply context only. Training excludes sparse rows and rows sharing a normalized whole row or an eight-word sequence with the held-out partitions. This filter cannot exclude paraphrases or shorter shared formulas.

[Training code](https://github.com/CrispStrobe/CrispEmbed/tree/main/tools/diacritics/train) and [validation](https://github.com/CrispStrobe/CrispEmbed/tree/main/docs/validation/nlp/vowels) include the additional experiments. In reduced precision files only the input-to-gate and dense matrices change storage. Recurrent hidden matrices, embeddings, biases and output heads stay F32.

## Evaluation

Both volumes of Ibn Bābawayh’s *ʿUyūn aḫbār al-Riḍā* via [Thaqalayn](https://thaqalayn.com/book/11) were withheld. We scored 146,206 words with at least one mark and no unsupported class. Whole words require every normalized class to match, including bare positions. Endings count only marked final letters. All three GGUF files were run through the native engine.

| Model | Whole word | Before last letter | Supplied endings | Marked letters |
|---|---:|---:|---:|---:|
| Prose font | 78,172 (53.47%) | 97,976 (67.01%) | 80,247 (72.75%) | 373,935 (86.79%) |
| F32 | 82,366 (56.34%) | 99,215 (67.86%) | 87,109 (78.97%) | 377,188 (87.54%) |
| F16 | 82,369 (56.34%) | 99,214 (67.86%) | 87,113 (78.98%) | 377,190 (87.54%) |
| Q8_0 | 82,382 (56.35%) | 99,211 (67.86%) | 87,126 (78.99%) | 377,220 (87.55%) |

See native.json for denominators, hashes and the PyTorch comparison. The brief logit probe is a numerical check. The word scores come from full-volume runs.
