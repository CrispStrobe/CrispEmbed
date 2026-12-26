---
license: cc-by-4.0
language:
  - hbo
  - he
  - arc
tags:
  - gguf
  - hebrew
  - rabbinic-hebrew
  - talmud
  - niqqud
  - diacritization
  - crispembed
library_name: crispembed
pipeline_tag: token-classification
---

# Points for the Talmud and rabbinic Hebrew (GGUF)

Adds vowel points (niqqud) to **rabbinic Hebrew and the Aramaic of the Talmud**. It
runs in [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed) with ggml. For the
Bible and the Mishnah,
[older-hebrew-points](https://huggingface.co/cstr/older-hebrew-points-GGUF) is
better; for modern Hebrew, use [Nakdimon](https://huggingface.co/cstr/nakdimon-GGUF).

| File | Size | SHA-256 |
|---|---:|---|
| `rabbinic-hebrew-points-q8_0.gguf` | 12.2 MB | `db43926454551da9a6a372b9d5ce012041816432b484da08c537a2bd92285837` |

It has the same share of words right as the unreduced weights to within 0.01 points.

## Use

```bash
crispembed --diacritize rabbinic-hebrew-points-q8_0.gguf 'מאימתי קורין את שמע'
```

This needs CrispEmbed 0.17.22 or later. The letters cannot change, and points that
are already there stay.

## Quality

Share of words with every point right, on texts that were not learnt from:

| | Jerusalem Talmud | Rashi | Mishnah | Bible |
|---|---:|---:|---:|---:|
| This model | 76.8 % | 76.5 % | 79.9 % | 68.4 % |
| older-hebrew-points | 56.9 % | 69.7 % | 80.7 % | 70.5 % |
| Rules of Crisp Diacritics | 68.5 % | 83.4 % | 79.2 % | |

**About one word in four is wrong.** Check them before you use or print them. The
Talmud repeats itself: in passages without runs of three words that occur in the
training text, 70.6 % are right. The test texts are Berakhot and Peah of the Jerusalem
Talmud and Rashi on Genesis and Leviticus, about 6,000 words each. The
[measurements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md)
also show how to use it together with rules, which is better than either. The
Babylonian Talmud was not measured.

## Model and training data

Two bidirectional LSTM layers over characters, 4.9 million weights, in the layout of
Nakdimon 2. It goes on from older-hebrew-points for four epochs, by
`tools/diacritics/train/hebrew.py`. Training text, without the parts for tuning and
test:

- the Westminster Leningrad Codex, public domain;
- the Mishnah after the Kaufmann manuscript, edited by Dan Be'eri. Sefaria
  states public domain for 61 of the 63 tractates and "unknown" for Ta'anit and Avot;
- Rashi on Exodus, Numbers and Deuteronomy, edited by M. Rosenbaum and A. M.
  Silbermann, London 1929-1934, public domain. Numbers has the points as corrected at
  Sefaria, which does not say by whom;
- 37 tractates of *The Jerusalem Talmud*, edited by Heinrich W. Guggenheimer, Berlin:
  De Gruyter 1999-2015, **CC BY**. Changed: only its pointed words were
  used, without footnotes, notes in brackets and the Mishnah in bold.

All from [Sefaria](https://www.sefaria.org), except the codex. Licence of the model:
CC BY 4.0. Name Guggenheimer's edition and Sefaria when you share it.
