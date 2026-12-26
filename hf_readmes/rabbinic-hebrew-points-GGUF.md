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
runs in [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed) with ggml. It is now
slightly better on the Bible and the Mishnah, too, than
[older-hebrew-points](https://huggingface.co/cstr/older-hebrew-points-GGUF), which has
the MIT licence. For modern Hebrew, use [Nakdimon](https://huggingface.co/cstr/nakdimon-GGUF).

| File | Size | SHA-256 |
|---|---:|---|
| `rabbinic-hebrew-points-q8_0.gguf` | 12.2 MB | `f389ed031604ac78a0900f291f56527e40813ebc13d7e7b622992faf65a7ef6f` |

It has the same share of words right as the unreduced weights to within 0.05 points.
This is the second version, of 26 December 2026, which has also learnt from legends in
the collection of Project Ben-Yehuda. The first is in the
[history](https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF/tree/90a94c30265d2670880199f05a31ba7ac412e69e).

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
| This model | 77.6 % | 79.6 % | 81.4 % | 70.9 % |
| Its first version | 76.8 % | 76.5 % | 79.9 % | 68.4 % |
| older-hebrew-points | 56.9 % | 69.7 % | 80.7 % | 70.5 % |
| Rules of Crisp Diacritics | 68.5 % | 83.4 % | 79.2 % | |

**About one word in five is wrong, and more in the Bible.** Check them before you use or print them. The
Talmud repeats itself: in passages without runs of three words that occur in the
other tractates, 72.0 % are right. The test texts are Berakhot and Peah of the Jerusalem
Talmud and Rashi on Genesis and Leviticus, about 6,000 words each. The
[measurements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md)
also show how it does together with texts to look words up in, and with rules. The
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
  used, without footnotes, notes in brackets and the Mishnah in bold;
- *Sefer HaAggadah* by H. N. Bialik and Y. H. Ravnitzky (314,819 words), and legends
  retold by I. B. Levner, Z. Yavetz, S. Ben-Zion, Y. Meyuhas and A. S. Rabinovitz
  (313,299 words), from [Project Ben-Yehuda](https://benyehuda.org) by way of
  [this dataset](https://huggingface.co/datasets/NHLOCAL/project-ben-yehuda) (CC0). The
  authors died between 1916 and 1945. Passages that share five words in a row with a text
  for tuning or test were left out.

The Mishnah, Rashi and the Talmud are from [Sefaria](https://www.sefaria.org). Licence of
the model: CC BY 4.0. Name Guggenheimer's edition and Sefaria when you share it.
