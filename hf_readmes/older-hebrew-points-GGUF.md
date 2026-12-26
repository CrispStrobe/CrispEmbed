---
license: mit
language:
  - hbo
  - he
tags:
  - gguf
  - hebrew
  - biblical-hebrew
  - niqqud
  - diacritization
  - crispembed
library_name: crispembed
pipeline_tag: token-classification
---

# Points for Biblical and rabbinic Hebrew (GGUF)

Adds vowel points (niqqud) to Hebrew in the style of the **Bible and the
Mishnah**. It runs in [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed)
with ggml. For modern Hebrew, use
[Nakdimon](https://huggingface.co/cstr/nakdimon-GGUF).

| File | Size | SHA-256 |
|---|---:|---|
| `older-hebrew-points-q8_0.gguf` | 12.2 MB | `d97b42cc2bece08d7e9294be6bea2d31bff37f13c5dc7ccfc7fd3df68ce4212b` |

It has the same share of words right as the unreduced weights to within 0.01 points.

## Use

```bash
crispembed --diacritize older-hebrew-points-q8_0.gguf 'בראשית ברא אלהים'
```

This needs CrispEmbed 0.17.22 or later.

The letters cannot change, and points that are already there stay. Accents
(cantillation) and meteg are not added.

## Quality

Share of words with every point right, on texts that were not learnt from:

| | Bible (22,779 words) | Mishnah (14,085 words) |
|---|---:|---:|
| This model alone | 70.5 % | 80.7 % |
| Nakdimon 2.0.0 alone | 58.1 % | 67.9 % |
| List of the words in the other books | 65.3 % | 73.9 % |

**About three words of ten in the Bible are wrong.** Check them before you use or
print them. It is better together with pointed texts: CrispFolio takes sure words
from those and gets 76.0 % right on the same biblical books. The books are Ruth,
Jonah, Malachi, Ecclesiastes and Isaiah; the tractates are named in the
[measurements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md).
Other kinds of text, such as medieval prose or poetry, were not measured.

## Model and training data

Two bidirectional LSTM layers over characters, 4.9 million weights, in the layout
of Nakdimon 2, trained from scratch for 16 epochs by
`tools/diacritics/train/hebrew.py`. Training text:

- the Westminster Leningrad Codex, public domain, without nine books for tuning and test;
- the Mishnah after the Kaufmann manuscript, edited by Dan Be'eri, from Sefaria,
  without the tractates for tuning and test. Sefaria states public domain for 61 of
  the 63 tractates and "unknown" for Ta'anit and Avot, which are of the same edition.

Licence: MIT.
