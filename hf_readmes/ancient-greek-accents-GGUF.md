---
license: cc-by-sa-4.0
language:
  - grc
tags:
  - gguf
  - ancient-greek
  - accents
  - diacritization
  - crispembed
library_name: crispembed
pipeline_tag: token-classification
---

# Accents and breathings for Ancient Greek (GGUF)

Adds accents, breathings, iota subscript and diaeresis to Ancient Greek that is
written without them. It runs in
[CrispEmbed](https://github.com/CrispStrobe/CrispEmbed) with ggml.

| File | Size | SHA-256 |
|---|---:|---|
| `ancient-greek-accents-q8_0.gguf` | 12.3 MB | `35bdd39f328874639b13eab1ed8fab58f7e0f84fa2789946c035f1b7092ee5ad` |

It has the same share of words right as the unreduced weights.

## Use

```bash
crispembed --diacritize ancient-greek-accents-q8_0.gguf 'μηνιν αειδε θεα'
```

This needs a CrispEmbed newer than version 0.17.22.

The letters cannot change, and marks that are already there stay.

**Every accent on a last syllable is written as an acute**, also where print has a
grave (θεὸς ἦν). Which of the two it is depends only on what follows, and the
program that uses the model has to decide it. CrispFolio does.

## Quality

Share of words with every mark right, on 752,317 words by twelve authors of whom
the model has read nothing. Case is ignored and a grave counts as an acute.

| | Words right |
|---|---:|
| This model alone | 92.7 % |
| List of the words in all other authors (9.2 million words) | 90.4 % |
| The same, given the previous word | 91.4 % |
| The same, and this model for words that are not in the list | 94.4 % |

**About one word of fourteen is wrong.** It is better together with
accented texts: CrispFolio takes sure words from those and gets 96.9 % right on
works by four of the twelve authors, 98 % in Xenophon's Anabasis and 89 % in a
tragedy by Euripides. There, a grave had to be right too. The authors are named in the
[measurements](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/diacritics.md).
Inscriptions, papyri and Byzantine texts were not measured.

## Model and training data

Two bidirectional LSTM layers over characters, 4.9 million weights, trained from
scratch for 14 epochs by `tools/diacritics/train/greek.py`.

Training text: the Greek works in
[canonical-greekLit](https://github.com/PerseusDL/canonical-greekLit) of the Perseus
Digital Library, CC BY-SA 4.0, without the authors for tuning and test.

Licence: CC BY-SA 4.0, as that of the texts.
