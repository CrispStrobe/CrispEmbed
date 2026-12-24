# Automatic diacritics for Hebrew, Arabic and Ancient Greek

Assessment and measurements of 24 December 2026. Open work is in
[PLAN](../PLAN.md#diacritic-restoration--24-december-2026). First consumer:
CrispFolio; CrispOffice later.

The task is labelling, not rewriting. Each letter of the input gets a set of
marks, and the letters themselves cannot change. Seq2seq models and general
language models do not guarantee that, so they serve as references at most.

## Measurements

Scored with throwaway scripts on one CPU core, with the published weights. The
receipt lane DIA-01 replaces them with a committed scorer before any number
here is used as a gate.

**Biblical Hebrew.** 22,779 words of Ruth, Jonah, Malachi, Ecclesiastes and
Isaiah (Westminster Leningrad Codex, qere read, accents and meteg removed,
qamats qatan folded). The lookup learnt from the other 34 books.

| Method | Words fully right |
|---|---:|
| Nakdimon v2 alone | 58.1 % |
| Most frequent pointing of the same letters | 65.7 % |
| Lookup, and Nakdimon for unknown words | 70.1 % |
| Upper bound: the right pointing is among those seen | 79.3 % |

14.4 % of the words are unknown to the lookup and 63.4 % have several pointings.
Of the unknown words Nakdimon gets 30.3 % right. No existing model is good
enough for Biblical Hebrew, so one has to be trained.

**Arabic.** Only letters that carry a mark in the reference are scored, so the
figures are not comparable with published ones. "Inside" leaves out the last
letter of each word, where most case endings stand.

| Text | Model | Marks wrong | Words wrong | Words wrong inside |
|---|---|---:|---:|---:|
| CATT benchmark (news, 11,236 words) | Ichkil 0.3 | 3.9 % | 11.1 % | 6.5 % |
| | CATT encoder-decoder | 6.7 % | 17.5 % | 10.4 % |
| | CATT encoder-only | 7.1 % | 19.2 % | 11.7 % |
| | Shakkala | 14.6 % | 36.9 % | 24.4 % |
| WikiNews (16,216 words) | Ichkil 0.3 | 4.1 % | 12.3 % | 5.6 % |
| Fadel test, first 600 lines (classical, 24,918 words) | Ichkil 0.3 | 1.7 % | 4.4 % | 2.5 % |
| Qur'an, 500 verses, Uthmani spelling | Ichkil 0.3 | 10.8 % | 21.1 % | 15.6 % |

CATT and Shakkala figures come from the outputs in CATT's own repository. The
authors of Ichkil removed the test sets from its training data by an 8-gram
filter; this was not checked. The Qur'an figure includes differences of spelling.
CATT and Shakkala were not measured on classical text.

**Ancient Greek.** 752,314 words by 12 authors, learnt from 9.2 million words by
other authors (Perseus). Case is ignored and the grave counts as an acute.

| Method | Words fully right |
|---|---:|
| Most frequent form of the same letters | 90.3 % |
| The same, given the previous word | 91.3 % |
| Upper bound: the right form is among those seen | 95.5 % |

## Corrections to the first proposal

| Proposal | Finding |
|---|---|
| Greek is not covered | It needs a lane of its own. [Stoicheia](https://arxiv.org/abs/2608.07249) (405M parameters, [Apache-2.0](https://huggingface.co/Ericu950/Stoicheia-fold-0)) has a separate plane for diacritics and can fill it. Lookup is a strong baseline. |
| CATT first | Ichkil first. It is more accurate on CATT's own benchmark, has 5.6M parameters, and reads digits and punctuation, which CATT's vocabulary lacks. CATT stays as a comparison. |
| Ichkil is mainly for modern Arabic | Tashkeela, Shamela and Hadith are among its training data. Its authors report 2.32 % wrong marks on the classical Fadel test and 2.14 % on news. |
| Shakkala may be better on historical texts | It is far behind on news. On classical text it is unmeasured here. A TensorFlow model of 2017 gets no port without a measured win. |
| Nakdimon as described | [Version 2](https://github.com/elazarg/nakdimon) (December 2026) is a new model: two bidirectional LSTM layers, 5.3M parameters, 21 MB. It is trained on modern Hebrew and fails on the Bible. |
| Dicta offers no weights | [DictaBERT-large-char-menaked](https://huggingface.co/dicta-il/dictabert-large-char-menaked) is published under CC BY 4.0 (1.2 GB). Its card excludes biblical, rabbinic and premodern Hebrew and poetry. The Nakdan service with its rabbinic mode is something else and has no published weights. |
| Interscript is weak (24.8 % DER) | Superseded. `heb-vocalized-plane-3.0` reports 6.61 % on Nakdimon's test, in 0.39 GB. |
| ONNX first, ggml at P2 | ggml from the start. ONNX Runtime and PyTorch are references for parity and are not shipped. |
| Exclude Tashkeela for its GPL | This excludes training on it. It does not settle the published models: Ichkil, CATT, Shakkelha and probably Shakkala were all trained on Tashkeela or data derived from it. See below. |
| Westminster Leningrad Codex as training data | Right. The text is in the public domain; only the morphology of Open Scriptures is CC BY 4.0. |

## Licences

- **Published weights** are used under the licence their publishers state, as a
  separate download with attribution, never inside an app binary. The model
  card names the training data, including Tashkeela (GPL-2.0).
- **Our own training** uses only texts whose licence is clear: public domain,
  CC0, CC BY, and CC BY-SA if the weights are published as CC BY-SA. No
  Tashkeela or data derived from it, and no labels made with Dicta's service.
- The Nakdimon corpus names no licence for its modern works. The weights are
  MIT; the corpus is not used for training.

## Rules for every implementation

1. Removing the added marks gives back the input exactly, including spaces,
   punctuation, tatweel, final letters and the order of existing marks.
2. Marks already present are kept. A prediction only adds to them.
3. Every added mark says where it comes from: an edition, the lookup or a model.
   Model output is never presented as the reading of an edition.
4. A known quotation takes the pointing of a named edition.
5. The spelling as written stays. Models that drop or add vowel letters, as
   Menaked does by default, run in the mode that keeps them.
6. Cantillation marks and Qur'anic recitation marks come from an edition only.
