# Arabic POS for punctuation, symbols, and compound numbers

This comparison tests token shapes that the earlier decimal and ChainBank selectors protect. It holds the native token positions and the previous selector's edits intact. [Earlier decimal comparator](../arabic-lexical-pos/README.md) · [Current selector](../arabic-natural-pos/README.md)

The evidence covers complete tokens made of punctuation or symbols and five fixed formats for compound numbers. The formats are signed numbers, ranges, percentages, clock times and slash-separated groups. Each family proposes a single matching tag, PUNCT, SYM or NUM. The fit counts modern and literary examples separately on the permitted replay. An exact punctuation or symbol spelling needs eight labels in each register. A Unicode category sequence needs 24 in each register. A compound numeric format needs eight. Reliability is the smaller target proportion across registers. A sufficiently observed exact spelling supplies its own counts.

Calibration considers one shared gate per family, with a reliability floor from 0.90 to 1.00 and zero to two native votes. It requires positive gain in at least one fold and nonnegative change in every fold. The folds are two overlap-screened Hindawi development works, the modern replay and the reviewed Tatoeba development sample. The replay fit excludes the exact sampled modern calibration sentences. The released tagger has already seen those sentences.

Both treebanks remain evaluation-only. The comparison verifies the earlier selector's complete and overlap-screened counts and raw span-and-tag scores before reporting the changes. The Al-Ansari and independently reviewed IAHLT test labels provide transfer checks.

## Results

The replay supports 20 punctuation and symbol signatures. The compound-number formats lack enough examples in both registers. All three gates abstain after calibration. Each evaluation score matches the natural-context and inflection selector.

| Evaluation | Supplied-token POS, complete | Supplied-token POS, overlap screened | Raw span and POS F1 |
| --- | ---: | ---: | ---: |
| PADT | 22,348 / 23,537 | 21,873 / 23,046 | 94.91% |
| PUD | 16,448 / 20,747 | 16,238 / 20,485 | 62.29% |

Independent checks also match, with 2,485 of 3,380 classical Al-Ansari tags, 3,297 of 4,006 modern Al-Ansari tags and 1,674 of 2,529 overlap-screened IAHLT tags. [Sealed fit](fit.json) · [Paired scores](scores.json)

## Reproduce

Use the previous comparison's pinned inputs and restore the natural POS fit and score receipts. [Inputs and native evaluator](../arabic-natural-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_shape_pos.py
seal=$(sha256sum ar.shape-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_shape_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
